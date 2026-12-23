import morph_kgc
import os
import sys
from yatter import translate
from ruamel.yaml import YAML
from datetime import datetime
from rdflib import Graph, ConjunctiveGraph


def yarrrml_to_rml(yarrrml_path, csv_path=None):
    rml_path = yarrrml_path.replace(".yaml", ".ttl").replace(".yml", ".ttl")
    yaml = YAML()
    with open(yarrrml_path, "r") as f:
        yarrrml_data = yaml.load(f)
    rml_content = translate(yarrrml_data)

    print("=== RML content (before replacement) ===")
    print(rml_content)
    print("=========================================")

    if csv_path:
        csv_filename = os.path.basename(csv_path)
        csv_abs = os.path.abspath(csv_path)

        if f'rml:source "{csv_filename}"' in rml_content:
            rml_content = rml_content.replace(
                f'rml:source "{csv_filename}"',
                f'rml:source "{csv_abs}"'
            )
            print(f" Replaced source '{csv_filename}' -> '{csv_abs}'")
        else:
            print(f" WARNING: Could not find 'rml:source \"{csv_filename}\"' in RML.")
            print("Check the RML content above and adjust the replacement string.")

    with open(rml_path, "w") as f:
        f.write(rml_content)

    print(f"RML written to: {rml_path}")
    return rml_path


def patch_rml_source(rml_path, csv_path):
    """
    Optionally patch absolute CSV path into an existing RML .ttl file.
    Creates a patched copy to avoid modifying the original.
    """
    csv_filename = os.path.basename(csv_path)
    csv_abs = os.path.abspath(csv_path)

    with open(rml_path, "r") as f:
        rml_content = f.read()

    if f'rml:source "{csv_filename}"' in rml_content:
        rml_content = rml_content.replace(
            f'rml:source "{csv_filename}"',
            f'rml:source "{csv_abs}"'
        )
        patched_path = rml_path.replace(".ttl", "_patched.ttl")
        with open(patched_path, "w") as f:
            f.write(rml_content)
        print(f" Patched RML source '{csv_filename}' -> '{csv_abs}'")
        print(f" Patched RML written to: {patched_path}")
        return patched_path
    else:
        print(f" WARNING: Could not find 'rml:source \"{csv_filename}\"' in RML.")
        print(" Using original RML file as-is.")
        return rml_path


def run_manual_kg(mapping_path, csv_path=None):  # csv_path now optional
    mapping_path = os.path.abspath(mapping_path)
    if csv_path:
        csv_path = os.path.abspath(csv_path)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, "data", "output", "manual-rml-experiments")

    print(f"Script located at : {script_dir}")
    print(f"Output directory  : {output_dir}")
    print(f"Output dir exists : {os.path.exists(output_dir)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"manual_kg_{timestamp}.nt")
    print(f"Output file will be: {output_path}")

    try:
        if mapping_path.endswith((".yaml", ".yml")):
            # YARRRML -> RML conversion
            print("Converting YARRRML to RML...")
            rml_path = yarrrml_to_rml(mapping_path, csv_path=csv_path)
        elif mapping_path.endswith(".ttl"):
            # Pre-built RML file
            print("Using existing RML (.ttl) file directly.")
            if csv_path:
                # Optionally patch the CSV source path into the RML
                rml_path = patch_rml_source(mapping_path, csv_path)
            else:
                print(" No csv_path provided -- assuming RML already contains absolute source paths.")
                rml_path = mapping_path
        else:
            print(f" WARNING: Unrecognized mapping file extension for '{mapping_path}'.")
            print(" Attempting to use it as RML directly.")
            rml_path = mapping_path

        config_str = f"""
[CONFIGURATION]
output_format: N-TRIPLES
output_file: {output_path}

[DataSource1]
mappings: {rml_path}
"""
        print("Config:\n", config_str)

        print("Materializing Knowledge Graph...")
        g_rdf = morph_kgc.materialize(config_str)

        print(f"Type returned by morph_kgc.materialize: {type(g_rdf)}")

        if isinstance(g_rdf, (Graph, ConjunctiveGraph)):
            triple_count = len(g_rdf)
            print(f"Triples in graph: {triple_count}")
            if triple_count == 0:
                print("  WARNING: 0 triples generated. Check your mapping and CSV paths.")
            g_rdf.serialize(destination=output_path, format="ntriples", encoding="utf-8")
        else:
            print(f"morph_kgc returned type '{type(g_rdf)}' -- relying on output_file config.")

        if os.path.exists(output_path):
            size = os.path.getsize(output_path)
            print(f" SUCCESS: File created at {output_path} ({size} bytes)")
            if size == 0:
                print(" File is empty -- no triples were written.")
        else:
            print("[ERROR] File was not saved to disk.")

    except Exception as e:
        import traceback
        print(f"[ERROR] Error during execution: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_morph_manual.py <mapping_file> [csv_file]")
        print("  mapping_file : YARRRML (.yaml/.yml) or RML (.ttl)")
        print("  csv_file     : Optional. Required for YARRRML. For RML, patches source path if provided.")
    else:
        mapping = sys.argv[1]
        csv = sys.argv[2] if len(sys.argv) >= 3 else None
        run_manual_kg(mapping, csv)