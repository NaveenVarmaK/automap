"""
run_sdmrdfizer.py -- SDM-RDFizer KG materializer
Install: pip install rdfizer
Usage:
  python run_sdmrdfizer.py <mapping.rml.ttl> <CSV_FILE>
  python run_sdmrdfizer.py <mapping.rml.ttl> --all <CSV_DIR>
"""

import os
import sys
import re
import shutil
import tempfile
from datetime import datetime

try:
    from rdfizer import semantify
except ImportError:
    print("[ERROR] rdfizer not installed. Run: pip install rdfizer")
    sys.exit(1)

GTFS_TABLE_TO_CSV = {
    "agency": "AGENCY.csv", "stops": "STOPS.csv", "routes": "ROUTES.csv",
    "trips": "TRIPS.csv", "stop_times": "STOP_TIMES.csv", "calendar": "CALENDAR.csv",
    "calendar_dates": "CALENDAR_DATES.csv", "feed_info": "FEED_INFO.csv",
    "frequencies": "FREQUENCIES.csv", "shapes": "SHAPES.csv",
}


def csv_to_table_name(csv_path):
    csv_filename = os.path.basename(csv_path)
    for table, csv in GTFS_TABLE_TO_CSV.items():
        if csv.lower() == csv_filename.lower():
            return table
    return csv_filename.rsplit(".", 1)[0].lower()


def inspect_rml_sources(rml_path):
    with open(rml_path, "r") as f:
        content = f.read()
    lines = [l.strip() for l in content.splitlines() if "source" in l.lower()]
    print(f"  Lines containing 'source' ({len(lines)} found):")
    for l in lines[:20]:
        print(f"    {l}")
    return content


def patch_rml_sources(content, csv_filename, csv_abs_path):
    patterns = [
        (re.compile(r'(rml:source\s+")' + re.escape(csv_filename) + r'"', re.IGNORECASE),
         lambda m: m.group(1) + csv_abs_path + '"'),
        (re.compile(r'(rml:source\s+<)' + re.escape(csv_filename) + r'>', re.IGNORECASE),
         lambda m: m.group(1) + csv_abs_path + '>'),
        (re.compile(r'rml:source\s+"[^"]*?' + re.escape(csv_filename) + r'"', re.IGNORECASE),
         lambda m: f'rml:source "{csv_abs_path}"'),
    ]
    for pattern, replacement in patterns:
        if pattern.search(content):
            content = pattern.sub(replacement, content)
            print(f"  [PATCHED] '{csv_filename}' -> '{csv_abs_path}'")
            return content
    print(f"  [WARNING] No rml:source pattern matched for '{csv_filename}'")
    return content


def prepare_rml(rml_path, csv_path=None, csv_dir=None, work_dir=None):
    with open(rml_path, "r") as f:
        content = f.read()
    if csv_path:
        content = patch_rml_sources(content, os.path.basename(csv_path), os.path.abspath(csv_path))
    elif csv_dir:
        for table, csv_filename in GTFS_TABLE_TO_CSV.items():
            for candidate in [csv_filename, csv_filename.lower()]:
                path = os.path.join(csv_dir, candidate)
                if os.path.exists(path):
                    content = patch_rml_sources(content, candidate, os.path.abspath(path))
                    break
    patched = os.path.join(work_dir, f"patched_{os.path.basename(rml_path)}")
    with open(patched, "w") as f:
        f.write(content)
    print(f"  Patched RML -> {patched}")
    return patched


def build_sdmrdfizer_config(patched_rml, output_name, output_dir, work_dir):
    """
    Written as raw text -- NOT via configparser.
    configparser intercepts 'name' as a reserved key causing KeyError.
    'name' under [datasets] is required when all_in_one_file: yes [web:93].
    """
    config_content = (
        "[default]\n"
        f"main_directory: {work_dir}\n\n"
        "[datasets]\n"
        "number_of_datasets: 1\n"
        f"output_folder: {output_dir}\n"
        "all_in_one_file: yes\n"
        "remove_duplicate: yes\n"
        "enrichment: yes\n"
        f"name: {output_name}\n\n"
        "[dataset1]\n"
        f"mapping: {patched_rml}\n"
    )
    config_path = os.path.join(work_dir, "sdmrdfizer_config.ini")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"  Config -> {config_path}")
    print(f"\n--- Config ---\n{config_content}--------------")
    return config_path


def run_sdmrdfizer_kg(mapping_path, csv_path=None, csv_dir=None):
    mapping_path = os.path.abspath(mapping_path)
    if csv_path: csv_path = os.path.abspath(csv_path)
    if csv_dir: csv_dir = os.path.abspath(csv_dir)

    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_dir   = os.path.join(project_root, "data", "output", "sdmrdfizer-experiments")
    os.makedirs(output_dir, exist_ok=True)

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    label       = csv_to_table_name(csv_path) if csv_path else ("full" if csv_dir else "kg")
    output_name = f"sdm_kg_{label}_{timestamp}"
    output_path = os.path.join(output_dir, output_name + ".nt")

    print(f"\nScript located at  : {script_dir}")
    print(f"Output directory   : {output_dir}")
    print(f"Output KG file     : {output_path}\n")

    print("Inspecting RML sources...")
    inspect_rml_sources(mapping_path)
    print()

    work_dir = tempfile.mkdtemp(prefix="sdmrdfizer_")
    print(f"Temp work dir      : {work_dir}\n")

    try:
        print("Patching RML source paths...")
        patched_rml = prepare_rml(mapping_path, csv_path=csv_path, csv_dir=csv_dir, work_dir=work_dir)

        print("\nBuilding SDM-RDFizer config...")
        config_path = build_sdmrdfizer_config(patched_rml, output_name, output_dir, work_dir)

        print("\nMaterializing Knowledge Graph with SDM-RDFizer...")
        semantify(config_path)

        possible = [output_path, os.path.join(output_dir, output_name + ".ttl"), os.path.join(output_dir, output_name)]
        found = next((p for p in possible if os.path.exists(p)), None)

        if found:
            size = os.path.getsize(found)
            print(f"\n SUCCESS: {found} ({size} bytes)")
            if size == 0:
                print("  WARNING: File is empty -- check if rml:source paths were patched correctly.")
        else:
            print(f"\n[ERROR] No output file found. Checked: {possible}")

    except Exception as e:
        import traceback
        print(f"\n[ERROR] {e}")
        traceback.print_exc()

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"\n  Cleaned up temp dir: {work_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:\n  python run_sdmrdfizer.py <mapping.rml.ttl> <CSV_FILE>\n  python run_sdmrdfizer.py <mapping.rml.ttl> --all <CSV_DIR>")
        sys.exit(1)
    mapping = sys.argv[1]
    if len(sys.argv) == 4 and sys.argv[2] == "--all":
        run_sdmrdfizer_kg(mapping, csv_dir=sys.argv[3])
    elif len(sys.argv) == 3:
        run_sdmrdfizer_kg(mapping, csv_path=sys.argv[2])
    else:
        run_sdmrdfizer_kg(mapping)