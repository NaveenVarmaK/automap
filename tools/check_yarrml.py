import sys
import os
from yatter import translate
from ruamel.yaml import YAML
from ruamel.yaml.scanner import ScannerError
from ruamel.yaml.parser import ParserError


def check_yarrrml_syntax(file_path):
    """Checks if a YARRRML file is valid YAML and valid Yatter syntax."""
    if not os.path.exists(file_path):
        print(f"[ERROR] File not found at {file_path}")
        return

    yaml = YAML(typ='safe')

    print(f"--- Checking: {file_path} ---")

    try:
        # Step 1: Check for basic YAML syntax errors
        with open(file_path, "r") as f:
            yarrrml_data = yaml.load(f)
        print(" Step 1: Basic YAML structure is valid.")

        # Step 2: Check for Yatter-specific mapping errors
        rml_content = translate(yarrrml_data)
        print(" Step 2: Yatter translation successful.")

        # Step 3: Preview the RML output
        print("\n--- Resulting RML (Turtle) Preview ---")
        print(rml_content[:500] + "..." if len(rml_content) > 500 else rml_content)

        output_ttl = file_path.replace(".yaml", ".ttl").replace(".yml", ".ttl")
        with open(output_ttl, "w") as f:
            f.write(rml_content)
        print(f"\n RML saved for inspection: {output_ttl}")

    except (ScannerError, ParserError) as e:
        print("\n YAML SYNTAX ERROR:")
        print(f"Check your indentation or missing colons:\n{e}")
    except Exception as e:
        print("\n YATTER TRANSLATION ERROR:")
        print(f"The YAML is valid, but the YARRRML logic is broken:\n{e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_yarrrml.py <your_mapping.yaml>")
    else:
        check_yarrrml_syntax(sys.argv[1])