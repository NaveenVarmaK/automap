import re

def extract_csv_triples_map(rml_path, csv_filename, output_path=None):
    """
    Extracts the @prefix block + only the TriplesMap(s) that reference
    the given CSV file from a combined RML .ttl file.
    Writes the result to output_path (or prints it if None).
    """
    with open(rml_path, "r") as f:
        content = f.read()

    # Always include all @prefix lines
    prefixes = "\n".join(
        line for line in content.splitlines()
        if line.startswith("@prefix")
    ) + "\n\n"

    # Split into blocks by TriplesMap boundaries
    # Each block starts at a URI subject and ends before the next
    blocks = re.split(r'(?=^<http://mapping\.example\.com/)', content, flags=re.MULTILINE)

    matched_blocks = []
    for block in blocks:
        # Include blocks that reference the csv AND are TriplesMap declarations
        if f'rml:source "{csv_filename}"' in block and "rml:TriplesMap" in block:
            matched_blocks.append(block.strip())

    if not matched_blocks:
        print(f"WARNING: No TriplesMap found referencing '{csv_filename}' in {rml_path}")
        return None

    result = prefixes + "\n\n".join(matched_blocks) + "\n"

    if output_path is None:
        output_path = rml_path.replace(".ttl", f"_{csv_filename.replace('.csv','')}_only.ttl")

    with open(output_path, "w") as f:
        f.write(result)

    print(f"Extracted TriplesMap for '{csv_filename}' -> {output_path}")
    return output_path