#!/usr/bin/env bash
# setup_gold.sh -- Copy existing manual KG as gold standard and verify.
#
# Run once:
#   chmod +x evaluation/setup_gold.sh && ./evaluation/setup_gold.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
GOLD_DIR="$PROJECT_ROOT/data/gold"
MANUAL_KG="$PROJECT_ROOT/data/output/Expirement/manual_kg.nt"
GOLD_KG="$GOLD_DIR/bikeshare_gold.nt"

mkdir -p "$GOLD_DIR"

if [ -f "$MANUAL_KG" ]; then
    cp "$MANUAL_KG" "$GOLD_KG"
    LINES=$(wc -l < "$GOLD_KG")
    echo "[OK] Copied manual_kg.nt -> $GOLD_KG  ($LINES triples)"
else
    echo "[WARN] manual_kg.nt not found at: $MANUAL_KG"
    echo "   You need to create a gold-standard KG manually."
    echo "   See data/gold/README.md for instructions."
    exit 1
fi

echo ""
echo "Preview (first 10 lines):"
head -10 "$GOLD_KG"
echo ""
echo "Done. You can now run:"
echo "  python main.py --eval 1 2 3 --gold data/gold/bikeshare_gold.nt"

