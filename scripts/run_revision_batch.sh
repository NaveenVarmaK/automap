#!/usr/bin/env bash
# Revision experiment batch: every experiment of the plan, in stages, with one command.
#
#   bash scripts/run_revision_batch.sh pilot        # 1 run of each kind of input (do this first)
#   bash scripts/run_revision_batch.sh final        # all stages below, in order
#   bash scripts/run_revision_batch.sh main noisy   # selected stages only
#
# Stages: main, hofer, ablations, cqsets, blinkg, noisy, scalability.
# Repeats can be changed per run:  REPEAT_MAIN=3 bash scripts/run_revision_batch.sh final
# Each stage writes data/experiments/experiment_log_<timestamp>.csv; evaluation/analyze_revision.py reads them all.
# A failing stage does not stop the next one (the error is reported at the end).

set -u
cd "$(dirname "$0")/.."

export STRUCTURED_OUTPUT="${STRUCTURED_OUTPUT:-false}"   # Comet + Qwen3.5: structured output never succeeds
REPEAT_MAIN="${REPEAT_MAIN:-5}"        # Automap and single-agent baselines on the main datasets
REPEAT_HOFER="${REPEAT_HOFER:-10}"     # Hofer prompting (cheap: 1-3 calls per run; the paper used 40)
REPEAT_ABL="${REPEAT_ABL:-3}"          # component ablations
REPEAT_CQ="${REPEAT_CQ:-3}"            # guidance-CQ source comparison
REPEAT_BENCH="${REPEAT_BENCH:-3}"      # BLINKG, noisy variants, scalability
LEVELS="1 2 3"
RUN="uv run python -m evaluation.run_experiment --levels $LEVELS"
FAILED=()

stage() {                              # stage <name> <args...>
  local name="$1"; shift
  echo; echo "================ stage: $name  ($(date '+%F %T')) ================"
  if ! $RUN "$@"; then FAILED+=("$name"); fi
}

run_stage() {
  case "$1" in
    pilot)
      stage pilot-automap --dataset suite:pilot --configs full --repeat 1
      stage pilot-baselines --dataset imdb_hofer_original \
            --configs hofer_prompting single_agent single_agent_single_pass --repeat 1 ;;
    main)
      stage main --dataset suite:main --configs full single_agent single_agent_single_pass --repeat "$REPEAT_MAIN" ;;
    hofer)       # Hofer's prompt is written for JSON + a movie ontology, so only on his own input
      stage hofer --dataset imdb_hofer_original --configs hofer_prompting --repeat "$REPEAT_HOFER" ;;
    ablations)
      stage ablations --dataset suite:main --repeat "$REPEAT_ABL" --configs \
            no_schema_alignment no_cq_guidance no_cq_feedback no_logic_refiner no_vocab_check no_subagents ;;
    cqsets)      # the default (blinded) comes from the main stage
      stage cq-original --dataset imdb_hofer_original,credit_fraud_sample --configs full --cq-set original --repeat "$REPEAT_CQ"
      stage cq-auto --dataset suite:main --configs full --cq-set auto --repeat "$REPEAT_CQ" ;;
    blinkg)
      stage blinkg --dataset suite:blinkg --configs full --repeat "$REPEAT_BENCH" ;;
    noisy)
      stage noisy --dataset suite:noisy --configs full --repeat "$REPEAT_BENCH" ;;
    scalability)
      stage scalability --dataset suite:scalability --configs full --repeat "$REPEAT_BENCH" ;;
    final)
      for s in main hofer ablations cqsets blinkg noisy scalability; do run_stage "$s"; done ;;
    *) echo "unknown stage: $1"; exit 2 ;;
  esac
}

[ $# -eq 0 ] && { sed -n '2,12p' "$0"; exit 1; }
for s in "$@"; do run_stage "$s"; done

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "All stages finished."; else echo "Stages with errors: ${FAILED[*]}"; fi
echo "Analyse with:  uv run python -m evaluation.analyze_revision"
