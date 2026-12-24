#!/usr/bin/env bash
# Revision experiment batch: every experiment of the plan, in stages, with one command.
#
#   bash scripts/run_revision_batch.sh budget       # minimum plan for a small budget (~42 runs + best-of-N, ~5.4M tokens)
#   bash scripts/run_revision_batch.sh budget-extra # optional, if credit remains: CQ source + validator comparison
#   bash scripts/run_revision_batch.sh pilot        # 1 run of each kind of input (do this first)
#   bash scripts/run_revision_batch.sh final        # all stages below, in order
#   bash scripts/run_revision_batch.sh main noisy   # selected stages only
#
# Stages: main, hofer, ablations, cqsets, blinkg, noisy, scalability.
# Repeats can be changed per run:  REPEAT_MAIN=3 bash scripts/run_revision_batch.sh final
# List the planned runs without running anything:  DRY_RUN=1 bash scripts/run_revision_batch.sh budget
# Each stage writes data/experiments/experiment_log_<timestamp>.csv; evaluation/analyze_revision.py reads them all.
# A failing stage does not stop the next one (the error is reported at the end), EXCEPT when the provider
# reports insufficient credit: then the whole batch stops. Every stage runs with --resume, so after a
# top-up the same command continues where it stopped (finished runs on this commit are skipped).
# The batch refuses to start with uncommitted code changes (ALLOW_DIRTY=1 overrides): every run must use
# exactly one committed code version.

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
  $RUN "$@" --resume $([ "${DRY_RUN:-0}" = "1" ] && echo --dry-run)
  local rc=$?
  if [ $rc -eq 3 ]; then
    echo; echo "[STOPPED] Out of provider credit or request limit during stage '$name'. Top up or wait for the limit to reset, then rerun the same command."
    exit 3
  elif [ $rc -ne 0 ]; then FAILED+=("$name"); fi
}

stage_bon() {                          # stage_bon <dataset>: best-of-N single-pass at Automap's mean token budget
  local ds="$1" commit; commit=$(git rev-parse HEAD)
  local marker="data/experiments/.best_of_n_done__${commit}__${ds}"
  echo; echo "================ stage: best-of-N $ds  ($(date '+%F %T')) ================"
  if [ -e "$marker" ]; then echo "[resume] already done on this commit"; return; fi
  if [ "${DRY_RUN:-0}" = "1" ]; then echo "  would run: best-of-N on $ds (budget = mean tokens of this commit's full runs)"; return; fi
  uv run python -m evaluation.best_of_n --dataset "$ds" --llm env --base-config single_agent_single_pass \
      --budget-from-runs "data/experiments/${ds}__*__full__run*" --levels $LEVELS
  local rc=$?
  if [ $rc -eq 3 ]; then echo "[STOPPED] Out of provider credit during best-of-N on $ds."; exit 3; fi
  if [ $rc -eq 0 ]; then touch "$marker"; else FAILED+=("best-of-N $ds"); fi
}

# purity: no uncommitted changes in the code that produces and scores the runs
if [ "${ALLOW_DIRTY:-0}" != "1" ] && ! git -c core.fileMode=false diff --quiet HEAD -- \
     agents config graph evaluation tools scripts main.py data/checkpoints.py \
     ':(exclude)tools/run_dashboard.py' ':(exclude)tools/dashboard.py' ':(exclude)evaluation/analyze_revision.py'; then
  echo "Uncommitted code changes found (git diff -- agents config graph evaluation tools scripts main.py)."
  echo "Commit them first, so every run uses one code version (or set ALLOW_DIRTY=1 for a test)."
  exit 1
fi

run_stage() {
  case "$1" in
    budget)      # minimum plan, most important first (repeats interleaved inside each stage)
      stage b1-main --dataset imdb_hofer_original,credit_fraud_sample \
            --configs full single_agent single_agent_single_pass --repeat "${REPEAT_MAIN_BUDGET:-3}"
      stage b2-hofer --dataset imdb_hofer_original --configs hofer_prompting --repeat "$REPEAT_HOFER"
      stage_bon credit_fraud_sample
      stage_bon imdb_hofer_original
      stage b3-ablations --dataset credit_fraud_sample \
            --configs no_schema_alignment no_logic_refiner no_cq_feedback --repeat "${REPEAT_ABL_BUDGET:-2}"
      stage b4-benchmarks --dataset gtfs_madrid_real_core,blinkg_s1_1C,blinkg_s1_1E,blinkg_s1_1F,blinkg_s1_1G,blinkg_s2_d1 \
            --configs full --repeat 1
      stage b5-robustness --dataset noisy_credit_fraud_all,scal_w50_small --configs full --repeat 1 ;;
    budget-extra)  # only if credit remains after `budget`: guidance-CQ source and CQ validator comparisons
      stage x1-cq-auto --dataset credit_fraud_sample --configs full --cq-set auto --repeat 2
      stage x2-validator --dataset credit_fraud_sample --configs cq_validator_sparql --repeat 2 ;;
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

[ $# -eq 0 ] && { sed -n '2,18p' "$0"; exit 1; }
for s in "$@"; do run_stage "$s"; done

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "All stages finished."; else echo "Stages with errors: ${FAILED[*]}"; fi
echo "Analyse with:  uv run python -m evaluation.analyze_revision"
