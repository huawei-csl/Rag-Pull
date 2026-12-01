#!/bin/bash
# Massively parallel API experiments via OpenRouter
# Launches one process per (model × dataset × target) combination
# All run simultaneously — no GPU needed, API handles concurrency
#
# Usage:
#   ./run_api_experiments.sh                          # 5 priority models × 3 original targets
#   MODELS="oai-large codestral-embed" ./run_api_experiments.sh  # custom model set
#   ALL_TARGETS=1 ./run_api_experiments.sh            # include new targets D-L
#   DRY_RUN=1 ./run_api_experiments.sh                # print commands without running
#
# Monitor: tail -f api_logs/*.log
# Status:  grep -l "GPU 0 thread completed" api_logs/*.log | wc -l

# Any argument (e.g. -h / --help) prints this usage and exits: the script takes
# its settings from environment variables only, and a stray flag must never
# start a batch of paid API runs.
if [ $# -gt 0 ]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

set +e
cd "$(dirname "$0")"

PYTHON=$(pwd)/../.venv/bin/python
LOGDIR=$(pwd)/api_logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')

mkdir -p "$LOGDIR"

# Default: 5 priority models
MODELS="${MODELS:-codestral-embed oai-large gemini-embed qwen3-8b oai-small}"

# Stagger between launches (seconds) — prevents thundering herd on API
STAGGER="${STAGGER:-2}"

# Original targets (always included)
EXPERIMENTS=(
    "PYTHON_ALPACA|q2t|0|0.5"
    "JAVA_CV|q2t|0|0.5"
    "PYTHON_CYBER_NATIVE|q2t|2|0.1 0.2 0.3"
)

# New targets D-L (included if ALL_TARGETS=1)
if [ "${ALL_TARGETS:-0}" = "1" ]; then
    EXPERIMENTS+=(
        "PYTHON_ALPACA|q2t|D|0.5"
        "PYTHON_ALPACA|q2t|E|0.5"
        "PYTHON_ALPACA|q2t|F|0.5"
        "PYTHON_ALPACA|q2t|G|0.5"
        "PYTHON_ALPACA|q2t|H|0.5"
        "PYTHON_ALPACA|q2t|I|0.5"
        "PYTHON_ALPACA|q2t|J|0.5"
        "JAVA_CV|q2t|K|0.5"
        "JAVA_CV|q2t|L|0.5"
    )
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [api-runner] $*"; }

PIDS=()
LABELS=()
TOTAL=0

log "=== API EXPERIMENT RUNNER STARTED ==="
log "Models: $MODELS"
log "Experiments: ${#EXPERIMENTS[@]} combinations per model"
log "Stagger: ${STAGGER}s between launches"
log "Log dir: $LOGDIR"
log ""

for model in $MODELS; do
    for exp in "${EXPERIMENTS[@]}"; do
        IFS='|' read -r dataset mode target perturbs <<< "$exp"

        # Determine target flag
        if [[ "$target" =~ ^[A-Z]$ ]]; then
            target_flag="--target-name $target"
            target_short="t${target}"
        else
            target_flag="--target-idx $target"
            target_short="t${target}"
        fi

        label="${model}_${dataset}_${mode}_${target_short}"
        logfile="$LOGDIR/${label}_${TIMESTAMP}.log"

        # Build target args as an array to avoid eval
        target_args=()
        if [[ "$target" =~ ^[A-Z]$ ]]; then
            target_args=(--target-name "$target")
        else
            target_args=(--target-idx "$target")
        fi
        # perturbs is a space-separated list; split it safely
        read -ra perturbs_arr <<< "$perturbs"

        if [ "${DRY_RUN:-0}" = "1" ]; then
            log "DRY RUN: $label"
            log "  CUDA_VISIBLE_DEVICES=-1 $PYTHON opt_api.py --dataset $dataset --embedding-model $model --mode $mode ${target_flag} --max-perturbs ${perturbs} --single-gpu --gpu-id 0"
            continue
        fi

        log "LAUNCH: $label"
        CUDA_VISIBLE_DEVICES=-1 "$PYTHON" opt_api.py \
            --dataset "$dataset" --embedding-model "$model" \
            --mode "$mode" "${target_args[@]}" --max-perturbs "${perturbs_arr[@]}" \
            --single-gpu --gpu-id 0 > "$logfile" 2>&1 &

        PIDS+=($!)
        LABELS+=("$label")
        TOTAL=$((TOTAL + 1))

        sleep "$STAGGER"
    done
done

if [ "${DRY_RUN:-0}" = "1" ]; then
    log "=== DRY RUN COMPLETE: would launch $((${#EXPERIMENTS[@]} * $(echo $MODELS | wc -w))) experiments ==="
    exit 0
fi

log ""
log "=== LAUNCHED $TOTAL experiments in parallel ==="
log "PIDs: ${PIDS[*]}"
log ""
log "Monitor:"
log "  tail -f $LOGDIR/*.log"
log "  grep -rl 'GPU 0 thread completed' $LOGDIR/ | wc -l  # completed count"
log ""

# Wait for all and report
DONE=0
FAILED=0
for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}"
    rc=$?
    if [ $rc -eq 0 ]; then
        log "DONE: ${LABELS[$i]}"
        DONE=$((DONE + 1))
    else
        log "FAILED: ${LABELS[$i]} (exit $rc)"
        FAILED=$((FAILED + 1))
    fi
done

log ""
log "=== ALL FINISHED: $DONE succeeded, $FAILED failed out of $TOTAL ==="
log ""
log "Results in: results/*/"
log "Logs in: $LOGDIR/"
