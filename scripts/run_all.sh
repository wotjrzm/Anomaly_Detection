#!/usr/bin/env bash
# Run every experiment in two parallel streams (about 1.5-2 h on a Colab T4 runtime).
#   stream A: E4 (5 seeds) -> E2 (reuses E4 scores) -> E5
#   stream B: E3 (3 seeds) -> E1 (3 seeds)
# Usage: bash scripts/run_all.sh <results dir> [extra args, e.g. --quick]   (logs go to <results dir>/logs)
#
# Safe to rerun after a disconnect: an experiment whose latest folder has summary.md is skipped,
# E4/E5 continue their latest unfinished folder (finished fold/seed runs are kept),
# E1/E2/E3 start a new folder.
set -u
export PYTHONUNBUFFERED=1   # write logs line by line
OUT="${1:-results}"
shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
OUT="$(mkdir -p "$OUT" && cd "$OUT" && pwd)"
mkdir -p "$OUT/logs"

QUICK=0
for a in "${EXTRA[@]}"; do [ "$a" = "--quick" ] && QUICK=1; done

latest() {  # newest run folder of an experiment (quick and full runs kept apart)
    local d
    for d in $(ls -td "$OUT/$1"/*/ 2>/dev/null); do
        case "$d" in
            *-quick*) [ $QUICK = 1 ] && { echo "${d%/}"; return; } ;;
            *)        [ $QUICK = 0 ] && { echo "${d%/}"; return; } ;;
        esac
    done
}
finished() { [ -n "$1" ] && [ -f "$1/summary.md" ]; }

run_resumable() {  # E4 / E5: continue the latest unfinished folder, else start one
    local exp=$1 script=$2 dir
    dir=$(latest "$exp")
    if finished "$dir"; then
        echo "[skip] $exp already finished: $dir"
    elif [ -n "$dir" ]; then
        echo "[resume] $exp: $dir"
        python "$script" --resume "$dir"
    else
        python "$script" --results-dir "$OUT" "${EXTRA[@]}"
    fi
}

run_fresh() {  # E1 / E2 / E3: rerun from scratch unless finished
    local exp=$1; shift
    local dir
    dir=$(latest "$exp")
    if finished "$dir"; then
        echo "[skip] $exp already finished: $dir"
    else
        python "$@" --results-dir "$OUT" "${EXTRA[@]}"
    fi
}

stream_a() {
    run_resumable e4_unseen_fraud experiments/e4_unseen_fraud.py
    local e4
    e4=$(latest e4_unseen_fraud)
    finished "$e4" || { echo "E4 did not finish; stopping stream A"; return 1; }
    run_fresh e2_complementarity experiments/e2_complementarity.py --from-e4 "$e4"
    run_resumable e5_unseen_type experiments/e5_unseen_type.py
}

stream_b() {
    run_fresh e3_ablation experiments/e3_ablation.py --seeds 0 1 2
    run_fresh e1_recon_leak experiments/e1_recon_leak.py --seeds 0 1 2
}

stream_a >> "$OUT/logs/stream_a.log" 2>&1 &
PID_A=$!
stream_b >> "$OUT/logs/stream_b.log" 2>&1 &
PID_B=$!
echo "running: stream A (E4, E2, E5) pid $PID_A, stream B (E3, E1) pid $PID_B; logs in $OUT/logs"
wait $PID_A; echo "stream A finished (exit $?)"
wait $PID_B; echo "stream B finished (exit $?)"
for exp in e4_unseen_fraud e2_complementarity e5_unseen_type e3_ablation e1_recon_leak; do
    d=$(latest "$exp")
    if finished "$d"; then echo "  done     $exp  $d"; else echo "  MISSING  $exp  ${d:-(no folder)}"; fi
done
