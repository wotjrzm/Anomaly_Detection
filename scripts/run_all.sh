#!/usr/bin/env bash
# Run every experiment in two parallel streams (about 1.5-2 h on a Colab T4 runtime).
#   stream A: E4 (5 seeds) -> E2 (reuses E4 scores) -> E5
#   stream B: E3 (3 seeds) -> E1 (3 seeds)
# Usage: bash scripts/run_all.sh <results dir> [extra args, e.g. --quick]   (logs go to <results dir>/logs)
# If a stream dies, resume E4/E5 with --resume <run folder>; rerun E1/E3 from scratch.
set -u
OUT="${1:-results}"
shift || true
EXTRA=("$@")
cd "$(dirname "$0")/.."
OUT="$(mkdir -p "$OUT" && cd "$OUT" && pwd)"
mkdir -p "$OUT/logs"

stream_a() {
    python experiments/e4_unseen_fraud.py --results-dir "$OUT" "${EXTRA[@]}" || return 1
    E4_DIR=$(ls -td "$OUT"/e4_unseen_fraud/*/ | head -1)
    python experiments/e2_complementarity.py --from-e4 "$E4_DIR" --results-dir "$OUT" "${EXTRA[@]}"
    python experiments/e5_unseen_type.py --results-dir "$OUT" "${EXTRA[@]}"
}

stream_b() {
    python experiments/e3_ablation.py --seeds 0 1 2 --results-dir "$OUT" "${EXTRA[@]}"
    python experiments/e1_recon_leak.py --seeds 0 1 2 --results-dir "$OUT" "${EXTRA[@]}"
}

stream_a > "$OUT/logs/stream_a.log" 2>&1 &
PID_A=$!
stream_b > "$OUT/logs/stream_b.log" 2>&1 &
PID_B=$!
echo "running: stream A (E4, E2, E5) pid $PID_A, stream B (E3, E1) pid $PID_B; logs in $OUT/logs"
wait $PID_A; echo "stream A finished (exit $?)"
wait $PID_B; echo "stream B finished (exit $?)"
