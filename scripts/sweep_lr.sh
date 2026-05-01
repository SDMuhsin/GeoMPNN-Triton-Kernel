#!/usr/bin/env bash
# Sequential sweep over M values, recording per-M Global score + speedup.
#
# Run from project root after `source env/bin/activate`:
#     CUDA_VISIBLE_DEVICES=1 bash scripts/sweep_lr.sh
#
# Each call to `eval_lr.py` writes to `results/kernel/M{M}/triton/`.
# Total wall-time: ~30 min × number of M values.

set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "Set CUDA_VISIBLE_DEVICES=1 first" >&2
    exit 1
fi

source env/bin/activate

# Already-run M values are skipped (idempotent re-runs)
for M in 64 32 16 8 4; do
    out="results/kernel/M${M}/triton"
    score_file="${out}/score.json"
    if [[ -f "$score_file" ]]; then
        echo "[$M] already done, skipping ($score_file exists)"
        continue
    fi
    echo "[$M] starting eval ($(date))"
    python scripts/eval_lr.py --M $M --backend triton --out "$out" 2>&1 | tail -5
    echo "[$M] done ($(date))"
done

echo
echo "=== Sweep summary ==="
for M in 64 32 16 8 4; do
    f="results/kernel/M${M}/triton/score.json"
    if [[ -f "$f" ]]; then
        global=$(python -c "import json; print(round(json.load(open('$f'))['Global'], 3))")
        ml=$(python -c "import json; print(round(json.load(open('$f'))['ML'], 3))")
        ml_speed=$(python -c "import json; print(round(json.load(open('$f'))['components']['ml_speed'], 4))")
        ood_speed=$(python -c "import json; print(round(json.load(open('$f'))['components']['ood_speed'], 4))")
        echo "  M=$M: Global=$global, ML=$ml, ml_speed=$ml_speed, ood_speed=$ood_speed"
    fi
done
