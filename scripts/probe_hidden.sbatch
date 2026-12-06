#!/bin/bash
#SBATCH --job-name=fowhid-probe
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:h100:2
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=320G
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Throughput and memory for the rungs the *CPU* budget actually leaves open.
#
# Phase E of scripts/smoke_hidden.sbatch swept the ladder before
# logs/onnx/ladder-amd.json existed, so it spent its time on 1024x8 - a rung
# that costs 452 ms int8 on an EPYC 7713 and is therefore not a candidate at
# all - and ran 768x6 at a batch that left 35 GB of the card unused.
#
# The live question is narrower: 768x8 is the widest rung under 300 ms on the
# slower host (269 ms, p95 273), 768x6 the widest with real margin (201 ms).
# What they cost to train, at the batch that fills the card, is what decides
# between them.

set -uo pipefail
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE

REPO=/home/jwdase/projects/fog-of-war
cd "$REPO"

export FOW_PROCESSED=${FOW_PROCESSED:-/home/jwdase/orcd/pool/fog-of-war/processed}
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=${TMPDIR:-/tmp}/torchinductor-$USER
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Runs land on POOL, not in the repo.  HOME is at 68% of a 200 GB quota and a
# run that spans a week writes a checkpoint every --checkpoint-minutes; a full
# HOME does not merely stop the logging, it stops the run being able to resume,
# which is the one thing this whole design is for.  POOL has 880 GB free and
# the shards are already there.  Only the big files move - SLURM's own .out/.err
# stay in the repo's logs/, where they are small and next to the code.
FOW_LOGS=${FOW_LOGS:-/home/jwdase/orcd/pool/fog-of-war/runs}
OUT="$FOW_LOGS/probe-${SLURM_JOB_ID:-manual}"
mkdir -p "$OUT" "$REPO/logs"

echo "job   : ${SLURM_JOB_ID:-none} on $(hostname)"
echo "out   : $OUT"
echo
.venv/bin/python scripts/check_nvlink.py --expect 2 | tail -4 || exit 1
echo

rate () {
    .venv/bin/python - "$1" <<'PY'
import csv, statistics, sys
from pathlib import Path
path = Path(sys.argv[1]) / 'metrics.csv'
if not path.exists():
    print('no metrics.csv'); raise SystemExit
rows = list(csv.DictReader(open(path)))[1:]
if not rows:
    print('one row only'); raise SystemExit
rate = statistics.median(float(r['pos_per_s']) for r in rows)
mem = max(float(r.get('gpu_mem_gb') or 0) for r in rows)
wait = statistics.median(float(r['data_wait_frac']) for r in rows)
print(f'{rate:>7,.0f} windows/s  {mem:>5.1f} GiB/rank  wait {wait:>5.1%}')
PY
}

probe () {
    local tag=$1 d=$2 l=$3 f=$4 h=$5 batch=$6
    .venv/bin/python -m torch.distributed.run \
        --standalone --nproc_per_node=2 \
        --signals-to-handle SIGTERM,SIGINT,SIGHUP,SIGQUIT \
        -m src.train_hidden \
        --shards "$FOW_PROCESSED" --max-shards 64 --val-shards 8 \
        --pool-shards 4 --workers 10 --cache-threads 16 \
        --perspective both --history 8 \
        --d-model "$d" --n-layers "$l" --d-ff "$f" --n-heads "$h" \
        --batch-size "$batch" --lr 7e-4 --schedule wsd \
        --max-steps 40 --warmup-steps 3 \
        --log-every 10 --val-every 100000 --val-batches 4 --verify-batches 0 \
        --checkpoint-minutes 999 --keep-checkpoints 1 \
        --name probe --run-id "$tag" --log-dir "$OUT" \
        > "$OUT/$tag.log" 2>&1
    local code=$?
    if [ "$code" -ne 0 ] && grep -qiE 'out of memory|CUDA error' "$OUT/$tag.log"; then
        printf '%-26s : OUT OF MEMORY\n' "$tag"
        return
    fi
    if [ "$code" -ne 0 ]; then
        printf '%-26s : failed (exit %s), see %s\n' "$tag" "$code" "$OUT/$tag.log"
        return
    fi
    printf '%-26s : %s\n' "$tag" "$(rate "$OUT/probe-$tag")"
}

echo "config                     :  throughput   memory        loader"
echo "---------------------------------------------------------------------"
probe 768x6-b512  768 6 3072 12 512
probe 768x8-b384  768 8 3072 12 384
probe 768x8-b512  768 8 3072 12 512
probe 640x6-b768  640 6 2560 10 768
echo
echo "finished: $(date)"
