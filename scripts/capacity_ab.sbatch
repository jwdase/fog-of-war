#!/bin/bash
#SBATCH --job-name=fowhid-ab
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:h100:2
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=320G
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Does this task want a bigger model?  One allocation to find out, before
# spending five days assuming an answer.
#
# Why the question is open
# ------------------------
# The repo's own capacity ladder, on single positions, saturates and then
# regresses:
#
#     49k params  hidden_loss 0.4402   piece_acc 0.6126
#     1.0M                     0.3952             0.6522
#     4.8M                     0.3807             0.6640
#     9.9M                     0.3785             0.6668
#    49.3M                     0.3868             0.6622
#
# That looks like saturation above 4.8M and a regression at 49.3M, and it is
# not: every point above 4.8M changed the batch size and the learning rate as
# well as the width.  49.3M ran at batch 4096 and lr 4e-4 against 4.8M's 16384
# and 1.2e-3.  The only segment where width is the only thing varying is 49k
# through 4.8M, and there it improves monotonically.
#
# So the ladder does not answer the question.  It also measured an easier
# function - one position, where the history model sees eight plies through two
# attention axes - and the run it is being used to size has roughly twice the
# distribution, both colours and every game's opening.  Everything points at
# more width helping somewhat; nothing says how much.
#
# What this measures
# ------------------
# Both configs, same seed, same data order, same learning rate, each for half
# the allocation - and compared at *matched samples*, which is the only fair
# comparison when one of them is 2.2x slower per step.  The wide run is the
# shorter stream, so its final sample count is the point to read both curves
# at; `fair_hidden_loss` in each val.csv against the same `samples` is the
# answer.
#
#     column -s, -t ~/orcd/pool/fog-of-war/runs/ab-<jobid>/ab-320x6/val.csv
#
# If the wide one is not ahead at matched samples, the long run should be
# narrow and spend its budget on data instead - which is what the ladder above
# predicts and what one allocation is cheap insurance against.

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
OUT="$FOW_LOGS/ab-${SLURM_JOB_ID:-manual}"
mkdir -p "$OUT" "$REPO/logs"

# Half the allocation each, less the two startups.  --smoke-minutes is the
# wall-clock stop; the schedule is in steps and deliberately never reached, so
# both runs stay in the stable phase and neither gets a decay the other does
# not.
HALF=${FOW_AB_MINUTES:-690}

echo "job   : ${SLURM_JOB_ID:-none} on $(hostname)"
echo "out   : $OUT"
echo "each  : $HALF minutes"
echo
.venv/bin/python scripts/check_nvlink.py --expect 2 | tail -3 || exit 1
echo

arm () {
    local tag=$1 d=$2 l=$3 f=$4 h=$5 batch=$6
    echo
    echo "############ $tag ($d x $l, batch $batch/GPU) ############"
    .venv/bin/python -m torch.distributed.run \
        --standalone --nproc_per_node=2 \
        --signals-to-handle SIGTERM,SIGINT,SIGHUP,SIGQUIT \
        -m src.train_hidden \
        --shards "$FOW_PROCESSED" --val-shards 32 --split-seed 0 \
        --pool-shards 4 --workers 12 --cache-threads 16 \
        --perspective both --history 8 \
        --d-model "$d" --n-layers "$l" --d-ff "$f" --n-heads "$h" \
        --batch-size "$batch" --lr 7e-4 --schedule wsd --max-steps 4000000 \
        --warmup-steps 2000 --smoke-minutes "$HALF" \
        --log-every 200 --val-every 5000 --val-batches 32 \
        --verify-batches 1 --checkpoint-minutes 60 --keep-checkpoints 1 \
        --name ab --run-id "$tag" --log-dir "$OUT"
    echo "exit $? (42 is expected: the step schedule is deliberately unreachable)"
}

arm 320x6 320 6 1280  4 512
arm 640x6 640 6 2560 10 512

echo
echo "############ matched-samples comparison ############"
.venv/bin/python - "$OUT/ab-320x6" "$OUT/ab-640x6" <<'PY'
import csv, sys
from pathlib import Path

runs = {}
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(Path(path) / 'val.csv')))
    runs[Path(path).name] = [(int(r['samples']), float(r['fair_hidden_loss']),
                              float(r['fair_hidden_piece_acc'])) for r in rows]

if not all(runs.values()):
    print('one of the runs has no validation rows'); raise SystemExit

ceiling = min(rows[-1][0] for rows in runs.values())
print(f'comparing at {ceiling:,} samples - the shorter stream\'s end\n')
print(f'{"run":<10}{"samples":>14}{"fair_loss":>12}{"fair_piece_acc":>16}')
print('-' * 52)
for name, rows in runs.items():
    at = max((r for r in rows if r[0] <= ceiling), key=lambda r: r[0])
    print(f'{name:<10}{at[0]:>14,}{at[1]:>12.4f}{at[2]:>16.4f}')
print('\nfowhist-23105760 reached 0.2414 / 0.7738 on this slice, '
      'after 440M windows.')
PY
echo
echo "finished: $(date)"
