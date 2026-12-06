#!/bin/bash
#SBATCH --job-name=fowhid-smoke
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:h100:2
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=320G
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Everything about the two-GPU run that cannot be checked without two GPUs.
#
# The CPU already proves the parts that are arithmetic: the mask is right for
# both colours, the padding is marked and excluded, the stream seeks to a pool
# and reproduces itself tensor for tensor, SIGUSR1 checkpoints and exits 42.
# What is left needs the hardware, and all of it is the kind of thing that
# looks fine while being wrong:
#
#   A  NVLink            two H100s in a node are not necessarily two H100s next
#                        to each other, and a PCIe pair trains - slowly.
#   B  scaling           two GPUs should be close to 2x one.  If it is 1.2x the
#                        all-reduce or the loader is the limit and the second
#                        GPU is being paid for and not used.
#   C  SIGUSR1 under DDP the signal has to reach both ranks and both have to
#                        stop at the *same* step, or one is left in a collective
#                        waiting for a rank that has gone.
#   D  2 -> 1 GPU        a checkpoint has to be resumable on one GPU, because
#                        "two H100s on one node" is not always what the queue
#                        has.  The learning-rate curve must not move.
#   E  capacity          how big a model actually trains here, at what batch and
#                        what throughput.  This is the number that decides the
#                        size of the real run - see scripts/train_hidden.sbatch.
#
# Nothing here is the real run: shards are capped, steps are tens, and the
# directories are under logs/smoke-<jobid>/ so they cannot be mistaken for one.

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
OUT="$FOW_LOGS/smoke-${SLURM_JOB_ID:-manual}"
mkdir -p "$OUT" "$REPO/logs"

DATA="--shards $FOW_PROCESSED --max-shards 64 --val-shards 8 --pool-shards 4
      --workers 8 --cache-threads 16 --perspective both --history 8"
FOWHIST="--d-model 320 --n-heads 4 --n-layers 6 --d-ff 1280"

echo "job        : ${SLURM_JOB_ID:-none} on $(hostname)"
echo "out        : $OUT"
echo "started    : $(date)"
echo

banner () { echo; echo "############ $* ############"; echo; }

# torchrun with N ranks.  Each phase gets its own run id so no two phases can
# resume each other by accident.
train () {
    local ranks=$1; shift
    .venv/bin/python -m torch.distributed.run \
        --standalone --nproc_per_node="$ranks" \
        --signals-to-handle SIGTERM,SIGINT,SIGHUP,SIGQUIT \
        -m src.train_hidden $DATA \
        --batch-size 512 --lr 7e-4 --schedule wsd \
        --log-every 10 --val-every 100000 --val-batches 4 --verify-batches 1 \
        --checkpoint-minutes 999 --stop-check-every 5 \
        --name smoke --log-dir "$OUT" "$@"
}

# The throughput a phase achieved, as the median of its logged windows/second.
# The first row of a run includes the compile and the cache fill, so it is
# dropped rather than averaged in.
rate () {
    .venv/bin/python - "$1" <<'PY'
import csv, statistics, sys
from pathlib import Path
path = Path(sys.argv[1]) / 'metrics.csv'
if not path.exists():
    print('no metrics.csv'); raise SystemExit
rows = list(csv.DictReader(open(path)))[1:]
if not rows:
    print('one row only - not enough to measure'); raise SystemExit
rate = statistics.median(float(r['pos_per_s']) for r in rows)
mem = max(float(r.get('gpu_mem_gb') or 0) for r in rows)
print(f'{rate:,.0f} windows/s over {len(rows)} window(s), peak {mem:.1f} GiB/rank')
PY
}

# ======================================================================
banner "A  topology"
# ======================================================================
.venv/bin/python scripts/check_nvlink.py --expect 2
TOPO=$?
echo "check_nvlink exit: $TOPO"
if [ "$TOPO" -ne 0 ]; then
    echo "stopping: a PCIe pair would make every number below meaningless" >&2
    exit 1
fi

# Once, and only here: it is thousands of lines and check_nvlink.py is what the
# real job relies on.  The INIT lines are the ones worth reading - they name the
# transport NCCL actually chose.
banner "A2 NCCL's own account of the link"
# A subshell, because an env prefix on a *function* call persists in bash and
# every phase below would then be writing thousands of lines of NCCL debug.
(
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH
    train 2 $FOWHIST --run-id nccl --max-steps 12 --warmup-steps 2
) > "$OUT/nccl.log" 2>&1
echo "exit $?"
grep -iE 'NVLS|Channel.*via|P2P|NET/|Using network|nvlink' "$OUT/nccl.log" \
    | head -25
echo "(full log: $OUT/nccl.log)"

# ======================================================================
banner "B  one GPU against two, same per-GPU batch"
# ======================================================================
train 1 $FOWHIST --run-id one --max-steps 60 --warmup-steps 5 > "$OUT/one.log" 2>&1
echo "1 GPU exit $?"
train 2 $FOWHIST --run-id two --max-steps 60 --warmup-steps 5 > "$OUT/two.log" 2>&1
echo "2 GPU exit $?"

ONE=$(rate "$OUT/smoke-one")
TWO=$(rate "$OUT/smoke-two")
echo "1 GPU : $ONE"
echo "2 GPU : $TWO"
echo "(2 GPUs hold twice the per-GPU batch, so 'close to 2x' is the bar)"

# ======================================================================
banner "C  SIGUSR1 reaches both ranks and they stop together"
# ======================================================================
RUN_DIR="$OUT/smoke-sig"
mkdir -p "$RUN_DIR/pids"
rm -f "$RUN_DIR"/pids/rank*.pid

train 2 $FOWHIST --run-id sig --max-steps 80 --warmup-steps 5 \
    > "$OUT/sig1.log" 2>&1 &
TRAIN=$!

# Wait for both ranks to be training, then signal them the way
# scripts/train_hidden.sbatch's trap does.
for _ in $(seq 1 600); do
    if [ "$(grep -c 'pos/s' "$OUT/sig1.log" 2>/dev/null)" -ge 2 ]; then break; fi
    sleep 1
done

echo "rank pids: $(ls "$RUN_DIR"/pids/ 2>/dev/null | tr '\n' ' ')"
for pidfile in "$RUN_DIR"/pids/rank*.pid; do
    [ -e "$pidfile" ] || continue
    kill -USR1 "$(cat "$pidfile")" && echo "signalled $(cat "$pidfile")"
done

wait "$TRAIN"; CODE=$?
while [ "$CODE" -gt 128 ] && kill -0 "$TRAIN" 2>/dev/null; do wait "$TRAIN"; CODE=$?; done
# torchrun reports its own exit 1 for any worker that exits non-zero, so the
# trainer's 42 does not reach here - which is the whole reason
# src/train_hidden.write_status exists.  What matters is that both ranks caught
# the signal and stopped at the *same* step, and that status.json says the run
# is clean and unfinished: that pair is what scripts/train_hidden.sbatch chains
# on.
echo "exit after SIGUSR1: $CODE  (torchrun masks the trainer's 42; see status.json)"
grep -E 'caught SIGUSR|stopping at step|interrupted at step' "$OUT/sig1.log" | tail -6
echo "status.json: $(cat "$RUN_DIR/status.json" | tr -d ' \n')"
echo "(want clean=true, finished=false - the one case worth another allocation)"

# Phase D resumes the *same* mid-run state, so it is copied aside before the
# two-GPU resume runs the schedule out.
cp -r "$RUN_DIR" "$OUT/smoke-half"
rm -rf "$OUT/smoke-half/pids"

banner "C2 and the resume picks up where it stopped"
train 2 $FOWHIST --run-id sig --max-steps 80 --warmup-steps 5 \
    > "$OUT/sig2.log" 2>&1
echo "exit $?"
grep -E 'resumed|dropped .* row|schedule changed' "$OUT/sig2.log"

echo
echo "--- the two-GPU run's metrics, across the interruption ---"
column -s, -t "$RUN_DIR/metrics.csv" | cut -c1-150

# ======================================================================
banner "D  the same checkpoint, on one GPU"
# ======================================================================
# The global batch halves, so the schedule - which is read off
# samples/planned_global_batch, not off a step counter - advances half as fast
# per step and lands on exactly the same learning-rate curve.  The warning in
# the log saying so is the point of the phase.
train 1 $FOWHIST --run-id half --max-steps 80 --warmup-steps 5 \
    > "$OUT/half.log" 2>&1
echo "exit $?"
grep -E 'resumed|global batch was|random state|worker position' "$OUT/half.log"

echo
echo "--- lr against samples: two GPUs, then one, off the same checkpoint ---"
.venv/bin/python - "$RUN_DIR" "$OUT/smoke-half" <<'PY'
import csv, sys
from pathlib import Path
for label, run in zip(('2 GPU', '1 GPU'), sys.argv[1:]):
    path = Path(run) / 'metrics.csv'
    if not path.exists():
        print(f'{label}: no metrics.csv'); continue
    rows = list(csv.DictReader(open(path)))
    print(f'{label:>6}: ' + '  '.join(
        f"{int(r['samples']):>7,}@{float(r['lr']):.2e}" for r in rows[-4:]))
PY

# ======================================================================
banner "E  how big a model trains here"
# ======================================================================
# Capacity, measured rather than extrapolated.  Each rung runs a handful of
# steps at a per-GPU batch of 512 and whatever it reports - windows/s and peak
# memory - is the answer for that shape.  A rung that OOMs says so and the loop
# carries on, which is itself the measurement: it is the rung above the real
# run's ceiling at this batch.
#
# Read it against the int8 latency table in logs/onnx/ladder-spr.json: that one
# says what the *bot* can afford, this one says what the *training budget* can.
probe () {
    local tag=$1 d=$2 l=$3 f=$4 h=$5 batch=$6
    train 2 --run-id "probe-$tag" --d-model "$d" --n-layers "$l" --d-ff "$f" \
        --n-heads "$h" --batch-size "$batch" --max-steps 24 --warmup-steps 2 \
        > "$OUT/probe-$tag.log" 2>&1
    local code=$?
    if [ "$code" -ne 0 ] && grep -qiE 'out of memory|CUDA error' "$OUT/probe-$tag.log"; then
        echo "$tag ($d x $l, batch $batch) : OUT OF MEMORY"
        return
    fi
    printf '%-22s : %s\n' "$tag ($d x $l, batch $batch)" "$(rate "$OUT/smoke-probe-$tag")"
}

probe 320x6   320  6 1280  4 512          # fowhist-23105760's shape
probe 512x6   512  6 2048  8 512
probe 640x6   640  6 2560 10 512
probe 768x6   768  6 3072 12 384
probe 1024x8 1024  8 4096 16 192

# ======================================================================
banner "summary"
# ======================================================================
echo "1 GPU : $ONE"
echo "2 GPU : $TWO"
echo
for run in "$OUT"/smoke-*/; do
    name=$(basename "$run")
    steps=$(tail -1 "$run/metrics.csv" 2>/dev/null | cut -d, -f1)
    echo "$name: last logged step ${steps:-none}"
done
echo
echo "finished   : $(date)"
