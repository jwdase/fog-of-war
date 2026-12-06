#!/bin/bash
#SBATCH --job-name=fowhid-train
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:h100:2
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=320G
#SBATCH --signal=B:USR1@420
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jwdase@mit.edu

# Train src/train_hidden.py - the opponent-only history model - on two H100s.
#
# One run, many allocations
# -------------------------
# The schedule is in *steps*, not hours, so the run does not end when the
# allocation does; it is stopped and restarted until it reaches the end of its
# schedule.  Two mechanisms could do that and only one of them scales:
#
#   requeue       `scontrol requeue` keeps $SLURM_JOB_ID, so --resume auto finds
#                 the run directory by itself.  But this cluster sets
#                 MaxBatchRequeue=5, which caps a run at six allocations.
#   chaining      each allocation submits its successor with
#                 --dependency=afterany, which has no cap.  The successor is a
#                 different job id, so the run directory has to be carried
#                 across in $FOW_RUN_ID or every allocation would start a new
#                 run and resume nothing.
#
# This script chains, and carries FOW_RUN_ID (and FOW_LOGS).  The first
# allocation adopts its own job id as the run id; every later one inherits it,
# so $FOW_LOGS/fowhid-<first job id>/ accumulates the whole run - one
# metrics.csv, one val.csv, one checkpoint directory, no gaps and no overlaps.
#
# Extending a finished run
# ------------------------
# --max-steps 3000000 is six allocations at this size and is not a finish line:
# WSD holds the learning rate flat until 2,400,000, so the run can be extended
# from any checkpoint before that, and an eval point comes from branching a
# short decay rather than from ending the run.  500,000 / 1,000,000 / 1,500,000
# are the natural places to branch one.
#
# Raise --max-steps and resubmit with the same run id:
#
#     FOW_RUN_ID=24001234 sbatch scripts/train_hidden.sbatch --max-steps 600000
#
# src/train_hidden.check_resumable allows that - the schedule lives outside
# RegressiveConfig precisely so it can - and logs the change.  It refuses any
# change to the architecture, which would load wrong rather than fail.
#
# To branch a short decay off a stable-phase checkpoint and get an eval point
# without ending the run, copy the checkpoint into a new run id and give it a
# decay that fits:
#
#     RUNS=~/orcd/pool/fog-of-war/runs
#     mkdir -p $RUNS/fowhid-eval1/checkpoints
#     cp $RUNS/fowhid-24001234/checkpoints/ckpt-000240000.pt \
#        $RUNS/fowhid-eval1/checkpoints/
#     FOW_RUN_ID=eval1 sbatch scripts/train_hidden.sbatch \
#        --max-steps 250000 --decay-steps 10000
#
# The original run is untouched and can go on being extended.
#
# The signal
# ----------
# --signal=B:USR1@420 sends SIGUSR1 to this *batch shell* seven minutes before
# the walltime.  The B: matters: without it SLURM signals the job steps, and
# under torchrun that means the agent, which forwards the signal and then
# SIGKILLs the ranks after its 30-second shutdown timeout - not enough for a
# final validation and a checkpoint of a hundred-odd MB.  So torchrun is told
# nothing about SIGUSR1 and the trap below relays it straight to the ranks,
# whose pids each rank writes into the run directory for exactly this purpose.
#
# Seven minutes is sized for the wind-up: a validation pass, a checkpoint, and
# the successor's sbatch.
#
# Why these numbers
# -----------------
#   gres        2 H100s on ONE node, for NVLink.  Every gradient crosses that
#               link every step; see scripts/check_nvlink.py for what happens
#               when SLURM hands out a pair that is not on the switch, and why
#               this job refuses to start in that case.
#   cpus        64 - half of a 128-core, 4-GPU node, which is the share that
#               goes with 2 of its GPUs.  24 of those go to loader workers
#               (12 per rank) and the rest to the two main processes and the
#               decompression that feeds them.
#   mem         320G.  Each rank caches only its own half of the shards
#               (~9 GB compressed) rather than all of them, which is the same
#               decision as each rank reading disjoint data; the rest is
#               decompressed pools, one live per worker.
#   batch       512 windows per GPU, so a global batch of 1024 - the same
#               global batch fowhist-23105760 used, which keeps the learning
#               rate comparable and lets 7e-4 carry over unchanged.
#
# The size
# --------
# 512x6, 25,271,815 parameters: 2.6x fowhist-23105760 and a quarter of what the
# CPU budget would allow.  Four things picked it, in order of weight.
#
# The capacity ladder does not show saturation.  It looks like it does - 4.8M
# scored 0.3807 and 9.9M 0.3785 and 49.3M 0.3868 - but every point above 4.8M
# changed the batch size and the learning rate as well as the width: 49.3M ran
# at batch 4096 and lr 4e-4 against 4.8M's 16384 and 1.2e-3.  The only clean
# segment is 49k -> 1.0M -> 4.8M at a fixed batch, 0.4402 -> 0.3952 -> 0.3807,
# which is monotone with diminishing returns.  There is no evidence here that
# more width stops paying; there are two confounded points that look like it.
#
# The ladder measured an easier function.  Those runs saw one position.  This
# one sees eight plies through two attention axes, and whatever width that
# needs, it is not less.
#
# The distribution is about twice as wide as fowhist's.  Both colours instead
# of one, and every game's opening instead of its 8th ply onward.  More to fit
# asks for more to fit it with.
#
# And it does not give up the thing that was actually limiting.  fowhist was
# data-limited - 0.10 of a both-colour epoch, validation still falling - so
# trading data for parameters would be the wrong trade.  At 5,992 windows/s
# this is not that trade: six allocations is 3.07 B windows, 0.71 of an epoch
# and **7x the data fowhist ever saw**, with 2.6x the capacity.  768x8, the
# widest rung the 300 ms budget allows, would see 1.3 B - 3x fowhist - to buy
# capacity the ladder gives no reason to want.
#
# Two things fall out that are worth having: 101 ms int8 on the slower host, a
# third of the move budget rather than 90% of it, and 39.9 GiB of an 80 GB
# card, which leaves room for the axis the evidence actually favours - a longer
# window.  Eight plies was never tuned; history was worth 36% where width was
# worth 4%.
#
# To train a different size, pass the flags: argparse takes the last value, so
# anything on the sbatch command line overrides what is set below.
#
# Watch it with:
#
#     tail -f logs/fowhid-train-<jobid>.out
#     column -s, -t ~/orcd/pool/fog-of-war/runs/fowhid-<run id>/val.csv | less -S

set -uo pipefail

# sbatch exports the submitting shell's environment, so submitting this from
# inside another allocation carries that allocation's CPU mask in as
# SLURM_CPU_BIND and the step then tries to bind to cores this job never got.
# That is what killed job 23050365.
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE

REPO=/home/jwdase/projects/fog-of-war
cd "$REPO"

export FOW_PROCESSED=${FOW_PROCESSED:-/home/jwdase/orcd/pool/fog-of-war/processed}
export PYTHONPATH="$REPO"

# The run id is the chain's identity.  Adopt this job's id on the first
# allocation; inherit it on every later one.
export FOW_RUN_ID=${FOW_RUN_ID:-${SLURM_JOB_ID:-manual}}

NAME=${FOW_NAME:-fowhid}

# Runs land on POOL, not in the repo.  HOME is at 68% of a 200 GB quota and a
# run that spans a week writes a checkpoint every --checkpoint-minutes; a full
# HOME does not merely stop the logging, it stops the run being able to resume,
# which is the one thing this whole design is for.  POOL has 880 GB free and
# the shards are already there.  Only the big files move - SLURM's own .out/.err
# stay in the repo's logs/, where they are small and next to the code.
FOW_LOGS=${FOW_LOGS:-/home/jwdase/orcd/pool/fog-of-war/runs}
LOG_DIR="$FOW_LOGS"
RUN_DIR="$LOG_DIR/$NAME-$FOW_RUN_ID"

# One thread each: the ranks are GPU-bound and the loader workers are 24
# processes that would otherwise each start a thread pool the size of the node.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

export TORCHINDUCTOR_CACHE_DIR=${TMPDIR:-/tmp}/torchinductor-$USER

# ~50 GB of activations per rank, freed in a different order than allocated;
# without this a long run ends up with enough reserved-but-unallocated memory
# to OOM on a step it has already run thousands of times.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Set once, by hand, on the first smoke run, and left off afterwards: it is
# thousands of lines and the thing it proves is proved by check_nvlink.py.
# export NCCL_DEBUG=INFO

WORKERS=${FOW_WORKERS:-12}

echo "job        : ${SLURM_JOB_ID:-none} on $(hostname)"
echo "run id     : $FOW_RUN_ID  ($RUN_DIR)"
echo "restarts   : ${SLURM_RESTART_COUNT:-0}"
echo "cores      : ${SLURM_CPUS_PER_TASK:-?} allocated, $WORKERS loader workers per rank"
echo "shards     : $FOW_PROCESSED"
echo "started    : $(date)"
echo

mkdir -p "$LOG_DIR" "$RUN_DIR/pids" "$REPO/logs"

# ---- the link, before anything is spent on it --------------------------
echo "=== topology ==="
if ! .venv/bin/python scripts/check_nvlink.py --expect 2 ${FOW_TOPO_FLAGS:-}; then
    echo "refusing to train across this topology - see above" >&2
    exit 1
fi
echo

# ---- relay SIGUSR1 to the ranks ----------------------------------------
# Each rank writes its own pid; the trap signals them directly rather than
# going through torchrun's agent, which would start a 30-second SIGKILL clock.
relay () {
    echo
    echo "SIGUSR1 at $(date) - relaying to the ranks"
    local found=0
    for pidfile in "$RUN_DIR"/pids/rank*.pid; do
        [ -e "$pidfile" ] || continue
        local pid
        pid=$(cat "$pidfile")
        if kill -0 "$pid" 2>/dev/null; then
            kill -USR1 "$pid" && found=$((found + 1))
        fi
    done
    echo "signalled $found rank(s); they stop at the next --stop-check-every boundary"
    if [ "$found" -eq 0 ]; then
        echo "no live rank pids under $RUN_DIR/pids - the ranks will not stop cleanly" >&2
    fi
}
trap relay USR1

# Stale pids from the previous allocation would be signalled instead of ours.
rm -f "$RUN_DIR"/pids/rank*.pid

# ---- train -------------------------------------------------------------
# --standalone: one node, rendezvous over localhost, no store to stand up.
# SIGUSR1 is deliberately NOT in --signals-to-handle; see the header.
.venv/bin/python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=2 \
    --signals-to-handle SIGTERM,SIGINT,SIGHUP,SIGQUIT \
    -m src.train_hidden \
    --shards "$FOW_PROCESSED" \
    --workers "$WORKERS" \
    --d-model 512 --n-heads 8 --n-layers 6 --d-ff 2048 \
    --batch-size 512 \
    --lr 7e-4 \
    --schedule wsd \
    --max-steps 3000000 \
    --history 8 \
    --perspective both \
    --name "$NAME" \
    --run-id "$FOW_RUN_ID" \
    --log-dir "$LOG_DIR" \
    --resume auto \
    "$@" &

TRAIN=$!

# `wait` returns 128+N when a trap fires rather than when the child exits, so
# it has to be resumed - but only while the child is genuinely still alive, or
# a torchrun killed by a signal would loop here forever.
wait "$TRAIN"; CODE=$?
while [ "$CODE" -gt 128 ] && kill -0 "$TRAIN" 2>/dev/null; do
    wait "$TRAIN"; CODE=$?
done

echo
echo "finished   : $(date) (exit $CODE)"

# ---- chain the next allocation -----------------------------------------
# The decision cannot be read off torchrun's exit code.  The trainer exits 42
# when the allocation ran out before the schedule did, but the launcher reports
# its own exit 1 for any worker that exits non-zero, so 42 never reaches here.
# src/train_hidden.write_status writes the answer to a file instead, and it
# carries the distinction the exit code cannot:
#
#   clean=false   this process never reached its wind-up - killed, OOM, node
#                 failure, a bug.  Not chained: a job that resubmits itself
#                 after a crash spends a week of queue discovering the same
#                 crash.  SLURM's own --requeue is the right tool for a node
#                 failure and this is not it.
#   clean, done   the schedule is spent.  Nothing left to allocate.
#   clean, !done  stopped on the clock with the schedule unfinished.  This is
#                 the one case worth another allocation, and the only one that
#                 chains.
STATUS="$RUN_DIR/status.json"
read -r CLEAN FINISHED AT <<<"$(
    .venv/bin/python - "$STATUS" <<'PY'
import json, sys
from pathlib import Path
try:
    state = json.loads(Path(sys.argv[1]).read_text())
except Exception as error:
    print(f'missing missing {error.__class__.__name__}')
else:
    print(f"{state.get('clean')} {state.get('finished')} "
          f"step={state.get('step')}/position={state.get('position')}")
PY
)"

echo "status     : clean=$CLEAN finished=$FINISHED $AT"

if [ "$CLEAN" = 'True' ] && [ "$FINISHED" = 'False' ]; then
    echo "schedule not spent - chaining the next allocation"

    # --export=ALL carries this job's environment to the next one, which is what
    # FOW_RUN_ID needs - but several SLURM_* variables *override* a script's own
    # #SBATCH directives when they are present in the submitting environment,
    # and this job's environment is full of them.  They happen to hold the same
    # values this script asks for, since it is the same script; the unset is
    # there so that editing a directive actually changes the next allocation
    # rather than being silently overridden by the previous one's copy.
    NEXT=$(env \
        -u SLURM_JOB_ID -u SLURM_JOB_NAME -u SLURM_NTASKS -u SLURM_NNODES \
        -u SLURM_CPUS_PER_TASK -u SLURM_MEM_PER_NODE -u SLURM_MEM_PER_CPU \
        -u SLURM_TIMELIMIT -u SLURM_PARTITION -u SLURM_DEPENDENCY \
        -u SLURM_DISTRIBUTION -u SLURM_HINT -u SLURM_GPUS_ON_NODE \
        sbatch --parsable \
        --dependency=afterany:"${SLURM_JOB_ID}" \
        --export=ALL,FOW_RUN_ID="$FOW_RUN_ID",FOW_LOGS="$FOW_LOGS" \
        "$REPO/scripts/train_hidden.sbatch" "$@")
    echo "submitted $NEXT (after ${SLURM_JOB_ID}), run id $FOW_RUN_ID"
    echo "to stop the chain: scancel $NEXT  (cancelling this job alone does not"
    echo "stop it - afterany means 'after it ends, however it ends')"
    exit 0
fi

if [ "$CLEAN" = 'True' ] && [ "$FINISHED" = 'True' ]; then
    echo "schedule spent - the run is done. To extend it, raise --max-steps and"
    echo "resubmit with FOW_RUN_ID=$FOW_RUN_ID; see the header."
    exit 0
fi

echo "the run did not reach its own wind-up (exit $CODE) - the chain stops" >&2
echo "here, on purpose. Read logs/${SLURM_JOB_NAME:-fowhid-train}-${SLURM_JOB_ID}.err" >&2

exit "${CODE:-1}"
