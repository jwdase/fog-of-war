#!/bin/bash
#SBATCH --job-name=fowhid-latency
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --exclude=node1802,node1803,node2702,node2703,node2802
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# The same int8 latency ladder, on the other CPU this cluster has.
#
# logs/onnx/ladder-spr.json was measured on an Intel Xeon 8462Y+ - the H100
# hosts - where every rung fits the 300 ms budget, the widest at 118 ms.  That
# number is not portable.  Sapphire Rapids has AMX-INT8 and the measured int8
# speedup there climbs with width, 1.6x at d_model 192 to 4.4x at 1024; on the
# AMD hosts, which have VNNI and no AMX, it should not climb like that, and the
# wide rungs are exactly where the two diverge.
#
# Which matters because the bot's two cores are whatever the queue gives it.
# The budget has to be met on the *slower* host or it is not met, so this job
# measures the top of the ladder there and the sizing decision uses the worse
# of the two numbers.
#
# --exclude is the H100 hosts - `sinfo -p ou_bcs_normal -o "%n %G" | grep h100`
# is where the list comes from, and getting it wrong is silent: attempt
# 31661140 excluded node1702/1703, which are in ou_bcs_high and not in this
# partition at all, landed on node1802 and re-measured Intel.  The assertion
# below is the guard, because a wrong list looks like a successful job.
#
# --cpus-per-task=2 is the deployment shape, and the process is pinned to
# exactly those two.
#
# --hint=nomultithread matters more than it looks: without it SLURM is free to
# hand out two SMT threads of *one* physical core, which measures about half a
# core-pair and is not what "two cores" means.  The first attempt at this job
# (31659726) got CPUs 26 and 154 on a 128-core, 256-thread node - siblings -
# and its numbers are a floor rather than the answer.

set -uo pipefail
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE

REPO=/home/jwdase/projects/fog-of-war
cd "$REPO"
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=2

echo "host  : $(hostname)"
echo "cpu   : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
echo "cores : $(.venv/bin/python -c 'import os; print(sorted(os.sched_getaffinity(0)))')"
echo

if grep -qi 'Intel' /proc/cpuinfo; then
    echo "FATAL: this is an Intel host - logs/onnx/ladder-spr.json already" >&2
    echo "covers those. Fix --exclude; see the header." >&2
    exit 1
fi

CORES=$(.venv/bin/python -c 'import os; print(",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:2]))')
echo "pinning to cores $CORES"
echo

taskset -c "$CORES" .venv/bin/python -u -m src.export_onnx --sweep \
    --history 8 --threads 2 --require-pinned --iters 40 --warmup 8 \
    --rungs 1024x10,1024x8,768x8,768x6,640x6,512x6,320x6 \
    --scratch "${TMPDIR:-/tmp}/onnx-$SLURM_JOB_ID" \
    --out "$REPO/logs/onnx/ladder-amd.json"
