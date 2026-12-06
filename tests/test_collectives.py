"""Every rank must take a collective at the same point in the loop.

These tests exist because of job 31663977, which ran 6,600 good steps and then
spent an hour doing nothing before NCCL aborted it.  The cause was one line:

    if (time.monotonic() - last_checkpoint) / 60 >= args.checkpoint_minutes:
        rngs = cluster.gather_objects(rng_state())

``time.monotonic()`` is per-process.  Rank 0 starts its timer later than the
other ranks because it alone builds the RunLog, writes env.json and logs the
config before the loop, so at the twenty-minute mark one rank entered
``all_gather_object`` while the other entered the next step's gradient
all-reduce.  Mismatched collectives do not raise - they block, in silence,
until a watchdog fires.

So the thing worth testing is not "does a checkpoint get written": it is "do
the ranks agree about *when*".  The end-to-end test below reproduces the
original deadlock with a forced skew and a timeout, so the failure mode is a
failed test rather than a hung one.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / '.venv' / 'bin' / 'python'

# The threshold the test runs with, and a skew that lands *inside* it.  Both
# numbers matter: the ranks have to end up on opposite sides of the line, which
# a skew larger than the threshold would not achieve - it would put every rank
# past it, and agreeing ranks are exactly what is not being tested.
#
# At ~44 steps/s on two CPU ranks this leaves rank 1 due at t=0.5s and rank 0
# not until t=3.0s: a 2.5-second window, hundreds of steps wide.
CHECKPOINT_MINUTES = 0.05        # 3.0 seconds
SKEW_SECONDS = 2.5               # rank 1 is due 2.5s before rank 0


def run_ranks(tmp_path, *extra, nproc=2, skew=0.0, timeout=240):
    """``src.train_hidden`` under torchrun on CPU, with an optional clock skew."""
    environment = {
        **os.environ,
        'PYTHONPATH': str(REPO),
        'OMP_NUM_THREADS': '1',
        'FOW_TEST_CLOCK_SKEW': str(skew),
    }
    command = [
        str(PYTHON), '-m', 'torch.distributed.run',
        '--standalone', f'--nproc_per_node={nproc}',
        '-m', 'src.train_hidden',
        '--device', 'cpu', '--no-compile',
        '--d-model', '32', '--n-heads', '2', '--n-layers', '1', '--d-ff', '64',
        '--batch-size', '8', '--workers', '0',
        '--max-shards', '8', '--val-shards', '3', '--pool-shards', '2',
        '--cache-threads', '1', '--val-batches', '1', '--verify-batches', '0',
        '--log-every', '5', '--val-every', '1000',
        '--name', 'coll', '--run-id', tmp_path.name,
        '--log-dir', str(tmp_path),
        '--schedule', 'wsd', '--warmup-steps', '1',
        '--stop-check-every', '2',
        *extra,
    ]
    try:
        return subprocess.run(command, cwd=REPO, env=environment, timeout=timeout,
                              capture_output=True, text=True)
    except subprocess.TimeoutExpired as expired:
        output = (expired.stdout or b'').decode(errors='replace')[-2000:]
        pytest.fail(
            f'the ranks deadlocked: no exit within {timeout}s. This is the '
            f'job-31663977 failure - one rank took a collective the other did '
            f'not reach. Tail:\n{output}'
        )


# ---------------------------------------------------------------- any_many

def test_any_many_is_the_identity_without_a_process_group():
    from src.train_hidden import Cluster

    cluster = Cluster(device='cpu')
    assert not cluster.distributed
    assert cluster.any_many({'a': True, 'b': False}) == {'a': True, 'b': False}
    assert cluster.any_many({}) == {}


def test_any_many_returns_the_same_answer_on_every_rank(tmp_path):
    """Disagreeing ranks must come out of it agreeing, and in the right sense.

    Rank 0 says only 'zero', rank 1 says only 'one'; both must leave believing
    both are true and 'neither' is false.  A broadcast from rank 0 would give
    the wrong answer for 'one', and a per-rank read would give two answers.
    """
    # Each rank writes its own file: two ranks printing to one captured pipe
    # interleave mid-line, which is a property of the test harness and not of
    # the thing under test.
    script = tmp_path / 'probe.py'
    script.write_text(
        'import json, sys\n'
        'from pathlib import Path\n'
        'from src.train_hidden import Cluster\n'
        'cluster = Cluster(device="cpu")\n'
        'rank = cluster.rank\n'
        'agreed = cluster.any_many({\n'
        '    "zero": rank == 0,\n'
        '    "one": rank == 1,\n'
        '    "neither": False,\n'
        '})\n'
        'Path(sys.argv[1], f"rank{rank}.json").write_text(\n'
        '    json.dumps(agreed, sort_keys=True))\n'
        'cluster.shutdown()\n'
    )
    done = subprocess.run(
        [str(PYTHON), '-m', 'torch.distributed.run', '--standalone',
         '--nproc_per_node=2', str(script), str(tmp_path)],
        cwd=REPO, timeout=180, capture_output=True, text=True,
        env={**os.environ, 'PYTHONPATH': str(REPO), 'OMP_NUM_THREADS': '1'},
    )
    assert done.returncode == 0, done.stderr[-3000:]

    answers = {path.stem: path.read_text()
               for path in sorted(tmp_path.glob('rank*.json'))}
    assert set(answers) == {'rank0', 'rank1'}, answers

    # Both ranks leave believing both flags are true: a broadcast from rank 0
    # would get "one" wrong, and a per-rank read would give two answers.
    expected = '{"neither": false, "one": true, "zero": true}'
    assert answers['rank0'] == expected
    assert answers['rank1'] == expected


# ------------------------------------------------------- the original death

@pytest.mark.slow
def test_a_skewed_checkpoint_timer_does_not_deadlock(tmp_path):
    """The reproduction of job 31663977.

    ``FOW_TEST_CLOCK_SKEW`` backdates rank 1's checkpoint timer so that it
    falls due 2.5 seconds before rank 0's - hundreds of steps, where the real
    run had a few.  Against a per-rank clock read this hangs: rank 1 enters
    ``all_gather_object`` and rank 0 enters the next gradient all-reduce, which
    is precisely what the dead job's NCCL watchdog reported.  Against the
    agreed decision both ranks checkpoint on the same step.

    Verified to fail on the unfixed line, not merely to pass on the fixed one.
    """
    done = run_ranks(
        tmp_path, '--max-steps', '600',
        '--checkpoint-minutes', str(CHECKPOINT_MINUTES),
        skew=SKEW_SECONDS,
    )
    assert done.returncode == 0, f'stdout:\n{done.stdout[-3000:]}\n\nstderr:\n{done.stderr[-3000:]}'

    run = tmp_path / f'coll-{tmp_path.name}'
    written = sorted(p.name for p in (run / 'checkpoints').glob('ckpt-*.pt'))
    assert written, 'the skewed timer should have fired a checkpoint'

    # Rank 0 is the only writer, so one checkpoint per firing and no duplicates.
    assert len(written) == len(set(written))
    assert (run / 'status.json').exists()

    import json
    status = json.loads((run / 'status.json').read_text())
    assert status['clean'] is True, status
    assert status['finished'] is True, status


@pytest.mark.slow
def test_two_ranks_reach_the_step_budget_together(tmp_path):
    """No skew, but every clock decision still goes through the collective."""
    done = run_ranks(tmp_path, '--max-steps', '20', '--checkpoint-minutes', '600')
    assert done.returncode == 0, f'stdout:\n{done.stdout[-3000:]}\n\nstderr:\n{done.stderr[-3000:]}'

    import json
    run = tmp_path / f'coll-{tmp_path.name}'
    status = json.loads((run / 'status.json').read_text())
    assert status['step'] == 20, status
    assert status['finished'] is True
