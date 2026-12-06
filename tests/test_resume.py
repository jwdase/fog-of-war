'''Can one run span many allocations without lying about it?

The run this is for is scheduled in *steps*, not hours, and a 24-hour partition
means it will be stopped and restarted many times before it reaches the end of
its schedule.  Every restart is a chance to quietly corrupt the thing being
measured, and the failure modes do not announce themselves:

restarting the epoch
    the cheapest resume is to rebuild the loader and start the pass again.  The
    loss curve looks fine.  The model has now seen the first shards N times and
    the last ones once, and "one epoch" means nothing.

losing the learning rate
    a warmup-stable-decay schedule read off a step counter that resets is a
    warmup every allocation.  Again the curve looks plausible - a little dip
    and recovery at each restart, which reads as noise.

double-counting the metrics
    the newest checkpoint can be behind the newest CSV row.  Resuming without
    truncating replays those steps, and the file now has two different answers
    for the same step, which quietly breaks every plot made from it.

So the checks here are about *identity*, not plausibility.  The stream-seek
test is the sharp one: a stream told to start at pool ``k`` must yield exactly
the batches an uninterrupted stream yields from pool ``k`` on, tensor for
tensor.  That is the property the whole resume design rests on, and it is
cheaply decidable on a synthetic shard.
'''

import csv
import io
import json
import logging
import lzma

import numpy as np
import pytest
import torch

from src import schedule as sched
from src import train_hidden as th
from src.history import HistoryPositions
from src.regressive import RegressiveConfig, RegressiveFogOfWar

HISTORY = 4
SHARDS = 6
LENGTHS = [12, 9, 20, 7, 15, 11]

log = logging.getLogger('test')


# --------------------------------------------------------------------------
# A handful of synthetic shards, each distinguishable from the others
# --------------------------------------------------------------------------

def blob(seed):
    '''One compressed shard whose boards are unique to ``seed``.'''
    generator = np.random.default_rng(seed)
    boards = np.zeros((len(LENGTHS), max(LENGTHS), 8, 8), dtype=np.int8)

    for g, length in enumerate(LENGTHS):
        pieces = generator.integers(-6, 7, size=(length, 8, 8), dtype=np.int8)
        occupied = generator.random((length, 8, 8)) < 0.3
        boards[g, :length] = np.where(occupied, pieces, 0)

    shard = {
        'white_board': torch.from_numpy(boards),
        'black_board': torch.from_numpy(boards),
        'correct_board': torch.from_numpy(boards),
        'length': torch.tensor(LENGTHS, dtype=torch.int16),
    }
    buffer = io.BytesIO()
    torch.save(shard, buffer)

    return lzma.compress(buffer.getvalue())


class Shards:
    '''The :class:`~src.preprocess.ShardBytes` interface, in memory.'''

    def __init__(self, n):
        self.blobs = [blob(seed) for seed in range(n)]

    def __len__(self):
        return len(self.blobs)

    def read(self, i):
        return self.blobs[i]


@pytest.fixture(scope='module')
def shards():
    return Shards(SHARDS)


def stream(shards, start_pool=0, passes=2, pool_shards=2, batch_size=4, seed=7):
    '''Every batch a single-worker stream yields, as a list.'''
    dataset = HistoryPositions(
        shards, batch_size, HISTORY, pool_shards=pool_shards, seed=seed,
        passes=passes, perspective='both', pad_early=True, start_pool=start_pool,
    )

    return list(dataset)


def same(a, b):
    return all(torch.equal(a[key], b[key]) for key in a)


# --------------------------------------------------------------------------
# The stream resumes where it stopped
# --------------------------------------------------------------------------

def test_seeking_to_a_pool_reproduces_the_stream_exactly(shards):
    '''``start_pool=k`` yields the tail an uninterrupted stream yields from k.

    Tensor for tensor, not statistically.  This is what makes the resume a
    continuation rather than a plausible-looking restart, and it is why each
    pool's permutation is seeded from ``(pass, pool)`` and not drawn from a
    generator whose state depends on how many pools came before it.
    '''
    whole = stream(shards)
    pools = sorted({int(batch['pool']) for batch in whole})
    assert len(pools) >= 4, f'need several pools to seek between, got {pools}'

    for target in pools[1:]:
        tail = stream(shards, start_pool=target)
        expected = [b for b in whole if int(b['pool']) >= target]

        assert len(tail) == len(expected), f'pool {target}: {len(tail)} vs {len(expected)}'
        assert all(same(got, want) for got, want in zip(tail, expected)), f'pool {target}'


def test_the_shard_order_is_advanced_over_the_passes_a_resume_skips(shards):
    '''A resume into pass 1 must see pass 1's shard order, not pass 0's.

    The order RNG is shuffled once per pass *including* the skipped ones, which
    is the only reason this holds.  Drop that and a resumed run reads the
    shards in the order the first pass used - a different stream that still
    trains, on a schedule that still looks right.
    '''
    whole = stream(shards, passes=2)
    per_pass = {int(b['epoch']) for b in whole}
    assert per_pass == {0, 1}

    first_of_pass_one = min(int(b['pool']) for b in whole if int(b['epoch']) == 1)
    resumed = stream(shards, start_pool=first_of_pass_one, passes=2)

    assert all(int(b['epoch']) == 1 for b in resumed)
    assert same(resumed[0], next(b for b in whole if int(b['pool']) == first_of_pass_one))


def test_the_stream_never_restarts_the_epoch(shards):
    '''Pools come out in order and a resume picks the next one, not the first.'''
    whole = stream(shards)
    ordinals = [int(b['pool']) for b in whole]

    assert ordinals == sorted(ordinals)
    assert ordinals[0] == 0

    midpoint = ordinals[len(ordinals) // 2]
    resumed = stream(shards, start_pool=midpoint)

    assert int(resumed[0]['pool']) == midpoint
    assert min(int(b['pool']) for b in resumed) == midpoint


# --------------------------------------------------------------------------
# The checkpoint carries what it claims to
# --------------------------------------------------------------------------

@pytest.fixture
def pieces(tmp_path):
    '''A tiny model, its optimiser, and the progress dict the trainer keeps.'''
    config = RegressiveConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64,
                              dropout=0.0, history=HISTORY, n_classes=7)
    model = RegressiveFogOfWar(config)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # One real step, so the optimiser state is not empty - an empty one would
    # round-trip whatever this function did.
    piece = torch.randint(0, 7, (2, HISTORY, 64))
    side = torch.randint(0, 3, (2, HISTORY, 64))
    visibility = torch.randint(0, 2, (2, HISTORY, 64))
    model(piece, side, visibility).sum().backward()
    optimiser.step()

    progress = {
        'step': 137, 'samples': 137 * 64, 'epoch': 1, 'pool': 9,
        'pools': [9, 11, 10, 9], 'elapsed': 1234.5, 'best': 0.42,
        'planned_global_batch': 64, 'world_size': 2,
    }

    return config, model, optimiser, progress


def test_a_checkpoint_round_trips_bit_for_bit(tmp_path, pieces):
    '''Weights, optimiser state, step, data position and RNG all come back.'''
    config, model, optimiser, progress = pieces

    args = th.parse_args([
        '--schedule', 'wsd', '--max-steps', '1000', '--device', 'cpu',
        '--log-dir', str(tmp_path),
    ])
    path = th.save_checkpoint(
        tmp_path / 'ckpt-000000137.pt', model, optimiser, progress, args,
        config, [th.rng_state(), th.rng_state()],
    )

    state = torch.load(path, map_location='cpu', weights_only=False)

    assert state['format'] == th.CHECKPOINT_FORMAT
    assert (state['step'], state['pool'], state['epoch']) == (137, 9, 1)
    assert state['data']['world_size'] == 2
    assert state['pools'] == [9, 11, 10, 9]
    assert len(state['rng']) == 2

    # No `module.` prefix, so this loads into a bare model for ONNX export.
    assert not any(key.startswith('module.') for key in state['model'])

    reloaded = RegressiveFogOfWar(RegressiveConfig(**state['config']))
    reloaded.load_state_dict(state['model'])
    for (name, before), after in zip(model.state_dict().items(),
                                     reloaded.state_dict().values()):
        assert torch.equal(before, after), name

    fresh = torch.optim.AdamW(reloaded.parameters(), lr=1e-3)
    fresh.load_state_dict(state['optimiser'])
    assert fresh.state_dict()['state'][0]['step'] == \
        optimiser.state_dict()['state'][0]['step']


def test_the_rng_state_restores_the_next_draw(tmp_path, pieces):
    '''Which is what makes the step after a resume the step that was coming.'''
    saved = th.rng_state()
    expected = (np.random.rand(), torch.randn(3).tolist())

    np.random.rand(100)
    torch.randn(100)

    th.set_rng_state(saved)
    assert (np.random.rand(), torch.randn(3).tolist()) == expected


def test_resuming_refuses_an_architecture_change_and_allows_a_longer_schedule(tmp_path):
    '''The whole point of the split: extend a run, never reshape one.'''
    base = ['--schedule', 'wsd', '--device', 'cpu', '--log-dir', str(tmp_path)]
    args = th.parse_args(base + ['--max-steps', '1000'])
    config = th.model_config(args)

    state = {
        'config': config.to_dict(),
        'schedule': {field: getattr(args, field) for field in sched.SCHEDULE_FIELDS},
    }

    # Same shape, longer schedule: allowed, and reported.
    longer = th.parse_args(base + ['--max-steps', '5000'])
    changed = th.check_resumable(state, th.model_config(longer), longer, log)
    assert changed['max_steps'] == (1000, 5000)

    # A branched short decay off a stable-phase checkpoint: also allowed.
    branch = th.parse_args(base + ['--max-steps', '600', '--decay-steps', '100'])
    assert th.check_resumable(state, th.model_config(branch), branch, log)

    for flag, value in (('--d-model', '384'), ('--n-layers', '8'),
                        ('--history', '6'), ('--d-ff', '2048')):
        wider = th.parse_args(base + ['--max-steps', '1000', flag, value])
        with pytest.raises(SystemExit, match='architecture changed'):
            th.check_resumable(state, th.model_config(wider), wider, log)


def test_the_schedule_is_a_function_of_samples_not_of_this_process(tmp_path):
    '''So a 2-GPU checkpoint resumed on 1 GPU lands on the same LR curve.

    The schedule is read off ``samples / planned_global_batch``, not off a step
    counter, precisely so that halving the world size halves the step size and
    changes nothing about where on the curve the run is.
    '''
    args = th.parse_args(['--schedule', 'wsd', '--max-steps', '1000',
                          '--warmup-steps', '100', '--device', 'cpu',
                          '--log-dir', str(tmp_path)])

    planned = 1024
    samples = 400 * planned

    on_two = sched.schedule_position(samples, planned)
    on_one = sched.schedule_position(samples, planned)
    assert on_two == on_one == 400

    rate = sched.learning_rate(args, step=400, position=on_two)
    # Same place on the curve whatever the step counter says it is.
    assert sched.learning_rate(args, step=999999, position=on_two) == rate
    assert rate == pytest.approx(args.lr)


def test_each_worker_resumes_at_its_own_pool(tmp_path):
    """One number for every worker would skip data or re-read it; a vector does not.

    Workers get different shards and a pool's batch count depends on the games
    in it, so after a few thousand steps they are pools apart.  The vector is
    returned as-is when ``--workers`` still matches, and collapses to the
    *minimum* when it does not - re-reading at most a pool each rather than
    skipping whatever the laggards had not reached.
    """
    saved = {'pools': [17, 19, 18, 17], 'pool': 17}

    assert th.resume_pools(saved, workers=4, log=log) == [17, 19, 18, 17]
    assert th.resume_pools(saved, workers=2, log=log) == 17
    assert th.resume_pools(saved, workers=8, log=log) == 17

    # A checkpoint written before the vector existed still resumes, at its
    # single number.
    assert th.resume_pools({'pool': 42}, workers=4, log=log) == 42
    assert th.resume_pools({}, workers=4, log=log) == 0


def test_a_per_worker_vector_seeks_each_worker_independently(shards):
    """The dataset honours the vector, and an int still means "all of them"."""
    dataset = HistoryPositions(
        shards, 4, HISTORY, pool_shards=2, seed=7, passes=1,
        perspective='both', pad_early=True, start_pool=[0, 2, 1],
    )

    assert [dataset.start_pool_of(w) for w in range(3)] == [0, 2, 1]
    assert dataset.start_pool_of(4) == 2                 # wraps, rather than raising

    flat = HistoryPositions(
        shards, 4, HISTORY, pool_shards=2, seed=7, passes=1,
        perspective='both', pad_early=True, start_pool=3,
    )
    assert [flat.start_pool_of(w) for w in range(3)] == [3, 3, 3]


def test_the_vector_survives_the_trip_into_the_loader_workers(shards):
    """The seek has to happen in the worker processes, where the stream lives.

    ``start_pool`` is read inside ``__iter__``, which runs after the dataset has
    been pickled into each worker.  Checked through ``histories_loader`` with
    real workers, because that is the path the trainer uses and the one where a
    per-worker position could quietly collapse to worker 0's.
    """
    from src.history import histories_loader

    loader = histories_loader(
        shards, 4, HISTORY, workers=2, pool_shards=2, seed=7, passes=1,
        pin_memory=False, perspective='both', pad_early=True, start_pool=[1, 0],
    )

    first = {}
    for batch in loader:
        worker = int(batch['worker'])
        first.setdefault(worker, int(batch['pool']))
        if len(first) == 2:
            break

    assert first == {0: 1, 1: 0}


def test_every_batch_says_which_worker_drew_it(shards):
    """Which is the only way the trainer can keep a position per worker."""
    batches = stream(shards, passes=1)

    assert batches, 'no batches at all'
    assert all(int(batch['worker']) == 0 for batch in batches)
    assert all('pool' in batch and 'epoch' in batch for batch in batches)


# --------------------------------------------------------------------------
# The CSVs stay clean
# --------------------------------------------------------------------------

def test_truncate_drops_exactly_the_rows_a_resume_will_write_again(tmp_path):
    '''And leaves a clean file alone, which is the common case.'''
    path = tmp_path / 'metrics.csv'
    rows = [{'step': step, 'hidden_loss': 1.0 / step} for step in (100, 200, 300, 400)]

    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['step', 'hidden_loss'])
        writer.writeheader()
        writer.writerows(rows)

    assert th.truncate_csv(path, 400, log) == 0
    assert th.truncate_csv(path, 500, log) == 0

    assert th.truncate_csv(path, 250, log) == 2

    with open(path, newline='') as handle:
        kept = [int(row['step']) for row in csv.DictReader(handle)]

    assert kept == [100, 200]
    assert th.truncate_csv(tmp_path / 'missing.csv', 10, log) == 0


def test_status_tells_the_batch_script_what_an_exit_code_cannot(tmp_path):
    """Three states, and chaining depends on telling them apart.

    ``torchrun`` reports its own exit 1 for any worker that exits non-zero, so
    the trainer's 42 never reaches the batch script - the file is the channel
    that survives.  And it carries what a code could not: ``clean`` is False
    until the process reaches its own wind-up, so a crash cannot be read as a
    stop and chained into the same crash for a week.
    """
    args = th.parse_args(['--schedule', 'wsd', '--max-steps', '1000',
                          '--name', 'fowhid', '--run-id', 'chain',
                          '--device', 'cpu', '--log-dir', str(tmp_path)])
    run = th.RunLog(args)
    path = run.directory / th.STATUS
    state = {'step': 250, 'samples': 250 * 1024, 'epoch': 0}

    # Start of an allocation: nothing has been concluded yet.
    th.write_status(run, finished=False, clean=False, state=state, args=args)
    at_start = json.loads(path.read_text())
    assert (at_start['clean'], at_start['finished']) == (False, False)
    assert at_start['step'] == 250
    assert at_start['run_id'] == 'chain'

    # Stopped on the clock with the schedule unfinished: the one case to chain.
    th.write_status(run, finished=False, clean=True, state=state, args=args,
                    position=250.0)
    worth_chaining = json.loads(path.read_text())
    assert (worth_chaining['clean'], worth_chaining['finished']) == (True, False)
    assert worth_chaining['position'] == 250.0
    assert worth_chaining['max_steps'] == 1000

    # Schedule spent: done, do not chain.
    th.write_status(run, finished=True, clean=True,
                    state={**state, 'step': 1000}, args=args, position=1000.0)
    done = json.loads(path.read_text())
    assert (done['clean'], done['finished']) == (True, True)

    run.close()


def test_a_new_metric_mid_run_does_not_misattribute_the_old_rows(tmp_path):
    """Adding a column between allocations must not shift the ones already written.

    The silent version of this bug: ``DictWriter`` is handed the record's own
    keys, so a wider record appends cleanly under a narrower header and every
    column past the insertion point reads as its neighbour.  The file parses,
    the plots move, and nothing says why.
    """
    args = th.parse_args(['--schedule', 'wsd', '--max-steps', '10',
                          '--name', 'fowhid', '--run-id', 'widen',
                          '--device', 'cpu', '--log-dir', str(tmp_path)])

    first = th.RunLog(args)
    first.row('val', {'step': 100, 'hidden_loss': 0.5})
    first.row('val', {'step': 200, 'hidden_loss': 0.4})
    first.close()

    # A later allocation reports one metric more.
    second = th.RunLog(args)
    second.row('val', {'step': 300, 'hidden_loss': 0.3, 'fair_hidden_loss': 0.31})
    second.close()

    path = second.directory / 'val.csv'
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))

    assert [r['step'] for r in rows] == ['300']
    assert rows[0]['fair_hidden_loss'] == '0.31'

    # The old rows are still readable, under their own header.
    with open(path.with_name('val.csv.0'), newline='') as handle:
        old_rows = list(csv.DictReader(handle))

    assert [r['step'] for r in old_rows] == ['100', '200']
    assert 'fair_hidden_loss' not in old_rows[0]

    # And an unchanged column set still just appends, which is the common case.
    third = th.RunLog(args)
    third.row('val', {'step': 400, 'hidden_loss': 0.2, 'fair_hidden_loss': 0.21})
    third.close()

    with open(path, newline='') as handle:
        assert [r['step'] for r in csv.DictReader(handle)] == ['300', '400']
    assert not path.with_name('val.csv.1').exists()


def test_pruning_keeps_the_newest_and_never_touches_best(tmp_path):
    for step in (10, 20, 30, 40, 50):
        (tmp_path / f'ckpt-{step:09d}.pt').write_bytes(b'x')
    (tmp_path / 'best.pt').write_bytes(b'x')

    dropped = th.prune_checkpoints(tmp_path, keep=2)

    assert [path.name for path in dropped] == [
        'ckpt-000000010.pt', 'ckpt-000000020.pt', 'ckpt-000000030.pt'
    ]
    assert [step for step, _ in th.checkpoint_steps(tmp_path)] == [40, 50]
    assert (tmp_path / 'best.pt').exists()

    assert th.prune_checkpoints(tmp_path, keep=0) == []
    assert len(th.checkpoint_steps(tmp_path)) == 2


def test_auto_resume_picks_this_runs_highest_step(tmp_path):
    '''Highest step, not newest mtime, and only inside this run's directory.'''
    args = th.parse_args(['--schedule', 'wsd', '--max-steps', '10',
                          '--name', 'fowhid', '--run-id', 'mine',
                          '--device', 'cpu', '--log-dir', str(tmp_path)])

    mine = tmp_path / 'fowhid-mine' / 'checkpoints'
    other = tmp_path / 'fowhid-theirs' / 'checkpoints'
    for directory in (mine, other):
        directory.mkdir(parents=True)

    assert th.find_resume(args) is None

    (mine / 'ckpt-000000100.pt').write_bytes(b'x')
    (mine / 'ckpt-000000300.pt').write_bytes(b'x')
    (mine / 'ckpt-000000200.pt').write_bytes(b'x')
    # Newer on disk, higher step, wrong run: must be ignored.
    (other / 'ckpt-000009000.pt').write_bytes(b'x')

    assert th.find_resume(args) == mine / 'ckpt-000000300.pt'

    args.resume = 'none'
    assert th.find_resume(args) is None
