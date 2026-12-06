'''Train the opponent-only history model, data-parallel across GPUs.

A sibling of ``src/train_regressive.py`` for the same reason that one is a
sibling of ``src/train.py``: the run shape, the logging, the metric plumbing and
the checkpoint dance are imported from there rather than reimplemented, and what
differs is only what has to.  Four things do.

**The head is opponent-only.**  Seven classes, loss on hidden squares alone -
see ``src/hidden.py`` for why that is forced rather than chosen.

**Both points of view.**  ``src/preprocess.py`` only ever read
``white_board``; a bot plays both sides, so black is read too and canonicalised
into white's coordinates.  ``val.csv`` reports the two apart, because in this
corpus black's opponent is the higher-rated side and so they are not the same
task.

**The run is not bounded by the allocation.**  ``--schedule wsd`` has a stable
phase, so a checkpoint from it is a legitimate place to continue from and a run
can be extended by raising ``--max-steps`` as many times as the queue allows.
fowhist-23105760 could not be: it spent its full 24 hours and annealed its
cosine to the floor, so it is a finished run rather than a long one.

**Two GPUs.**  The model is ~10M parameters, so the gradient all-reduce is tens
of megabytes over NVLink and there is nothing to shard; DDP is the whole of the
parallelism.  What needs care is everything around it, and most of this file is
that:

*The RAM cache is not loaded twice.*  ``ShardBytes`` holds the compressed corpus
so the parallel filesystem is read once, and the comment explaining it relies on
the DataLoader *forking* workers that inherit the buffer copy-on-write.  Under
``torchrun`` the ranks are not forks of a common parent, so the naive port reads
~21 GB per GPU and that reasoning silently stops holding.  Each rank is handed a
disjoint slice of the shards and caches only that slice, which is the same fact
as each rank reading disjoint data.

*The data position is global and structural.*  A checkpoint records how many
pools each loader worker had finished, not how many samples went past, so a
resume seeks without decompressing what it is skipping - and lands on the same
point of the learning-rate curve whether it comes back on one GPU or two.

*SIGUSR1 has to arrive, and both ranks have to act on it at the same step.*  The
signal is delivered to the ranks by the batch script, not through torchrun - see
``scripts/train_hidden.sbatch`` for why that matters - and the ranks agree on
when to stop with an all-reduce, so no rank is left in a collective waiting for
one that has already gone.
'''

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from src import hidden as hid
from src import preprocess as pp
from src import schedule as sched
from src.history import (
    PERSPECTIVE_CHOICES,
    PERSPECTIVE_NAMES,
    encode_histories,
    histories_loader,
    perspectives_of,
)
from src.model import N_OPPONENT_CLASSES
from src.regressive import (
    DEFAULT_HISTORY,
    RegressiveConfig,
    RegressiveFogOfWar,
    parameter_breakdown,
    parameter_count,
)
from src.train import Interrupted, RunLog, Totals, environment, parameter_groups

REPO = Path(__file__).resolve().parent.parent

#: Exit code for "the allocation ran out before the schedule did".  SLURM's own
#: --requeue does not cover a process that caught SIGUSR1 and exited 0, so the
#: batch script needs to be told.
#:
#: Under ``torchrun`` this code does not survive: the launcher reports its own
#: exit 1 for any worker that exits non-zero, so a batch script keying on 42
#: would never see it.  :data:`STATUS` is the channel that does survive, and it
#: carries more than a code could - see :func:`write_status`.
UNFINISHED = 42

#: Where rank 0 records whether this allocation left a finished run behind.
STATUS = 'status.json'

#: Version of the checkpoint layout, so a future change can refuse politely.
CHECKPOINT_FORMAT = 3


# --------------------------------------------------------------------------
# Distributed plumbing
# --------------------------------------------------------------------------

class Cluster:
    '''Rank, device and the collectives, with single-process as a real case.

    Running without ``torchrun`` is not a special path to be tested later: it is
    how the unit tests run, how a smoke test on a login node runs, and how a
    two-GPU checkpoint is verified to resume on one GPU.  So every collective
    here degrades to the identity when there is no process group.
    '''

    def __init__(self, device='cuda', timeout_minutes=60):
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.distributed = self.world_size > 1

        if device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = f'cuda:{self.local_rank}'
        else:
            self.device = device

        if self.distributed:
            # The generous timeout is for the RAM cache: each rank reads ~10 GB
            # off a shared parallel filesystem before it gets here, and a rank
            # that was unlucky with the filesystem must not be declared dead.
            dist.init_process_group(
                backend='nccl' if self.device.startswith('cuda') else 'gloo',
                timeout=timedelta(minutes=timeout_minutes),
            )

    @property
    def main(self):
        return self.rank == 0

    def barrier(self):
        if self.distributed:
            dist.barrier()

    def sum_(self, tensor):
        '''In-place all-reduce by sum; the identity on one process.'''
        if self.distributed:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def any_(self, flag):
        '''True if ``flag`` is true on *any* rank.

        A max-reduce rather than a broadcast from rank 0.  The requirement is
        that both ranks leave the loop at the same step, and SLURM's signal may
        land on either of them - with ``--signal=B:`` it is relayed by the batch
        script to both, but a broadcast from rank 0 would still make rank 0 the
        single point of failure for stopping at all.  A max-reduce means whoever
        hears it first stops everyone.
        '''
        if not self.distributed:
            return bool(flag)

        carrier = torch.tensor([1 if flag else 0], device=self.device)
        dist.all_reduce(carrier, op=dist.ReduceOp.MAX)

        return bool(carrier.item())

    def any_many(self, flags):
        """``flags`` as the ranks agree them: true where it is true anywhere.

        One collective for all of them rather than one each, because they are
        decided at the same point and the ``.item()`` behind any of them is a
        device synchronisation.

        This exists because of what killed job 31663977.  Every flag here is
        derived from ``time.monotonic()``, which is **per-process**: "twenty
        minutes are up" is a question each rank answers for itself, and the
        ranks do not answer it on the same step.  The skew is not even a race -
        rank 0 starts its timers measurably later than the others because it
        alone builds the :class:`~src.train.RunLog`, writes ``env.json`` and
        logs the config before the loop - and it is larger than one step.

        A rank acting on its own answer is a collective mismatch.  The rank
        that says yes enters ``all_gather_object`` to collect the RNG states;
        the rank that says no enters the next step's gradient all-reduce.
        Neither can complete, nothing is logged, and the job sits there until
        NCCL's watchdog aborts both ranks an hour later.  Agreeing first costs
        one 4-element all-reduce per ``--stop-check-every`` steps.
        """
        names = sorted(flags)
        if not self.distributed:
            return {name: bool(flags[name]) for name in names}

        carrier = torch.tensor([1 if flags[name] else 0 for name in names],
                               dtype=torch.int32, device=self.device)
        dist.all_reduce(carrier, op=dist.ReduceOp.MAX)

        return {name: bool(value) for name, value in zip(names, carrier.tolist())}

    def gather_objects(self, payload):
        '''Every rank's ``payload``, in rank order, on every rank.'''
        if not self.distributed:
            return [payload]

        box = [None] * self.world_size
        dist.all_gather_object(box, payload)

        return box

    def shutdown(self):
        if self.distributed:
            dist.destroy_process_group()


class Quiet:
    '''A :class:`~src.train.RunLog` stand-in for the ranks that must not write.

    Only rank 0 owns ``logs/<run>/``: one writer for ``metrics.csv``,
    ``val.csv``, ``progress.json`` and the checkpoints means no interleaved rows
    and no two processes renaming the same temp file.  The other ranks still
    want to *say* things - torchrun prefixes their stdout with the rank - so the
    logger is real and only the files are not.
    '''

    def __init__(self, args, rank):
        import logging
        import sys

        self.directory = Path(args.log_dir) / f'{args.name}-{run_stamp(args)}'
        self.checkpoints = self.directory / 'checkpoints'

        self.log = logging.getLogger(f'fow.rank{rank}')
        self.log.setLevel(logging.INFO)
        self.log.handlers.clear()

        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(f'%(asctime)s rank{rank} %(levelname)-7s %(message)s',
                              '%H:%M:%S')
        )
        self.log.addHandler(handler)

    def write_json(self, name, payload):
        pass

    def row(self, name, record):
        pass

    def close(self):
        pass


def run_stamp(args):
    '''The directory suffix, which is what makes a run one run across jobs.'''
    return (getattr(args, 'run_id', None)
            or os.environ.get('SLURM_JOB_ID')
            or time.strftime('%Y%m%d-%H%M%S'))


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Train the opponent-only history model on two GPUs.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group('data')
    data.add_argument('--shards', default=os.environ.get('FOW_PROCESSED', str(pp.PROCESSED_DIR)))
    data.add_argument('--max-shards', type=int, default=0)
    data.add_argument('--val-shards', type=int, default=32)
    data.add_argument('--split-seed', type=int, default=0)
    data.add_argument('--workers', type=int, default=12,
                      help='loader workers per rank')
    data.add_argument('--pool-shards', type=int, default=4)
    data.add_argument('--no-cache', action='store_true')
    data.add_argument('--cache-threads', type=int, default=8)
    data.add_argument('--perspective', choices=PERSPECTIVE_CHOICES, default='both')
    data.add_argument('--no-pad-early', dest='pad_early', action='store_false',
                      help='drop the first T-1 plies of each game instead of '
                           'padding them with the starting position')
    data.set_defaults(pad_early=True)

    shape = parser.add_argument_group('model')
    shape.add_argument('--history', type=int, default=DEFAULT_HISTORY)
    shape.add_argument('--d-model', type=int, default=320)
    shape.add_argument('--n-heads', type=int, default=4)
    shape.add_argument('--n-layers', type=int, default=6)
    shape.add_argument('--d-ff', type=int, default=1280)
    shape.add_argument('--dropout', type=float, default=0.0)
    shape.add_argument('--pad-attention-mask', action='store_true',
                       help='hide padded plies from the time axis as well as '
                            'from the loss')

    fit = parser.add_argument_group('optimiser')
    fit.add_argument('--batch-size', type=int, default=512,
                     help='windows per GPU; the global batch is this times the '
                          'world size')
    fit.add_argument('--lr', type=float, default=7e-4)
    fit.add_argument('--min-lr-frac', type=float, default=0.05)
    fit.add_argument('--warmup-steps', type=int, default=2000)
    fit.add_argument('--weight-decay', type=float, default=0.01)
    fit.add_argument('--beta1', type=float, default=0.9)
    fit.add_argument('--beta2', type=float, default=0.95)
    fit.add_argument('--grad-clip', type=float, default=1.0)

    run = parser.add_argument_group('run')
    sched.add_arguments(run)
    run.add_argument('--name', default='fowhid')
    run.add_argument('--run-id', default=None,
                     help='directory suffix; defaults to $SLURM_JOB_ID so a '
                          'requeued job keeps appending to the same run')
    run.add_argument('--log-dir', default=str(REPO / 'logs'))
    run.add_argument('--log-every', type=int, default=100)
    run.add_argument('--val-every', type=int, default=2000)
    run.add_argument('--val-batches', type=int, default=32,
                     help='per rank; the reported numbers are all-reduced')
    run.add_argument('--checkpoint-minutes', type=float, default=20.0)
    run.add_argument('--keep-checkpoints', type=int, default=3)
    run.add_argument('--stop-check-every', type=int, default=10)
    run.add_argument('--resume', default='auto')
    run.add_argument('--seed', type=int, default=0)
    run.add_argument('--no-compile', action='store_true')
    run.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run.add_argument('--verify-batches', type=int, default=2)
    run.add_argument('--smoke', action='store_true')
    run.add_argument('--smoke-minutes', type=float, default=0.0,
                     help='stop after this many minutes whatever the schedule '
                          'says; for the smoke run only')
    run.add_argument('--stop-after-steps', type=int, default=0,
                     help='checkpoint and exit after this many steps of *this* '
                          'invocation, exactly as SIGUSR1 would. A deterministic '
                          'stand-in for the signal, so a test can prove a resume '
                          'lands where it should without racing a clock')

    args = parser.parse_args(argv)

    if args.smoke:
        args.max_shards = args.max_shards or 12
        args.val_shards = min(args.val_shards, 4)
        args.workers = min(args.workers, 2)
        args.batch_size = min(args.batch_size, 64)
        args.max_steps = args.max_steps or 60
        args.log_every = 10
        args.val_every = 20
        args.val_batches = 2
        args.warmup_steps = 5
        args.no_cache = True
        args.no_compile = True
        args.checkpoint_minutes = min(args.checkpoint_minutes, 0.5)
        args.log_dir = str(Path(args.log_dir) / 'smoke')

    if args.schedule == 'time' and not args.hours:
        raise SystemExit('--schedule time needs --hours')
    if args.schedule != 'time' and not (args.max_steps or args.epochs):
        raise SystemExit(f'--schedule {args.schedule} needs --max-steps or --epochs')

    return args


def model_config(args):
    return RegressiveConfig(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        d_ff=args.d_ff, dropout=args.dropout, history=args.history,
        n_classes=N_OPPONENT_CLASSES,
    )


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

def unwrap(model):
    '''The bare module inside however many wrappers are on it.

    ``torch.compile`` leaves an ``OptimizedModule`` with ``_orig_mod``, DDP
    leaves a ``DistributedDataParallel`` with ``module``, and this file applies
    them in that order.  Unwrapping by name in a loop rather than by assuming
    the order means the checkpoint has bare keys - no ``module.`` prefix, no
    ``_orig_mod.`` prefix - and so loads into a plain
    :class:`~src.regressive.RegressiveFogOfWar` on a CPU, which is what the ONNX
    export needs.
    '''
    while True:
        for attribute in ('module', '_orig_mod'):
            if hasattr(model, attribute):
                model = getattr(model, attribute)
                break
        else:
            return model


def rng_state():
    '''This rank's random state, all four generators of it.'''
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()

    return state


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu()
                        if hasattr(state['torch'], 'cpu') else state['torch'])

    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['cuda'].cpu()
                                 if hasattr(state['cuda'], 'cpu') else state['cuda'])


def resume_pools(saved, workers, log):
    """Where each loader worker should pick the stream up again.

    A checkpoint holds one pool ordinal per worker, because workers do not
    advance in lockstep: each is handed a different slice of the shards and a
    pool's batch count depends on the lengths of the games in it.  Collapsing
    that to one number costs data either way - the maximum skips whatever the
    lagging workers had not reached, the minimum re-reads whatever the leading
    ones had already done - so the vector is what gets saved.

    When ``--workers`` changes the mapping is meaningless, and the minimum is
    the right fallback: it re-reads at most one pool per worker and skips
    nothing, which is the error worth having.
    """
    pools = saved.get('pools')

    if not pools:
        return int(saved.get('pool', 0))

    if len(pools) != max(1, workers):
        log.warning(
            f'checkpoint holds {len(pools)} worker position(s) and this run has '
            f'{max(1, workers)}; every worker resumes at pool {min(pools):,}, so '
            f'up to one pool each is read twice'
        )
        return int(min(pools))

    return [int(value) for value in pools]


def save_checkpoint(path, model, optimiser, progress, args, config, rngs):
    '''Write a checkpoint atomically: temp file, fsync, rename.

    The rename is what makes it atomic - a reader either sees the old file or
    the new one, never a half-written one - and the fsync is what makes that
    true across a node failure rather than only across a process exit, which is
    the failure this is actually insuring against.
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        'format': CHECKPOINT_FORMAT,
        'model': unwrap(model).state_dict(),
        'config': config.to_dict(),
        'optimiser': optimiser.state_dict(),
        'schedule': {field: getattr(args, field) for field in sched.SCHEDULE_FIELDS},
        'step': progress['step'],
        'samples': progress['samples'],
        'epoch': progress['epoch'],
        'pool': progress['pool'],
        'pools': list(progress['pools']),
        'elapsed': progress['elapsed'],
        'best': progress['best'],
        'planned_global_batch': progress['planned_global_batch'],
        'data': {
            'samples': progress['samples'],
            'pool': progress['pool'],
            'pools': list(progress['pools']),
            'epoch': progress['epoch'],
            'seed': args.seed,
            'world_size': progress['world_size'],
            'workers': args.workers,
            'batch_size': args.batch_size,
            'perspective': args.perspective,
            'pad_early': args.pad_early,
        },
        'rng': rngs,
        'args': vars(args),
    }

    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())

    tmp.replace(path)

    return path


def write_status(run, finished, clean, state, args, position=None):
    """Tell the batch script what this allocation did, in a file it can read.

    Three facts, and the batch script needs all three:

    ``clean``
        this process reached its own wind-up.  False while the allocation is
        running, and still false if it was killed - OOM, node failure, a bug -
        so a crash cannot be mistaken for a stop.  This is what keeps a chained
        job from resubmitting itself into a crash loop for a week.
    ``finished``
        the *schedule* is spent.  A run that is clean and not finished is the
        one case worth another allocation.
    ``step`` and ``position``
        for a person reading it, and so a chain's progress can be followed
        without parsing logs.

    Written at the start of every allocation as well as at the end, because a
    stale file from the previous one saying ``clean: true`` would be read as
    this allocation's answer.
    """
    run.write_json(STATUS, {
        'clean': bool(clean),
        'finished': bool(finished),
        'step': state['step'],
        'samples': state['samples'],
        'position': None if position is None else round(float(position), 1),
        'max_steps': args.max_steps,
        'epoch': state['epoch'],
        'allocation': os.environ.get('SLURM_JOB_ID'),
        'run_id': run_stamp(args),
    })


def checkpoint_steps(directory):
    '''``[(step, path)]`` for the numbered checkpoints, oldest first.'''
    found = []
    for path in Path(directory).glob('ckpt-*.pt'):
        try:
            found.append((int(path.stem.split('-')[1]), path))
        except (IndexError, ValueError):
            continue

    return sorted(found)


def prune_checkpoints(directory, keep):
    '''Keep the ``keep`` newest numbered checkpoints; ``best.pt`` is not one.'''
    if keep <= 0:
        return []

    found = checkpoint_steps(directory)
    dropped = found[:-keep] if len(found) > keep else []

    for _, path in dropped:
        path.unlink(missing_ok=True)

    return [path for _, path in dropped]


def find_resume(args):
    '''The checkpoint ``--resume`` points at, or ``None``.

    ``auto`` looks in *this run's* directory and takes the highest step - not
    the newest mtime across every run sharing the name, which is what
    ``src.train.find_resume`` does and which will happily resume a different
    run.  That distinction is the whole point here: one run spans many
    allocations, so there are many directories with this name and only one of
    them is this run.
    '''
    if args.resume in ('none', '', None):
        return None

    if args.resume != 'auto':
        return Path(args.resume)

    directory = Path(args.log_dir) / f'{args.name}-{run_stamp(args)}' / 'checkpoints'
    found = checkpoint_steps(directory)

    return found[-1][1] if found else None


def check_resumable(state, config, args, log):
    '''Refuse a resume that changes the architecture; allow one that changes the schedule.

    The split is exactly :class:`~src.regressive.RegressiveConfig`: everything in
    it sizes a tensor, so a mismatch would either fail to load or - worse, for
    ``history`` - load and mean something different.  The schedule lives outside
    it precisely so that extending a run is a supported operation rather than a
    thing you get away with.
    '''
    saved = dict(state.get('config') or {})
    current = config.to_dict()

    drift = {key: (saved.get(key), value)
             for key, value in current.items() if saved.get(key) != value}

    if drift:
        detail = ', '.join(f'{k}: {was!r} -> {now!r}' for k, (was, now) in drift.items())
        raise SystemExit(
            f'refusing to resume: the architecture changed ({detail}). '
            f'Start a new run, or pass the original values.'
        )

    was = state.get('schedule') or {}
    now = {field: getattr(args, field) for field in sched.SCHEDULE_FIELDS}
    changed = {k: (was.get(k), v) for k, v in now.items() if was.get(k) != v}

    if changed:
        detail = ', '.join(f'{k}: {old!r} -> {new!r}' for k, (old, new) in changed.items())
        log.info(f'schedule changed on resume (allowed): {detail}')

    return changed


# --------------------------------------------------------------------------
# CSV hygiene
# --------------------------------------------------------------------------

def truncate_csv(path, step, log):
    '''Drop rows past ``step`` so a resume cannot duplicate or overlap them.

    On a clean stop this does nothing: the wind-up checkpoint is written at the
    step the last row was logged at.  It earns its place on a *hard* stop - a
    node failure, an OOM, a SIGKILL - where the newest checkpoint is up to
    ``--checkpoint-minutes`` behind the newest row, and those rows are about to
    be lived through a second time.  Measured on fowhist-23105760, whose stop
    was clean: 4,298 metric rows, zero duplicated steps, monotonic.
    '''
    path = Path(path)
    if not path.exists():
        return 0

    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
        fields = rows[0].keys() if rows else None

    kept = [row for row in rows if int(row['step']) <= step]

    if len(kept) == len(rows):
        return 0

    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(kept)
    tmp.replace(path)

    log.info(f'{path.name}: dropped {len(rows) - len(kept)} row(s) past step {step:,}')

    return len(rows) - len(kept)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

@torch.no_grad()
def validate(model, loader, args, cluster, device):
    '''One pass over held-out shards, split by perspective and by ply.

    Every number is summed across ranks before any division, which is the only
    way to get the right answer: each rank validates its own shards, so a rank
    that happened to draw more hidden queens must not be averaged with equal
    weight against one that drew fewer.  Summing the numerators and denominators
    and dividing once is exact.

    The newest ply alone, as ``src/train_regressive.py`` does, so these numbers
    stay comparable with ``logs/fowhist-*/val.csv``.  Training uses all T.

    Seven slices, and the one to read first is ``fair_*``: white's perspective
    and full windows, which is what fowhist-23105760 was measured on.  The
    others are this run measuring itself on data the old one was never given -
    black's side, and the padded early-game windows - so they are progress
    reports, not comparisons.
    '''
    model.eval()

    overall = Totals(device, n=hid.HIDDEN_SUMS)
    by_ply = [Totals(device, n=hid.HIDDEN_SUMS) for _ in hid.PLY_BUCKET_NAMES]
    by_side = [Totals(device, n=hid.HIDDEN_SUMS) for _ in PERSPECTIVE_NAMES]
    full_window = Totals(device, n=hid.HIDDEN_SUMS)
    fair = Totals(device, n=hid.HIDDEN_SUMS)
    recall = hid.Recall(device)

    seen = 0
    for batch in loader:
        view = batch['view'].to(device, non_blocking=True)
        truth = batch['truth'].to(device, non_blocking=True)
        en_passant = batch['en_passant'].to(device, non_blocking=True)
        keep = batch['keep'].to(device, non_blocking=True)
        ply = batch['ply'].to(device, non_blocking=True)
        side = batch['perspective'].to(device, non_blocking=True)

        fields = encode_histories(view, truth, en_passant, keep)

        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device.startswith('cuda')):
            logits = model(
                fields['piece'], fields['side'], fields['visibility'],
                keep if args.pad_attention_mask else None,
            )

        logits = logits[:, -1].float()
        target = fields['opponent'][:, -1]
        is_hidden = fields['hidden'][:, -1]

        _, sums = hid.step_sums(logits, target, is_hidden)
        overall.add(sums)

        bucket = hid.ply_bucket(ply)
        for index in range(len(by_ply)):
            mask = is_hidden & (bucket == index)[:, None]
            by_ply[index].add(hid.step_sums(logits, target, mask)[1])

        for index in range(len(by_side)):
            mask = is_hidden & (side == index)[:, None]
            by_side[index].add(hid.step_sums(logits, target, mask)[1])

        # The slice fowhist-23105760 can be compared on: a window it could have
        # been given, with no padded ply in it.
        window = (ply >= args.history)
        full = is_hidden & window[:, None]
        full_window.add(hid.step_sums(logits, target, full)[1])

        # And the one it was *measured* on, which is narrower still: white's
        # perspective as well as a full window.  `fair_hidden_loss` and
        # `fair_hidden_piece_acc` are the two numbers that answer "did this run
        # beat fowhist", against 0.2414 and 0.7738 - see src/eval_hidden.py and
        # the table in the README.  Every other slice is this run measuring
        # itself on data the old one never saw.
        white = side == PERSPECTIVE_NAMES.index('white')
        fair.add(hid.step_sums(logits, target, is_hidden & (window & white)[:, None])[1])

        recall.add(torch.log_softmax(logits, dim=-1), target, is_hidden)

        seen += 1
        if seen >= args.val_batches:
            break

    model.train()

    def taken(totals):
        return cluster.sum_(totals.sums).tolist()

    report = hid.summarise(taken(overall))
    recall.all_reduce()
    report.update(recall.report())

    for name, totals in zip(hid.PLY_BUCKET_NAMES, by_ply):
        for key, value in hid.summarise(taken(totals)).items():
            report[f'{name}_{key}'] = value

    for name, totals in zip(PERSPECTIVE_NAMES, by_side):
        for key, value in hid.summarise(taken(totals)).items():
            report[f'{name}_{key}'] = value

    for key, value in hid.summarise(taken(full_window)).items():
        report[f'full_{key}'] = value

    for key, value in hid.summarise(taken(fair)).items():
        report[f'fair_{key}'] = value

    batches = torch.tensor([float(seen)], device=device)
    report['val_batches'] = int(cluster.sum_(batches).item())

    return report


# --------------------------------------------------------------------------
# The epoch estimate
# --------------------------------------------------------------------------

def samples_per_epoch(cache, subset_size, total_shards, perspectives, pad_early,
                      history, probe, log):
    '''How many training windows one pass over the corpus yields, estimated.

    Measured on ``probe`` shards and extrapolated, because the exact answer
    needs every shard decompressed and the question is only ever asked to turn
    ``--epochs`` into ``--max-steps``.  Logged as an estimate so that nobody
    reads the resulting step count as exact.
    '''
    from src.history import flatten_games
    from src.preprocess import decompress_shard

    counted = 0
    probe = min(probe, subset_size)

    for index in range(probe):
        shard = decompress_shard(cache.read(index))
        for perspective in perspectives:
            flat = flatten_games(shard, perspective)
            if pad_early:
                counted += len(flat[0])
            else:
                depth = np.arange(len(flat[0])) - flat[3]
                counted += int((depth >= history - 1).sum())

    per_shard = counted / max(probe, 1)
    estimate = int(per_shard * total_shards)

    log(f'~{per_shard:,.0f} windows per shard over {probe} probed, '
        f'~{estimate:,} per epoch across {total_shards:,} training shards '
        f'(estimate)')

    return estimate


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    cluster = Cluster(args.device, timeout_minutes=60)
    device = cluster.device

    run = RunLog(args) if cluster.main else Quiet(args, cluster.rank)
    log = run.log
    stop = Interrupted(log)

    # Written so the batch script can relay SIGUSR1 straight to the ranks
    # rather than through torchrun's agent, which would start a 30-second
    # SIGKILL clock on them.  See scripts/train_hidden.sbatch.
    pids = run.directory / 'pids'
    pids.mkdir(parents=True, exist_ok=True)
    (pids / f'rank{cluster.rank}.pid').write_text(str(os.getpid()))

    seed = args.seed + cluster.rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

    if cluster.main:
        run.write_json('env.json', environment())
        log.info(f'run directory: {run.directory}')
        log.info(f'environment: {json.dumps(environment())}')

    log.info(f'rank {cluster.rank} of {cluster.world_size} on {device}')

    if cluster.distributed and device.startswith('cuda') and cluster.world_size == 2:
        peer = 1 - cluster.local_rank
        try:
            direct = torch.cuda.can_device_access_peer(cluster.local_rank, peer)
        except Exception:                                  # pragma: no cover
            direct = None
        log.info(f'peer access {cluster.local_rank} -> {peer}: {direct} '
                 f'(nvidia-smi topo -m in the job output is the authority)')

    # ---- data ----------------------------------------------------------
    shards = pp.list_shards(args.shards)
    if args.max_shards:
        shards = shards[:args.max_shards]

    train_paths, val_paths = pp.split_shards(shards, args.val_shards, args.split_seed)

    if not train_paths or not val_paths:
        raise SystemExit(
            f'need shards on both sides of the split, got {len(train_paths):,} '
            f'train and {len(val_paths):,} validation from {len(shards):,}'
        )

    # Each rank takes a stride of the shards.  Disjoint data and a cache that is
    # ~1/world_size the size are the same decision - see the module docstring.
    mine_train = train_paths[cluster.rank::cluster.world_size]
    mine_val = val_paths[cluster.rank::cluster.world_size]

    if not mine_train or not mine_val:
        raise SystemExit(
            f'rank {cluster.rank} got {len(mine_train)} train and '
            f'{len(mine_val)} validation shards - raise --max-shards'
        )

    log.info(f'{len(shards):,} shards: {len(train_paths):,} train, '
             f'{len(val_paths):,} validation; this rank holds '
             f'{len(mine_train):,} + {len(mine_val):,}')

    cache = pp.ShardBytes(
        mine_train + mine_val, cache=not args.no_cache,
        threads=args.cache_threads, log=log.info,
    )
    train_subset = pp.ShardSubset(cache, range(len(mine_train)))
    val_subset = pp.ShardSubset(
        cache, range(len(mine_train), len(mine_train) + len(mine_val))
    )

    perspectives = perspectives_of(args.perspective)
    global_batch = args.batch_size * cluster.world_size

    if args.epochs and not args.max_steps:
        per_epoch = samples_per_epoch(
            cache, len(mine_train), len(train_paths), perspectives,
            args.pad_early, args.history, probe=2, log=log.info,
        )
        args.max_steps = max(1, int(args.epochs * per_epoch / global_batch))
        log.info(f'--epochs {args.epochs:g} -> --max-steps {args.max_steps:,} '
                 f'at a global batch of {global_batch:,}')

    # ---- model ---------------------------------------------------------
    config = model_config(args)
    model = RegressiveFogOfWar(config).to(device)

    log.info(f'model: {config}')
    log.info(f'parameters: {parameter_count(model):,}  {parameter_breakdown(model)}')
    log.info(f'tokens per step: {global_batch * args.history * 64:,} '
             f'({global_batch:,} windows x {args.history} plies x 64 squares)')
    log.info(f'schedule: {sched.describe(args)}')

    if cluster.main:
        run.write_json('model.json', {
            'config': config.to_dict(),
            'parameters': parameter_count(model),
            'breakdown': parameter_breakdown(model),
            'global_batch': global_batch,
            'world_size': cluster.world_size,
        })

    optimiser = torch.optim.AdamW(
        parameter_groups(model, args.weight_decay),
        lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8,
        fused=device.startswith('cuda'),
    )

    state = {'step': 0, 'samples': 0, 'epoch': 0, 'pool': 0,
             'pools': [0] * max(1, args.workers), 'elapsed': 0.0,
             'best': float('inf'), 'planned_global_batch': global_batch,
             'world_size': cluster.world_size}
    start_pool = 0

    checkpoint = find_resume(args)

    if checkpoint and Path(checkpoint).exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        check_resumable(saved, config, args, log)

        model.load_state_dict(saved['model'])
        optimiser.load_state_dict(saved['optimiser'])

        state.update({
            'step': saved['step'],
            'samples': saved['samples'],
            'epoch': saved.get('epoch', 0),
            'pool': saved.get('pool', 0),
            'elapsed': saved['elapsed'],
            'best': saved['best'],
            'planned_global_batch': saved.get('planned_global_batch', global_batch),
        })

        start_pool = resume_pools(saved, args.workers, log)
        state['pools'] = ([start_pool] * max(1, args.workers)
                          if isinstance(start_pool, int) else list(start_pool))

        rngs = saved.get('rng') or []
        if len(rngs) == cluster.world_size:
            set_rng_state(rngs[cluster.rank])
            log.info('restored this rank\'s random state')
        else:
            log.warning(
                f'checkpoint holds {len(rngs)} rank(s) of random state and this '
                f'run has {cluster.world_size}; reseeding from --seed instead'
            )

        if state['planned_global_batch'] != global_batch:
            log.warning(
                f'global batch was {state["planned_global_batch"]:,} and is now '
                f'{global_batch:,}; the schedule is read on samples, so the '
                f'learning-rate curve is preserved and only the step count differs'
            )

        log.info(f'resumed {checkpoint} at step {state["step"]:,}, '
                 f'{state["samples"]:,} samples, epoch {state["epoch"]}, '
                 f'pools {state["pools"]}')

        if cluster.main:
            for name in ('metrics', 'val'):
                truncate_csv(run.directory / f'{name}.csv', state['step'], log)
    else:
        log.info('starting from scratch')

    if cluster.main:
        write_status(run, finished=False, clean=False, state=state, args=args)

    cluster.barrier()

    if not args.no_compile:
        try:
            # Compile the inner module, then wrap in DDP: the other order puts
            # the all-reduce hooks inside the compiled region, where inductor
            # has to graph-break around them.
            model = torch.compile(model)
            log.info('compiled model')
        except Exception as error:                         # pragma: no cover
            log.warning(f'torch.compile unavailable ({error}); running eager')

    if cluster.distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[cluster.local_rank] if device.startswith('cuda') else None,
            gradient_as_bucket_view=True,
        )

    # ---- loaders -------------------------------------------------------
    train_loader = histories_loader(
        train_subset, args.batch_size, args.history, args.workers,
        pool_shards=args.pool_shards, seed=args.seed, passes=None,
        pin_memory=device.startswith('cuda'), perspective=args.perspective,
        pad_early=args.pad_early, rank=cluster.rank,
        world_size=cluster.world_size, start_pool=start_pool,
    )

    def val_loader():
        return histories_loader(
            val_subset, args.batch_size, args.history, min(args.workers, 2),
            pool_shards=args.pool_shards, seed=12345, passes=1,
            pin_memory=device.startswith('cuda'), perspective=args.perspective,
            pad_early=args.pad_early, rank=cluster.rank,
            world_size=cluster.world_size,
        )

    # ---- the mask still has to match the view it is paired with --------
    if args.verify_batches:
        checked = 0
        for batch in val_loader():
            view = batch['view'].to(device)
            truth = batch['truth'].to(device)
            en_passant = batch['en_passant'].to(device)
            plies = view.shape[1]

            wrong = pp.check_consistency(
                view.reshape(-1, 8, 8), truth.reshape(-1, 8, 8),
                en_passant.reshape(-1),
            )
            if wrong:
                raise RuntimeError(
                    f'rebuilt visibility mask disagrees with the recorded view '
                    f'on {wrong} squares - see src/preprocess.visibility_mask. '
                    f'With --perspective {args.perspective} this is the first '
                    f'thing to suspect: see src/preprocess.canonicalise.'
                )
            checked += 1
            if checked >= args.verify_batches:
                break

        log.info(f'visibility mask verified on '
                 f'{checked * args.batch_size * plies:,} boards '
                 f'({checked * args.batch_size:,} windows, '
                 f'perspective {args.perspective})')

    # ---- train ---------------------------------------------------------
    totals = Totals(device, n=hid.HIDDEN_SUMS)
    started = time.monotonic()

    # Test-only: backdate every rank but rank 0's checkpoint timer, so the
    # ranks straddle --checkpoint-minutes instead of crossing it together.
    # That is the shape of what killed job 31663977 - rank 0 starts its timer
    # last, because it alone builds the RunLog and writes env.json first, so
    # the others reach the threshold while it is still counting.  Set by
    # tests/test_collectives.py; never set in a real run.
    last_checkpoint = time.monotonic() - (
        float(os.environ.get('FOW_TEST_CLOCK_SKEW', '0') or 0) if cluster.rank else 0.0
    )
    window_started = time.monotonic()
    window_wait = 0.0
    window_steps = 0

    budget = args.hours * 3600 if args.schedule == 'time' else 0.0
    hard_stop = args.smoke_minutes * 60

    log.info(f'training: global batch {global_batch:,}, '
             f'{args.batch_size:,} per rank, {args.history} plies, '
             f'perspective {args.perspective}, '
             f'pad_early {args.pad_early}')

    batches = iter(train_loader)
    model.train()
    steps_here = 0

    while True:
        now = time.monotonic()
        elapsed = state['elapsed'] + (now - started)
        position = sched.schedule_position(
            state['samples'], state['planned_global_batch']
        )

        # Counted decisions need no agreement: samples, step and steps_here
        # are incremented in lockstep, so every rank reaches the same answer
        # on the same iteration by construction.
        if args.max_steps and position >= args.max_steps:
            log.info(f'step budget reached at step {state["step"]:,} '
                     f'(schedule position {position:,.0f})')
            break
        if args.stop_after_steps and steps_here >= args.stop_after_steps:
            log.info(f'--stop-after-steps reached at step {state["step"]:,} '
                     f'({steps_here:,} this invocation)')
            break

        # Clock decisions do.  See Cluster.any_many: time.monotonic() is
        # per-process, so each of these is a question the ranks answer at
        # different steps, and every one of them leads to a collective.  They
        # are resolved together, on a cadence rather than every step, because
        # the all-reduce behind them is a device synchronisation and --signal
        # gives minutes of warning rather than milliseconds.
        checkpoint_due = False
        if state['step'] % args.stop_check_every == 0:
            agreed = cluster.any_many({
                'stop': bool(stop),
                'budget': bool(budget) and elapsed >= budget,
                'smoke': bool(hard_stop) and (now - started) >= hard_stop,
                'checkpoint': (now - last_checkpoint) / 60 >= args.checkpoint_minutes,
            })
            if agreed['stop']:
                log.info(f'stopping at step {state["step"]:,} on request')
                break
            if agreed['budget']:
                log.info(f'time budget reached at step {state["step"]:,}')
                break
            if agreed['smoke']:
                log.info(f'--smoke-minutes reached at step {state["step"]:,}')
                break
            checkpoint_due = agreed['checkpoint']

        waiting = time.monotonic()
        batch = next(batches)
        window_wait += time.monotonic() - waiting

        view = batch['view'].to(device, non_blocking=True)
        truth = batch['truth'].to(device, non_blocking=True)
        en_passant = batch['en_passant'].to(device, non_blocking=True)
        keep = batch['keep'].to(device, non_blocking=True)

        fields = encode_histories(view, truth, en_passant, keep)

        rate = sched.learning_rate(
            args, state['step'], position=position,
            progress=(elapsed / budget) if budget else None,
        )
        for group in optimiser.param_groups:
            group['lr'] = rate

        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device.startswith('cuda')):
            logits = model(
                fields['piece'], fields['side'], fields['visibility'],
                keep if args.pad_attention_mask else None,
            )

        loss, sums = hid.step_sums(logits, fields['opponent'], fields['hidden'])

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimiser.step()

        sums[-2] = norm.detach()
        sums[-1] = torch.ones((), device=device)
        totals.add(sums)

        state['step'] += 1
        state['samples'] += global_batch
        state['pools'][int(batch['worker'].item())] = int(batch['pool'].item())
        state['pool'] = min(state['pools'])
        state['epoch'] = int(batch['epoch'].item())
        window_steps += 1
        steps_here += 1

        # ---- periodic logging ----
        if state['step'] % args.log_every == 0:
            got = cluster.sum_(totals.sums).tolist()
            totals.reset()

            record = hid.summarise(got)
            window = time.monotonic() - window_started
            steps = max(got[-1], 1)

            record.update({
                'step': state['step'],
                'samples': state['samples'],
                'epoch': state['epoch'],
                'pool': state['pool'],
                'hours': round(elapsed / 3600, 4),
                'lr': rate,
                'grad_norm': got[-2] / steps,
                'pos_per_s': window_steps * global_batch / max(window, 1e-9),
                'data_wait_frac': window_wait / max(window, 1e-9),
            })
            if device.startswith('cuda'):
                record['gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 2**30

            record = {'step': record.pop('step'), **record}

            if cluster.main:
                run.row('metrics', record)
                run.write_json('progress.json', record)

                log.info(
                    f"step {state['step']:>8,} | {elapsed / 3600:5.2f} h | "
                    f"hidden {record['hidden_loss']:.4f} | "
                    f"hid acc {record['hidden_acc']:.4f} "
                    f"(base {record['baseline']:.4f}) | "
                    f"piece acc {record['hidden_piece_acc']:.4f} | "
                    f"lr {rate:.2e} | {record['pos_per_s'] / 1e3:,.1f}k pos/s | "
                    f"wait {record['data_wait_frac']:.1%}"
                )

            window_started = time.monotonic()
            window_wait = 0.0
            window_steps = 0

        # ---- validation ----
        if state['step'] % args.val_every == 0:
            report = validate(model, val_loader(), args, cluster, device)
            report = {'step': state['step'], 'samples': state['samples'],
                      'hours': round(elapsed / 3600, 4), **report}

            if cluster.main:
                run.row('val', report)
                log.info(
                    f"  validation | hidden {report['hidden_loss']:.4f} | "
                    f"hid acc {report['hidden_acc']:.4f} | "
                    f"piece acc {report['hidden_piece_acc']:.4f} | "
                    f"P(true) {report['hidden_p_true']:.4f}"
                )
                log.info(
                    '  by ply     ' + '  '.join(
                        f'{name}:{report[f"{name}_hidden_piece_acc"]:.3f}'
                        for name in hid.PLY_BUCKET_NAMES
                    ) + f'   full-window:{report["full_hidden_piece_acc"]:.3f}'
                )
                log.info(
                    f'  vs fowhist loss {report["fair_hidden_loss"]:.4f} '
                    f'(0.2414)  piece acc {report["fair_hidden_piece_acc"]:.4f} '
                    f'(0.7738)  on white, full windows'
                )
                log.info(
                    '  by side    ' + '  '.join(
                        f'{name}:{report[f"{name}_hidden_piece_acc"]:.3f}'
                        for name in PERSPECTIVE_NAMES
                    )
                )
                log.info(
                    '  recall     ' + '  '.join(
                        f'{name}:{report[f"recall_{name}"]:.3f}'
                        for name in ('p', 'b', 'n', 'r', 'q', 'k')
                    )
                )

            # report['hidden_loss'] comes from an all-reduce, so every rank
            # holds the same bits and this comparison *should* agree on its
            # own.  It is routed through the collective anyway: the cost is one
            # all-reduce per validation, and the failure it protects against is
            # an hour of two idle H100s rather than a wrong number.
            if cluster.any_(report['hidden_loss'] < state['best']):
                state['best'] = report['hidden_loss']
                if cluster.main:
                    save_checkpoint(
                        run.checkpoints / 'best.pt', model, optimiser,
                        {**state, 'elapsed': elapsed}, args, config,
                        cluster.gather_objects(rng_state()),
                    )
                    log.info(f'  new best hidden loss {state["best"]:.4f} -> best.pt')
                else:
                    cluster.gather_objects(rng_state())

            window_started = time.monotonic()
            window_wait = 0.0
            window_steps = 0

        # ---- checkpoint on a timer ----
        # checkpoint_due was agreed at the top of this iteration, by every
        # rank, from the same all-reduce.  Reading the clock here instead is
        # the bug that killed job 31663977.
        if checkpoint_due:
            rngs = cluster.gather_objects(rng_state())
            if cluster.main:
                save_checkpoint(
                    run.checkpoints / f'ckpt-{state["step"]:09d}.pt', model,
                    optimiser, {**state, 'elapsed': elapsed}, args, config, rngs,
                )
                prune_checkpoints(run.checkpoints, args.keep_checkpoints)
                log.info(f'  checkpointed at step {state["step"]:,}')
            last_checkpoint = time.monotonic()

    # ---- wind up -------------------------------------------------------
    elapsed = state['elapsed'] + (time.monotonic() - started)
    position = sched.schedule_position(state['samples'], state['planned_global_batch'])

    # Why the schedule alone decides this, and not why the loop stopped: a run
    # that has reached its last scheduled step is finished whether it got there
    # on its own or was signalled on the way, and a run that has not is
    # unfinished however politely it left.  Everything downstream - the exit
    # code, the requeue, final.json against interrupted.json - follows from
    # this one line, so it is the schedule that gets to say.
    spent = bool(args.max_steps) and position >= args.max_steps
    if args.schedule == 'time' and budget:
        spent = spent or elapsed >= budget

    rngs = cluster.gather_objects(rng_state())
    if cluster.main:
        save_checkpoint(
            run.checkpoints / f'ckpt-{state["step"]:09d}.pt', model, optimiser,
            {**state, 'elapsed': elapsed}, args, config, rngs,
        )
        prune_checkpoints(run.checkpoints, args.keep_checkpoints)

    report = validate(model, val_loader(), args, cluster, device)
    report = {'step': state['step'], 'samples': state['samples'],
              'hours': round(elapsed / 3600, 4), **report}

    if cluster.main:
        run.row('val', report)
        run.write_json('final.json' if spent else 'interrupted.json', report)
        write_status(run, finished=spent, clean=True, state=state, args=args,
                     position=position)

        log.info(f'{"finished" if spent else "interrupted"} at step '
                 f'{state["step"]:,} ({position:,.0f} of '
                 f'{args.max_steps:,} scheduled) after {elapsed / 3600:.2f} h')
        log.info(f'hidden loss {report["hidden_loss"]:.4f}, '
                 f'hidden acc {report["hidden_acc"]:.4f}, '
                 f'piece acc {report["hidden_piece_acc"]:.4f}')

        if not spent:
            log.info(f'{args.max_steps - position:,.0f} scheduled steps left - '
                     f'exiting {UNFINISHED} so the batch script can requeue')

    run.close()
    cluster.barrier()
    cluster.shutdown()

    return report if spent else None


if __name__ == '__main__':
    raise SystemExit(0 if main() is not None else UNFINISHED)
