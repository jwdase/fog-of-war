'''Windows of consecutive plies, for :class:`~src.regressive.RegressiveFogOfWar`.

``src/preprocess.py`` flattens a shard into independent positions and forgets
which game each came from, which is all :class:`~src.model.FogOfWarNet` needs.
The history model needs the opposite: position ``i`` together with the ``T-1``
plies in front of it, and a promise that they belong to the same game.

Both facts are already in the shard - ``src/data.py`` writes one row per game,
``(games, plies, 8, 8)``, with a ``length`` saying where each game really ends -
so nothing has to be reprocessed.  What this module adds is the bookkeeping.

Why windows are gathered and not stored
---------------------------------------

The obvious implementation materialises ``(positions, T, 8, 8)`` and hands out
slices.  At ``T=8`` that is eight copies of the corpus: a pool of four shards
goes from ~21 MB to ~170 MB per loader worker, times twenty-four workers, for
data that is 87% duplicated - every ply appears in eight windows.

So the pool stays flat, exactly as ``FogPositions`` leaves it, and a batch is
gathered by *index*: ``B`` chosen positions become a ``(B, T)`` array of row
numbers, and one fancy-index produces the window.  At ``B=1024, T=8`` that is
8,192 rows of 64 bytes - half a megabyte - built per batch and thrown away.

The start of a game
-------------------

Position 3 of a game has no eighth-previous ply, so it cannot end a full
window.  With ``pad_early=False`` - how the fowhist-23105760 run was trained -
those plies are still supervised, just never as the *newest* slot: the time axis
is causal and every ply of a window is a target, so ply 3 is trained as the
fourth slot of the window ending at ply 7, conditioned on plies 0 to 3 and
nothing else, which is exactly its own history.

That is sound for training and silently wrong for *measuring*.  Validation
scores the newest slot alone, and a window can only end at ply >= T, so with
``pad_early=False`` no metric in ``logs/fowhist-23105760/val.csv`` says anything
about the first seven plies of a game - which is the position a bot is in every
time it opens one.

``pad_early=True`` closes that.  A position with fewer than ``T`` plies behind it
still ends a window; the slots that reach back past the first move are filled
with :data:`~src.preprocess.START_BOARD`, the position before anyone moved.
Three things make that honest rather than a hack:

*It is not a fiction.*  Before the game started the board really was the
starting position, and it had been for all eternity, so "eight plies ago" is a
true statement about a two-ply-old game.

*It needs no new vocabulary.*  The pad is a legal board, so ``e_piece``,
``e_side`` and ``e_visibility`` index it unchanged, and ``e_time`` keeps meaning
plies ago.  :data:`~src.preprocess.START_VIEW` is derived through
:func:`~src.preprocess.visibility_mask`, so a pad slot satisfies
``truth * mask == view`` and survives ``check_consistency``.

*It costs no attention mask.*  The module this file feeds attends along two
axes, and the docstring of :class:`~src.regressive.Attention` is emphatic that
an explicit mask is what knocks ``scaled_dot_product_attention`` off its flash
kernel - it asked for 16 GiB of backward workspace.  That is the *space* axis.
Padding is along *time*, where every slot is a whole 64-square board, so the
space axis stays ragged-free and keeps its kernel.  The time axis materialises
its own scores by hand already, precisely because SDPA was unusable there, so a
pad mask on it is one more ``masked_fill`` on a tensor that was being masked
anyway.  It is available as ``keep`` and off by default, because padding with a
real board makes it optional rather than necessary.

What pad slots are *not* is targets.  ``encode_histories`` clears ``hidden`` on
them, so they contribute no loss and land in no denominator: predicting the
opponent's back rank from the starting position is free, instantly memorised,
and would flatter every number in ``val.csv`` if it were counted.

Both points of view
-------------------

``src/data.py`` records ``white_board`` and ``black_board`` for every game and
``src/preprocess.py`` only ever read the first.  A bot plays both sides, so this
module reads both, and rewrites black into white's coordinates with
:func:`~src.preprocess.canonicalise` - flip the ranks, swap the colours - so
that everything downstream keeps its single convention: the observer negative,
its pawns advancing towards row 0.  The only thing that has to know is
:func:`~src.preprocess.ep_columns`, whose parity says which plies the
*opponent* moved on.

In this corpus black's opponent is the higher-rated side, so the two
perspectives are not the same task and ``val.csv`` reports them apart.
'''

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from src.model import N_SQUARES
from src.preprocess import (
    OPPONENT_PARITY,
    START_BOARD,
    START_VIEW,
    ShardSubset,                                          # noqa: F401 - re-exported
    _worker_setup,
    canonicalise,
    decompress_shard,
    encode_batch,
    ep_columns,
)

#: Which field of a shard is whose view.
VIEW_FIELD = {'white': 'white_board', 'black': 'black_board'}

#: How a perspective is written into a batch, for ``val.csv`` to split on.
PERSPECTIVE_CODE = {'white': 0, 'black': 1}
PERSPECTIVE_NAMES = ('white', 'black')

#: What ``--perspective`` may be.
PERSPECTIVE_CHOICES = ('white', 'black', 'both')


def perspectives_of(choice):
    '''``--perspective`` as the list of points of view to stream.'''
    if choice not in PERSPECTIVE_CHOICES:
        raise ValueError(f'perspective is one of {PERSPECTIVE_CHOICES}, got {choice!r}')

    return list(PERSPECTIVE_NAMES) if choice == 'both' else [choice]


def flatten_games(shard, perspective='white'):
    '''One shard flat, from one point of view, plus where each game starts.

    ``(view, truth, en_passant, start, ply)``.  The first three are
    :func:`~src.preprocess.flatten_plies`' output for this perspective;
    ``start`` is a ``(positions,)`` index saying which row is ply 0 of the game
    this position belongs to, and ``ply`` is how many plies had been played when
    this board was recorded.

    Games are contiguous and in order in the flat array - the mask is applied
    row-major over ``(games, plies)`` - so a window is a slice and "same game"
    is an inequality rather than a lookup.

    ``ply`` counts *plies played*, not array index: ``src/data.py`` records a
    board after every move and never records the starting position, so row 0 of
    a game is the board after one ply.  Counting it as 1 is what makes "a full
    window needs ``ply >= T``" true, and puts the boundary of the ``< 8`` metric
    bucket exactly at the first unpadded window.
    '''
    view = shard[VIEW_FIELD[perspective]].numpy()
    truth = shard['correct_board'].numpy()
    lengths = shard['length'].numpy().astype(np.int64)

    if perspective == 'black':
        view, truth = canonicalise(view), canonicalise(truth)

    en_passant = ep_columns(truth, OPPONENT_PARITY[perspective])
    real = np.arange(truth.shape[1])[None, :] < lengths[:, None]

    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    ply = np.broadcast_to(
        np.arange(1, truth.shape[1] + 1, dtype=np.int16), truth.shape[:2]
    )

    return (view[real], truth[real], en_passant[real],
            np.repeat(first, lengths), ply[real])


def pad_windows(take, history, start, view, truth, en_passant):
    '''Gather ``(len(take), history)`` windows, padding past the first move.

    Returns ``(view, truth, en_passant, keep)``.  ``keep`` is ``False`` exactly
    where a slot reaches back before ply 1 and has been filled with the starting
    position; see the module docstring for why that is the fill.

    The clamp is what keeps the gather in bounds: a slot that would index before
    its game's first row is pointed at that first row instead, gathered like any
    other, and then overwritten.  Indexing with the raw negative offsets would
    silently wrap into the previous game in the pool.
    '''
    # (T,) of how far back each slot reaches; the last slot ends the window.
    back = np.arange(history - 1, -1, -1)

    rows = take[:, None] - back[None, :]
    floor = start[take][:, None]

    pad = rows < floor
    rows = np.where(pad, floor, rows)

    window_view = view[rows]
    window_truth = truth[rows]
    window_ep = en_passant[rows]

    if pad.any():
        window_view[pad] = START_VIEW
        window_truth[pad] = START_BOARD
        window_ep[pad] = -1

    return window_view, window_truth, window_ep, ~pad


class HistoryPositions(IterableDataset):
    '''Shuffled batches of ``T``-ply windows, streamed from shards.

    The pooling and shuffling are :class:`~src.preprocess.FogPositions`' - the
    positions a batch is drawn from come from four shards at once so that a
    batch is not forty consecutive plies of the same game - with the window
    gather on top.  Note that shuffling stays over *target* plies: the windows
    two neighbouring targets pull in overlap by seven eighths, but they are
    never in the same batch, which is what the shuffle is for.

    With ``perspective='both'`` a shard is decompressed once and flattened
    twice, and the two points of view go into the same pool, so a batch mixes
    them and neither gets a systematically different learning rate.

    Ranks read disjoint data because they are handed disjoint ``shards`` - the
    slicing happens once, in ``src.train_hidden``, where it can also make each
    rank's :class:`~src.preprocess.ShardBytes` hold only that rank's bytes.
    ``rank`` here only seeds the shuffle, so two ranks reading different shards
    also order them differently.

    Resuming the stream
    -------------------

    ``start_pool`` is where each worker picks up: the number of *pools* it had
    finished when the checkpoint was written.  One per worker - the trainer
    saves a vector, because workers do not advance in lockstep and a single
    number would either skip a lagging worker's data or re-read a leading
    one's.  An int is accepted and means "all of them", which is what a resume
    with a different ``--workers`` has to fall back to.  A pool, not a batch, and that
    choice is what makes a deep resume affordable.  How many batches a pool
    yields depends on the lengths of the games in it, so it cannot be known
    without decompressing it - whereas how many pools a pass contains is
    arithmetic on the shard count.  Seeking by batch would mean decompressing
    and discarding every shard consumed so far, which at 400,000 steps is hours
    of work to arrive where you already were.  Seeking by pool decompresses
    nothing it does not use.

    What that costs is the tail of one pool per worker per resume - at most a
    few hundred batches out of hundreds of thousands.  What it buys is that the
    stream never restarts: a resume continues into the pass and pool it stopped
    in.

    The two RNGs are deliberate.  The shard *order* comes from one seeded per
    worker and advanced once per pass, including the passes a resume skips, so
    the order a resumed run sees is the order it would have seen.  Each pool's
    *permutation* comes from one seeded per ``(pass, pool)``, so it does not
    depend on how many pools were drawn before it, and a resumed run therefore
    reproduces the stream exactly rather than merely plausibly.
    '''

    def __init__(self, shards, batch_size, history, pool_shards=4, seed=0, passes=None,
                 perspective='white', pad_early=False, rank=0, world_size=1,
                 start_pool=0):
        if history < 1:
            raise ValueError(f'a window is at least one ply, got {history}')

        self.shards = shards
        self.batch_size = batch_size
        self.history = history
        self.pool_shards = pool_shards
        self.seed = seed
        self.passes = passes
        self.perspectives = perspectives_of(perspective)
        self.pad_early = pad_early
        self.rank = rank
        self.world_size = world_size
        self.start_pool = start_pool

    def start_pool_of(self, worker):
        '''Where ``worker`` picks up, from an int or a per-worker sequence.

        Workers do not consume their pools in lockstep - they are handed
        different shards and a pool's batch count depends on the lengths of the
        games in it - so one number for all of them is one number that is wrong
        for most of them.  A sequence restores each worker exactly where it
        was; an int is the fallback for a resume whose ``--workers`` has
        changed, where the mapping no longer means anything.
        '''
        if isinstance(self.start_pool, int):
            return self.start_pool

        return int(self.start_pool[worker % len(self.start_pool)])

    def __iter__(self):
        info = get_worker_info()
        worker, n_workers = (0, 1) if info is None else (info.id, info.num_workers)

        order_rng = np.random.default_rng([self.seed, self.rank, worker])
        order = np.arange(len(self.shards))

        # How many pools a pass holds, without decompressing any of them.
        mine_size = len(order[worker::n_workers])
        per_pass = max(1, -(-mine_size // self.pool_shards))

        start_pool = self.start_pool_of(worker)
        first_pass, first_pool = divmod(start_pool, per_pass)
        ordinal = start_pool
        tag = torch.tensor(worker, dtype=torch.int64)

        pass_number = 0
        while self.passes is None or pass_number < self.passes:
            # Advanced on every pass, including the ones a resume skips, so the
            # shard order is the order an uninterrupted run would have seen.
            order_rng.shuffle(order)

            if pass_number < first_pass:
                pass_number += 1
                continue

            mine = order[worker::n_workers]
            begin = first_pool if pass_number == first_pass else 0

            for index in range(begin, per_pass):
                chunk = mine[index * self.pool_shards:(index + 1) * self.pool_shards]
                if not len(chunk):
                    continue

                pool_rng = np.random.default_rng(
                    [self.seed, self.rank, worker, pass_number, index]
                )
                for batch in self._pool(chunk, pool_rng):
                    batch['pool'] = torch.tensor(ordinal, dtype=torch.int64)
                    batch['epoch'] = torch.tensor(pass_number, dtype=torch.int64)
                    batch['worker'] = tag
                    yield batch

                ordinal += 1

            pass_number += 1

    def _pool(self, shard_ids, rng):
        parts = []
        for i in shard_ids:
            shard = decompress_shard(self.shards.read(i))
            for perspective in self.perspectives:
                parts.append((perspective, flatten_games(shard, perspective)))

        view = np.concatenate([flat[0] for _, flat in parts])
        truth = np.concatenate([flat[1] for _, flat in parts])
        en_passant = np.concatenate([flat[2] for _, flat in parts])
        ply = np.concatenate([flat[4] for _, flat in parts])

        # Each part's start indices are relative to its own shard; concatenating
        # the positions shifts them by everything already in the pool.
        sizes = np.array([len(flat[0]) for _, flat in parts])
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        start = np.concatenate(
            [flat[3] + off for (_, flat), off in zip(parts, offsets)]
        )
        perspective = np.concatenate([
            np.full(len(flat[0]), PERSPECTIVE_CODE[name], dtype=np.int8)
            for name, flat in parts
        ])

        # Which positions may end a window.  Padding the early plies is what
        # makes every position eligible; without it a game's first T-1 plies are
        # trained as earlier slots and never measured.  See the module docstring.
        if self.pad_early:
            eligible = np.arange(len(view))
        else:
            depth = np.arange(len(view)) - start
            eligible = np.flatnonzero(depth >= self.history - 1)

        shuffled = rng.permutation(eligible)

        for at in range(0, len(shuffled) - self.batch_size + 1, self.batch_size):
            take = shuffled[at:at + self.batch_size]
            window_view, window_truth, window_ep, keep = pad_windows(
                take, self.history, start, view, truth, en_passant
            )

            yield {
                'view': torch.from_numpy(window_view),
                'truth': torch.from_numpy(window_truth),
                'en_passant': torch.from_numpy(window_ep),
                'keep': torch.from_numpy(keep),
                'ply': torch.from_numpy(ply[take]),
                'perspective': torch.from_numpy(perspective[take]),
            }


def histories_loader(shards, batch_size, history, workers, pool_shards=4, seed=0,
                     passes=None, prefetch=4, pin_memory=True, perspective='white',
                     pad_early=False, rank=0, world_size=1, start_pool=0):
    '''A DataLoader over :class:`HistoryPositions` with the settings it needs.'''
    dataset = HistoryPositions(
        shards, batch_size, history, pool_shards, seed, passes,
        perspective=perspective, pad_early=pad_early,
        rank=rank, world_size=world_size, start_pool=start_pool,
    )

    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0 and passes is None,
        prefetch_factor=prefetch if workers > 0 else None,
        worker_init_fn=_worker_setup if workers > 0 else None,
    )


def encode_histories(view, truth, en_passant, keep=None):
    '''``(batch, T, ...)`` boards as the tensors the history model eats.

    Every ply in the window is encoded the same way a lone position is - the
    window is folded into the batch axis and handed to the tested
    :func:`~src.preprocess.encode_batch`, so the visibility ray-march here is
    the one ``tests/test_preprocess.py`` checks square for square.

    Everything comes back ``(batch, T, 64)``, ``target`` and ``hidden``
    included: the time axis is causal, so every ply is predicted from its own
    past and every ply is a target.  The model never sees the truth of any ply,
    including the ones it has already been shown - only the view, and the
    visibility mask derived from the truth, which is what the observer knew it
    could see at the time.

    ``keep`` is the ``(batch, T)`` bool :func:`pad_windows` returns.  Where it is
    ``False`` the slot is the starting position standing in for a ply that
    predates the game, and ``hidden`` is cleared there: the loss and every
    hidden-square metric are computed over ``hidden``, so clearing it is what
    keeps a free, instantly-memorised board out of both.

    ``[:, -1]`` is the deployment query, and what ``src/train_hidden.py``
    validates on.
    '''
    batch, plies = view.shape[:2]

    fields = encode_batch(
        view.reshape(batch * plies, 8, 8),
        truth.reshape(batch * plies, 8, 8),
        en_passant.reshape(batch * plies),
    )

    spread = lambda name: fields[name].view(batch, plies, N_SQUARES)

    out = {name: spread(name)
           for name in ('piece', 'side', 'visibility', 'target', 'opponent', 'hidden')}

    if keep is not None:
        out['hidden'] = out['hidden'] & keep[:, :, None]

    return out
