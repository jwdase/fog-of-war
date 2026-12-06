'''Early-game windows: are they in the training set, and are they honest?

A ``T``-ply window needs ``T`` plies, so the first ``T - 1`` positions of every
game cannot end one.  ``src/train_regressive.py`` dropped them, which costs
more than it sounds like: those positions are not rare noise, they are *every
game's opening*, and they are the plies where a fog-of-war bot has the least
information and the most to gain from a prior.  Dropping them also means the
model is never measured on them, so nobody notices.

``pad_early`` fills the missing slots with the starting position and marks them
``keep=False``.  Three things then have to be true, and this file checks each:

the fill is in bounds
    the window gather is index arithmetic over a flat array that many games
    share, so a slot reaching back before its own game must clamp to that
    game's first row rather than wrap into the game before it.  A wrapped
    window still has the right shape and still trains.

the fill is free of signal
    a padded slot is the starting position, which the model memorises in a
    handful of steps.  If its squares stayed in ``hidden`` they would enter the
    loss and the denominator of every hidden-square metric, and
    ``hidden_piece_acc`` would drift upward for no reason at all.

the fill is measurable
    ``PLY_EDGES[0]`` is the window length, so the ``ply_lt8`` bucket in
    ``val.csv`` is *exactly* the padded windows.  That is a deliberate
    coincidence and this file pins it down, because a later change to either
    number would silently mix the padded windows into a bucket with real ones.
'''

import numpy as np
import pytest
import torch

from src import hidden as hid
from src import preprocess as pp
from src.history import HistoryPositions, encode_histories, pad_windows

HISTORY = 8
LENGTHS = [40, 3, 97, 8, 1, 55, 12, 7]                   # deliberately ragged
GAME, PLY = (0, 0), (0, 1)                               # where identity is written


# --------------------------------------------------------------------------
# A synthetic pool whose boards say which game and ply they are
# --------------------------------------------------------------------------

def labelled(lengths):
    '''A flat ``(sum(lengths), 8, 8)`` pool, plus the ``start`` and ``ply`` arrays.

    Square a8 holds the game number and b8 the ply, so "same game, consecutive
    plies, newest last" is something a test reads off the tensor rather than
    infers.  Game numbers start at 1 because the padding fill is the starting
    position, whose a8 is a rook - and a rook is not game 4.
    '''
    boards = np.zeros((sum(lengths), 8, 8), dtype=np.int8)
    start = np.zeros(sum(lengths), dtype=np.int64)
    ply = np.zeros(sum(lengths), dtype=np.int16)

    at = 0
    for g, length in enumerate(lengths):
        for p in range(length):
            boards[at, GAME[0], GAME[1]] = g + 1
            boards[at, PLY[0], PLY[1]] = p
            start[at] = at - p
            ply[at] = p + 1                              # plies *played*
            at += 1

    return boards, start, ply


def plausible(lengths, seed=0):
    '''The same flat pool, but with boards :func:`encode_histories` can read.

    The labelled boards carry game and ply numbers in their squares, which are
    outside the ``-6..6`` piece codes, so anything that encodes a board needs
    real codes instead.  Sparse on purpose: a dense board is visible almost
    everywhere and would leave this with no hidden squares to check.
    '''
    generator = np.random.default_rng(seed)
    total = sum(lengths)

    pieces = generator.integers(-6, 7, size=(total, 8, 8), dtype=np.int8)
    occupied = generator.random((total, 8, 8)) < 0.25
    boards = np.where(occupied, pieces, 0).astype(np.int8)

    _, start, ply = labelled(lengths)

    return boards, start, ply


@pytest.fixture(scope='module')
def pool():
    return labelled(LENGTHS)


@pytest.fixture(scope='module')
def codes():
    return plausible(LENGTHS)


# --------------------------------------------------------------------------
# The fill is in bounds
# --------------------------------------------------------------------------

def test_keep_marks_exactly_the_slots_that_predate_the_game():
    '''Two games end to end, and every window's pad count is its shortfall.'''
    boards, start, ply = labelled([3, 5])
    en_passant = np.full(len(boards), -1, dtype=np.int8)
    take = np.array([0, 1, 2, 3, 7])

    _, _, _, keep = pad_windows(take, 4, start, boards, boards, en_passant)

    # A window ending at the k'th ply of its game has k real slots.
    expected = np.array([
        [False, False, False, True],                     # game 0, ply 1
        [False, False, True, True],                      # game 0, ply 2
        [False, True, True, True],                       # game 0, ply 3
        [False, False, False, True],                     # game 1, ply 1 - clamps
        [True, True, True, True],                        # game 1, ply 5
    ])
    assert np.array_equal(keep, expected)
    assert np.array_equal(keep.sum(1), np.minimum(ply[take], 4))


def test_padding_never_reaches_into_the_previous_game(pool):
    '''The clamp, checked on labelled boards rather than argued about.

    ``take = 3`` in the test above is the case: without the clamp its window
    would index rows 0, 1, 2 of the pool, which are the *last three plies of
    the game before it* - a legal-looking window teaching the model that a rook
    can teleport.
    '''
    boards, start, ply = pool
    en_passant = np.full(len(boards), -1, dtype=np.int8)
    take = np.arange(len(boards))

    _, window_truth, _, keep = pad_windows(
        take, HISTORY, start, boards, boards, en_passant
    )

    games = window_truth[:, :, GAME[0], GAME[1]]
    plies = window_truth[:, :, PLY[0], PLY[1]]

    # Every real slot belongs to the same game as the window's target...
    target_game = games[:, -1]
    assert ((games == target_game[:, None]) | ~keep).all()

    # ...and the real slots are consecutive, ending at the target.
    offset = np.arange(HISTORY - 1, -1, -1)
    wanted = plies[:, -1][:, None] - offset[None, :]
    assert ((plies == wanted) | ~keep).all()


def test_padded_slots_hold_the_starting_position(pool):
    '''And the view of it that the observer would actually have had.

    The view is ``START_VIEW``, not ``START_BOARD``: a padded slot has to
    satisfy ``truth * mask == view`` like every other, or
    ``check_consistency`` aborts the run at startup.
    '''
    boards, start, _ = pool
    en_passant = np.full(len(boards), -1, dtype=np.int8)
    take = np.arange(HISTORY)                            # all short of a window

    window_view, window_truth, window_ep, keep = pad_windows(
        take, HISTORY, start, boards, boards, en_passant
    )

    assert not keep.all()
    assert (window_truth[~keep] == pp.START_BOARD).all()
    assert (window_view[~keep] == pp.START_VIEW).all()
    assert (window_ep[~keep] == -1).all()

    mask = pp.visibility_mask(
        torch.from_numpy(window_truth[~keep]), None
    ).numpy()
    assert np.array_equal(np.where(mask, window_truth[~keep], 0), window_view[~keep])


# --------------------------------------------------------------------------
# The fill is free of signal
# --------------------------------------------------------------------------

def test_encode_clears_hidden_on_every_padded_slot(codes):
    '''So a memorised board enters neither the loss nor any denominator.'''
    boards, start, _ = codes
    en_passant = np.full(len(boards), -1, dtype=np.int8)
    take = np.arange(len(boards))

    window_view, window_truth, window_ep, keep = pad_windows(
        take, HISTORY, start, boards, boards, en_passant
    )
    keep = torch.from_numpy(keep)

    fields = encode_histories(
        torch.from_numpy(window_view), torch.from_numpy(window_truth),
        torch.from_numpy(window_ep), keep,
    )

    hidden = fields['hidden']
    assert not hidden[~keep].any(), 'a padded slot still has hidden squares'
    assert hidden[keep].any(), 'the real slots lost their hidden squares too'

    # Without the mask the padded slots would contribute - which is the whole
    # reason `keep` is threaded this far down.
    loose = encode_histories(
        torch.from_numpy(window_view), torch.from_numpy(window_truth),
        torch.from_numpy(window_ep),
    )
    assert loose['hidden'][~keep].any()
    assert loose['hidden'].sum() > hidden.sum()


def test_a_padded_window_still_has_a_real_target(pool):
    '''The newest ply is never padding, so no window is all fill.

    Validation and the loss both read ``[:, -1]``.  A window whose last slot
    were padding would be a free square in both.
    '''
    boards, start, _ = pool
    en_passant = np.full(len(boards), -1, dtype=np.int8)

    _, _, _, keep = pad_windows(
        np.arange(len(boards)), HISTORY, start, boards, boards, en_passant
    )

    assert keep[:, -1].all()
    assert keep.any(1).all()


# --------------------------------------------------------------------------
# The fill is measurable
# --------------------------------------------------------------------------

def test_the_first_ply_bucket_is_exactly_the_padded_windows():
    '''``PLY_EDGES[0] == HISTORY``, so ``ply_lt8`` *is* the padded slice.

    If the two numbers drift apart the bucket quietly becomes a mixture, and
    ``ply_lt8_hidden_piece_acc`` stops answering the question it is there for.
    '''
    assert hid.PLY_EDGES[0] == HISTORY

    ply = torch.tensor([1, 7, 8, 29, 30, 31, 120])
    assert hid.ply_bucket(ply).tolist() == [0, 0, 1, 1, 2, 2, 2]

    boards, start, plies = labelled(LENGTHS)
    en_passant = np.full(len(boards), -1, dtype=np.int8)
    take = np.arange(len(boards))

    _, _, _, keep = pad_windows(take, HISTORY, start, boards, boards, en_passant)
    padded = ~keep.all(1)
    bucket = hid.ply_bucket(torch.from_numpy(plies[take])).numpy()

    assert np.array_equal(padded, bucket == 0)


# --------------------------------------------------------------------------
# And the switch does what it says
# --------------------------------------------------------------------------

@pytest.mark.parametrize('pad_early', (False, True))
def test_pad_early_decides_whether_the_opening_is_trained_at_all(pad_early):
    '''Off: a game's first seven plies are never a target.  On: every one is.

    Counted through :class:`HistoryPositions` rather than asserted about
    ``_pool``, so the eligibility rule and the batching agree.
    '''
    import io
    import lzma

    boards = np.zeros((len(LENGTHS), max(LENGTHS), 8, 8), dtype=np.int8)
    for g, length in enumerate(LENGTHS):
        for p in range(length):
            boards[g, p, GAME[0], GAME[1]] = g + 1
            boards[g, p, PLY[0], PLY[1]] = p

    shard = {
        'white_board': torch.from_numpy(boards),
        'black_board': torch.from_numpy(boards),
        'correct_board': torch.from_numpy(boards),
        'length': torch.tensor(LENGTHS, dtype=torch.int16),
    }
    buffer = io.BytesIO()
    torch.save(shard, buffer)
    blob = lzma.compress(buffer.getvalue())

    class OneShard:
        def __len__(self):
            return 1

        def read(self, i):
            return blob

    dataset = HistoryPositions(
        OneShard(), batch_size=1, history=HISTORY, pool_shards=1, seed=0,
        passes=1, perspective='white', pad_early=pad_early,
    )

    plies = torch.cat([batch['ply'] for batch in dataset]).numpy()

    short = sum(min(length, HISTORY - 1) for length in LENGTHS)
    total = sum(LENGTHS)

    if pad_early:
        assert len(plies) == total
        assert (plies < HISTORY).sum() == short
    else:
        assert len(plies) == total - short
        assert (plies >= HISTORY).all()
