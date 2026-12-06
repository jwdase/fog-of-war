'''Does the bot see the same game from both sides of the board?

``src/preprocess.py`` only ever rebuilt white's mask, because the single-position
model only ever trained on white.  A bot has to play both colours, so
``src/history.py`` canonicalises black's samples - rank-flip and colour-negate,
:func:`~src.preprocess.canonicalise` - until the observing player is "us" and
every tensor downstream can stay exactly as it was.

That transform is the kind of thing that is either exactly right or quietly
half-right, and a half-right one is expensive: the model would train happily on
a mask belonging to the other player and the only symptom would be a black-side
accuracy a few points low, which looks like the rating asymmetry the dataset
genuinely has.  So black's mask is checked against the oracle the same way
white's is in ``tests/test_preprocess.py`` - square for square, against
``ChessState.visible_mask(game.BLACK)``, on real replayed games.

Note what the cheap invariant cannot do.  ``truth * mask == view`` is blind to
the en passant square: that square is empty in both the view and the truth, so
getting it wrong changes neither side of the equation.  ``check_consistency``,
which the trainer re-runs at startup, is that cheap invariant - which is why
the strict test here is the one that matters.
'''

import numpy as np
import pandas as pd
import pytest
import torch

from src import data, game, preprocess as pp
from src.history import (
    PERSPECTIVE_CODE,
    VIEW_FIELD,
    encode_histories,
    flatten_games,
    perspectives_of,
)
from main import DATA_DIR

PARQUET = sorted(DATA_DIR.glob('*.parquet'))
needs_games = pytest.mark.skipif(not PARQUET, reason=f'no parquet corpus under {DATA_DIR}')

GAMES = 25


def flip(mask):
    '''A mask in black's canonical frame: ranks reversed, values untouched.

    Not :func:`~src.preprocess.canonicalise` - that negates, which is right for
    a signed board and meaningless for a 0/1 mask.
    '''
    return mask[..., ::-1, :].copy()


@pytest.fixture(scope='module')
def movetext():
    return list(pd.read_parquet(PARQUET[0], columns=['moves'])['moves'].head(GAMES))


@pytest.fixture(scope='module')
def replayed(movetext):
    '''``(truth, white view, black view, white mask, black mask)`` per game.

    Straight from ``ChessState``, which is the authority on all five: the shards
    on disk hold the first three and have thrown the masks away.
    '''
    out = []

    for text in movetext:
        state = data.ChessState()
        truth, white_view, black_view, white_mask, black_mask = [], [], [], [], []

        for san in data.san_moves(text):
            state.play(san)
            seen_white, seen_black, board = state.gen_state()
            truth.append(board)
            white_view.append(seen_white)
            black_view.append(seen_black)
            white_mask.append(state.visible_mask(game.WHITE).astype(bool))
            black_mask.append(state.visible_mask(game.BLACK).astype(bool))

        out.append(tuple(np.stack(part) for part in
                         (truth, white_view, black_view, white_mask, black_mask)))

    return out


def as_shard(replayed):
    '''The replayed games padded into the ragged tensors a shard holds.'''
    lengths = [len(part[0]) for part in replayed]
    longest = max(lengths)

    def pad(index):
        out = np.zeros((len(replayed), longest, 8, 8), dtype=np.int8)
        for row, parts in enumerate(replayed):
            out[row, :len(parts[index])] = parts[index]
        return torch.from_numpy(out)

    return {
        'correct_board': pad(0),
        'white_board': pad(1),
        'black_board': pad(2),
        'length': torch.tensor(lengths, dtype=torch.int16),
    }


# --------------------------------------------------------------------------
# The transform itself
# --------------------------------------------------------------------------

def test_canonicalise_is_an_involution():
    '''Applying it twice is the identity, so "us" and "them" cannot drift.'''
    generator = np.random.default_rng(0)
    boards = generator.integers(-6, 7, size=(32, 8, 8), dtype=np.int8)

    assert np.array_equal(pp.canonicalise(pp.canonicalise(boards)), boards)


def test_the_starting_position_is_a_fixed_point():
    '''Which is why padding an early window needs no per-colour case.

    ``pad_windows`` writes one ``START_BOARD`` into the slots that predate the
    game, in whatever frame the sample is already in.  That is only sound
    because the starting position canonicalises to itself - chess is symmetric
    at ply zero - and if a future change mirrored files as well as ranks it
    would stop being true.
    '''
    assert np.array_equal(pp.canonicalise(pp.START_BOARD), pp.START_BOARD)


def test_files_are_not_mirrored():
    '''Queenside stays queenside: the rank flip alone puts "us" at the bottom.

    Mirroring files too would also produce a legal-looking board, with the king
    on d1 and the queen on e1, and would make every castling-side and
    minority-attack pattern in the corpus into two patterns.
    '''
    white_queen = tuple(np.argwhere(pp.START_BOARD == game.QUEEN)[0])
    canonical = pp.canonicalise(pp.START_BOARD)

    assert white_queen == (0, 3)
    assert canonical[0, 3] == game.QUEEN
    assert canonical[0, 4] == game.KING


# --------------------------------------------------------------------------
# The mask, against the oracle
# --------------------------------------------------------------------------

@needs_games
@pytest.mark.parametrize('perspective', ('white', 'black'))
def test_mask_matches_the_oracle(replayed, perspective):
    '''``visibility_mask`` rebuilds the right player's fog, square for square.

    The strict check: an empty square the observer *can* see reads ``0`` in the
    view exactly as a hidden one does, so only a comparison against the mask
    ``ChessState`` actually used catches a mask that is wrong about an empty
    square - and roughly half the board is empty.
    '''
    shard = as_shard(replayed)
    view, truth, en_passant, _, _ = flatten_games(shard, perspective)

    reference = np.concatenate([
        flip(parts[4]) if perspective == 'black' else parts[3]
        for parts in replayed
    ])

    rebuilt = pp.visibility_mask(
        torch.from_numpy(truth), torch.from_numpy(en_passant)
    ).numpy()

    assert rebuilt.shape == reference.shape
    wrong = np.argwhere(rebuilt != reference)
    assert len(wrong) == 0, (
        f'{len(wrong)} squares disagree, first at ply {wrong[0][0]} '
        f'square {tuple(wrong[0][1:])}'
    )

    # And the cheap invariant, which is what the trainer re-checks: the rebuilt
    # mask has to be the one that produced the view recorded on disk.
    assert np.array_equal(np.where(rebuilt, truth, 0), view)


@needs_games
def test_the_en_passant_square_is_where_the_two_checks_differ(replayed):
    '''The strict check has to be strictly stronger, or it is not worth running.

    If every square the oracle test catches were also caught by
    ``truth * mask == view``, the oracle replay would be dead weight.  It is
    not: dropping the en passant column moves real squares, and moves them only
    in the mask, which is exactly the blind spot ``check_consistency`` has.
    '''
    shard = as_shard(replayed)
    view, truth, en_passant, _, _ = flatten_games(shard, 'black')
    boards = torch.from_numpy(truth)

    with_ep = pp.visibility_mask(boards, torch.from_numpy(en_passant)).numpy()
    without = pp.visibility_mask(boards, None).numpy()

    moved = with_ep != without
    assert moved.any(), 'no en passant in the corpus - pick more games'

    # Every square that moved was empty, which is why the view cannot see it.
    assert (truth[moved] == game.EMPTY_SQUARE).all()
    assert np.array_equal(np.where(without, truth, 0), view)


# --------------------------------------------------------------------------
# The labels
# --------------------------------------------------------------------------

@needs_games
def test_the_two_perspectives_share_one_truth(replayed):
    '''Black's canonical truth is white's truth canonicalised - and the views differ.

    Both halves matter.  The first says the perspective plumbing transforms the
    board rather than selecting a different one; the second says it selected a
    different *view*, so a test that passed by handing back white's sample
    twice would fail here.
    '''
    shard = as_shard(replayed)
    white_view, white_truth, _, _, _ = flatten_games(shard, 'white')
    black_view, black_truth, _, _, _ = flatten_games(shard, 'black')

    assert np.array_equal(black_truth, pp.canonicalise(white_truth))
    assert not np.array_equal(black_view, pp.canonicalise(white_view))

    # Each player sees its own pieces, all of them, and nothing of the other's
    # that is hidden.  In canonical coordinates "mine" is negative either way.
    for name, seen, board in (('white', white_view, white_truth),
                              ('black', black_view, black_truth)):
        mine = board < 0
        assert np.array_equal(seen[mine], board[mine]), f'{name} lost sight of its own'


@needs_games
@pytest.mark.parametrize('perspective', ('white', 'black'))
def test_no_hidden_square_ever_holds_one_of_our_own_pieces(replayed, perspective):
    '''The claim the 7-class head rests on, checked for both colours.

    A player computing its own legal moves can see everything it owns, so the
    six own-piece classes of the 13-way head were unreachable.  If black's mask
    were built from white's pieces this count would be in the thousands
    immediately, which makes it a sharp test of the canonicalisation and not
    merely a note about the label space.
    '''
    shard = as_shard(replayed)
    view, truth, en_passant, _, _ = flatten_games(shard, perspective)

    plies = len(truth)
    fields = encode_histories(
        torch.from_numpy(view).reshape(plies, 1, 8, 8),
        torch.from_numpy(truth).reshape(plies, 1, 8, 8),
        torch.from_numpy(en_passant).reshape(plies, 1),
    )

    hidden = fields['hidden'][:, 0]
    opponent = fields['opponent'][:, 0]
    signed = torch.from_numpy(truth.reshape(plies, 64)).long()

    assert (signed[hidden] >= 0).all(), 'a hidden square held one of our own pieces'
    assert torch.equal(opponent[hidden], signed[hidden])
    assert hidden.any() and not hidden.all()


@needs_games
def test_both_colours_see_about_as_much_of_the_board(replayed):
    '''A sanity bound, not a tight one: the fog is symmetric, the players are not.

    White moves first and in this corpus black is the higher-rated side, so the
    two hidden fractions are not equal and should not be asserted equal.  They
    should be *close*, and a canonicalisation that was flipping ranks without
    negating colours - or vice versa - would not be.
    '''
    shard = as_shard(replayed)
    fractions = {}

    for perspective in perspectives_of('both'):
        view, truth, en_passant, _, _ = flatten_games(shard, perspective)
        mask = pp.visibility_mask(
            torch.from_numpy(truth), torch.from_numpy(en_passant)
        ).numpy()
        fractions[perspective] = 1.0 - mask.mean()

    gap = abs(fractions['white'] - fractions['black'])
    assert gap < 0.05, f'hidden fractions {fractions} are {gap:.3f} apart'
    assert all(0.3 < value < 0.7 for value in fractions.values()), fractions


def test_the_perspective_vocabulary_lines_up():
    '''``PERSPECTIVE_CODE`` is written into every batch and read back in val.'''
    assert VIEW_FIELD.keys() == PERSPECTIVE_CODE.keys()
    assert list(perspectives_of('both')) == ['white', 'black']
    assert list(perspectives_of('black')) == ['black']
    assert [PERSPECTIVE_CODE[name] for name in ('white', 'black')] == [0, 1]
