'''Loss and metrics for the opponent-only head, on hidden squares alone.

``src/train.py`` computes its loss over all 64 squares and argues for it: the
visible ones are free, but they are what anchors ``e_piece`` and ``e_side`` on a
meaning, and leaving them out would make the model's answer about a square it
can see untrained.

The opponent-only head takes that choice away.  Its seven classes are ``empty``
and the opponent's six, so a *visible* square holding one of the observer's own
pieces has no class to be labelled with - the target does not exist.  The loss
is therefore over hidden squares and nothing else, which is also the only place
the bot ever asks a question.

Two things make that safe rather than a regression:

The anchor survives.  ``e_piece`` and ``e_side`` are *inputs*; they still take
gradient on every step, through the attention that carries a visible square's
content to the hidden squares that depend on it.  What is lost is the model's
ability to answer about a visible square, and that answer was never worth
anything - the observer can see it.

Nothing is thrown away.  Measured on fowhist-23105760's validation set, of the
566,868 hidden squares holding a piece, exactly zero held one of the observer's
own: ``hidden_P`` through ``hidden_K`` in ``logs/fowhist-23105760/final.json``
are all 0.  A player computing its own legal moves can see everything it owns,
so the six own-piece classes of the 13-way head were dead weight the whole time.

Why the softmax stays dense
---------------------------

Roughly half of each board is hidden, so taking the ``log_softmax`` over only
the hidden squares would halve this function's arithmetic.  It is still done
densely and masked afterwards, because ``logits[hidden]`` has a shape that
depends on the data: under ``torch.compile`` that is a new shape most steps and
a recompilation with it.  A dense softmax over 64 squares is cheap; a guard
failure every step is not.

Column names
------------

``hidden_loss``, ``hidden_acc``, ``hidden_piece_acc``, ``hidden_p_true``,
``baseline`` and ``recall_{p,b,n,r,q,k}`` mean exactly what the same names mean
in ``logs/fowhist-*/val.csv``, so the two are directly comparable - which is the
point of ``src/eval_hidden.py``.  ``loss`` and ``acc``, which were over all 64
squares, are *not* written: under a hidden-only loss there is no such number,
and emitting one that silently equalled ``hidden_loss`` would be worse than
leaving the column out.
'''

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.model import (
    N_CLASSES,
    N_OPPONENT_CLASSES,
    OPPONENT_CLASS_EMPTY,
    OPPONENT_CLASS_NAMES,
)

#: Slots in the running-sum vector :class:`~src.train.Totals` accumulates.
HIDDEN_SUMS = 10

#: The 13-way classes an opponent-only head keeps: empty, then the opponent's
#: six.  Selecting these logits and softmaxing over them *is* "mask to the
#: opponent classes plus empty, then renormalise" - a softmax over a subset is
#: the renormalised conditional, so no separate division is needed.
KEPT_FROM_13 = (0, 7, 8, 9, 10, 11, 12)

#: Ply buckets ``val.csv`` splits on.  The first boundary is the window length,
#: so bucket 0 is exactly the windows that needed padding - see
#: ``src/history.py``.  ``ply`` counts plies played, so a full window is
#: ``ply >= T``.
PLY_EDGES = (8, 30)
PLY_BUCKET_NAMES = ('ply_lt8', 'ply_8_30', 'ply_30plus')


def ply_bucket(ply):
    '''``(batch,)`` plies played -> bucket index, as a tensor.'''
    return torch.bucketize(
        ply.to(torch.int64),
        torch.tensor(PLY_EDGES, device=ply.device, dtype=torch.int64),
        right=True,
    )


def fold_to_opponent(logits13):
    '''A 13-way head's logits as 7-way ones over ``empty`` + the opponent's six.

    Used only by ``src/eval_hidden.py``, to score fowhist-23105760 in the format
    the new runs report.  Note this can only *help* the old model: it deletes
    the probability mass it had put on classes that cannot occur on a hidden
    square, so the baseline it produces is a generous one.
    '''
    if logits13.shape[-1] != N_CLASSES:
        raise ValueError(f'expected {N_CLASSES} classes, got {logits13.shape[-1]}')

    index = torch.tensor(KEPT_FROM_13, device=logits13.device)

    return logits13.index_select(-1, index)


def step_sums(logits, target, hidden, n_classes=N_OPPONENT_CLASSES):
    '''``(loss, sums)`` - the scalar to backpropagate and the sums to accumulate.

    ``loss`` is the mean cross entropy over hidden squares, computed from an
    fp32 ``log_softmax`` whatever autocast context this is called in: the
    sampler consumes the log-probabilities directly, so the quantity being
    trained and the quantity being deployed are the same one, in the same
    precision.

    ``sums`` is read and never backpropagated, and is built under ``no_grad``
    for the reason ``src.train.step_metrics`` records: a sum that is off the
    path ``loss.backward()`` walks keeps the activations it saved alive, and
    :class:`~src.train.Totals` holding one per step runs an 80 GB card out of
    memory in a few thousand steps.
    '''
    flat_logits = logits.reshape(-1, n_classes).float()
    flat_target = target.reshape(-1)
    flat_hidden = hidden.reshape(-1)

    log_probs = F.log_softmax(flat_logits, dim=-1)
    losses = F.nll_loss(log_probs, flat_target, reduction='none')

    weight = flat_hidden.to(losses.dtype)
    n_hidden = weight.sum()

    # clamp so that a batch with no hidden square at all - impossible on real
    # data, reachable in a unit test - is a zero gradient rather than a NaN one.
    loss = (losses * weight).sum() / n_hidden.clamp(min=1.0)

    with torch.no_grad():
        predicted = log_probs.argmax(-1)
        right = predicted == flat_target
        occupied = flat_target != OPPONENT_CLASS_EMPTY
        probability = torch.exp(-losses)

        sums = [
            (losses * weight).sum(),
            n_hidden,
            (right & flat_hidden).sum().to(losses.dtype),
            (right & flat_hidden & occupied).sum().to(losses.dtype),
            (flat_hidden & occupied).sum().to(losses.dtype),
            (probability * weight).sum(),
            (flat_hidden & ~occupied).sum().to(losses.dtype),
            torch.tensor(float(flat_target.numel()), device=losses.device),
            torch.zeros((), device=losses.device),
            torch.zeros((), device=losses.device),
        ]

    return loss, sums


def summarise(sums):
    '''The running sums as the numbers a person reads.'''
    (hidden_loss, hidden, hidden_right, hidden_piece_right, hidden_piece,
     probability, hidden_empty, squares, _, _) = sums

    safe = lambda a, b: a / b if b else float('nan')

    return {
        'hidden_loss': safe(hidden_loss, hidden),
        'hidden_acc': safe(hidden_right, hidden),
        'hidden_piece_acc': safe(hidden_piece_right, hidden_piece),
        'hidden_p_true': safe(probability, hidden),
        'hidden_frac': safe(hidden, squares),
        'baseline': safe(hidden_empty, hidden),
        'hidden_squares': hidden,
    }


class Recall:
    '''Per-class recall on hidden squares, accumulated on the device.

    "Of the opponent's hidden queens, how many did the model put on the right
    square" - which is the breakdown that showed the single-position model's
    rooks at 0.32 against the king's 0.63, and so the reason the history model
    exists at all.
    '''

    def __init__(self, device, n_classes=N_OPPONENT_CLASSES):
        self.n_classes = n_classes
        self.found = torch.zeros(n_classes, dtype=torch.float64, device=device)
        self.present = torch.zeros(n_classes, dtype=torch.float64, device=device)

    def add(self, log_probs, target, hidden):
        flat_target = target.reshape(-1)
        flat_hidden = hidden.reshape(-1)
        right = log_probs.reshape(-1, self.n_classes).argmax(-1) == flat_target

        self.present.scatter_add_(0, flat_target, flat_hidden.to(self.present.dtype))
        self.found.scatter_add_(
            0, flat_target, (flat_hidden & right).to(self.found.dtype)
        )

    def all_reduce(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.found)
            torch.distributed.all_reduce(self.present)

    def report(self):
        recall = (self.found / self.present.clamp(min=1)).tolist()
        counts = self.present.tolist()

        out = {}
        for index, name in enumerate(OPPONENT_CLASS_NAMES):
            if index == OPPONENT_CLASS_EMPTY:
                continue
            out[f'recall_{name}'] = recall[index]
            out[f'hidden_{name}'] = int(counts[index])

        return out
