'''Warmup-stable-decay, and why the run is no longer bounded by a wall clock.

``src/train.py``'s schedule anneals a cosine against *elapsed time*, which was
the honest thing for a job whose stop condition was a 24-hour allocation.  It
also means the answer depends on how long the queue gave you, and it has a
worse property: fowhist-23105760 spent its whole budget and annealed all the way
to ``min_lr_frac`` - ``logs/fowhist-23105760/metrics.csv`` ends at 3.5e-5 from a
peak of 7e-4 - so that checkpoint is a *finished* cosine.  There is no sound way
to train it further.  Raising the budget and resuming would restart the decay
from a model that has already been annealed, which is not the same run and not a
clean experiment either.

Warmup-stable-decay fixes the thing that made it unextendable:

    warmup      0 .. warmup_steps          linear 0 -> lr
    stable      .. (1 - decay) * total     constant lr
    decay       the final `decay` of total  lr -> lr * min_lr_frac

Every checkpoint taken in the stable phase is a legitimate starting point for
more training at the *same* learning rate, so a run can be extended by raising
``--max-steps`` and resuming, as many times as the queue allows.  And a short
decay branched off a stable checkpoint - ``--max-steps <here + N>
--decay-steps N`` - produces a properly annealed model to evaluate without
ending the main run.  That is the whole reason to prefer it here: one run has to
survive many 24-hour allocations, and nobody knows at the start how many it will
get.

Steps, or samples
-----------------

The schedule is quoted in optimiser steps, because that is what a person types.
It is *evaluated* on samples consumed divided by the global batch the run was
planned with, which is the same number whenever the world size is unchanged and
the right number when it is not: a checkpoint written on 2 GPUs and resumed on 1
lands on the same point of the curve rather than stretching it by a factor of
two.  :func:`schedule_position` is that conversion and the only place it
happens.
'''

from __future__ import annotations

import math

#: What ``--schedule`` may be.  ``time`` is ``src/train.py``'s cosine against the
#: clock, kept so a run can still be compared with the fow* runs that used it.
SCHEDULE_CHOICES = ('wsd', 'cosine', 'time')


def schedule_position(samples, planned_global_batch):
    '''Samples consumed as the step number the schedule should be read at.'''
    if planned_global_batch <= 0:
        raise ValueError(f'global batch has to be positive, got {planned_global_batch}')

    return samples / planned_global_batch


def decay_start(max_steps, decay_frac, decay_steps):
    '''The step the decay phase begins at.

    ``--decay-steps`` is absolute and wins when given, because that is what
    branching a short anneal off a stable checkpoint needs: the length of the
    decay is the thing you are choosing, and expressing it as a fraction of a
    total you are simultaneously changing is a way to get it wrong.
    '''
    length = decay_steps if decay_steps else int(round(decay_frac * max_steps))
    length = max(0, min(length, max_steps))

    return max_steps - length, length


def learning_rate(args, step, position=None, progress=None):
    '''The learning rate for this step, under whichever schedule is configured.

    ``position`` is :func:`schedule_position` - a step number in planned-batch
    units - and is what ``wsd`` and ``cosine`` are evaluated on.  ``progress`` is
    elapsed-over-budget and is what ``time`` uses, so the old behaviour is
    reachable unchanged.
    '''
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps

    floor = args.lr * args.min_lr_frac

    if args.schedule == 'time':
        done = min(max(progress or 0.0, 0.0), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * done))
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * cosine)

    if not args.max_steps:
        raise ValueError(f'--schedule {args.schedule} needs --max-steps or --epochs')

    position = args.warmup_steps if position is None else position

    if args.schedule == 'cosine':
        done = min(max(position / args.max_steps, 0.0), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * done))
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * cosine)

    # ---- wsd ----------------------------------------------------------
    begin, length = decay_start(args.max_steps, args.decay_frac, args.decay_steps)

    if position <= begin or length == 0:
        return args.lr

    done = min((position - begin) / length, 1.0)

    if args.decay_shape == 'cosine':
        return floor + (args.lr - floor) * 0.5 * (1 + math.cos(math.pi * done))
    if args.decay_shape == 'sqrt':
        # 1 - sqrt(t): spends longer near the peak than linear does, which is
        # what the WSD papers report as the better anneal.
        return floor + (args.lr - floor) * (1 - math.sqrt(done))

    return floor + (args.lr - floor) * (1 - done)


def describe(args):
    '''One line saying what the schedule will do, for the log.'''
    if args.schedule == 'time':
        return (f'cosine against the clock over {args.hours:.2f} h, '
                f'{args.warmup_steps:,} warmup steps, floor {args.min_lr_frac:g} x lr')

    if args.schedule == 'cosine':
        return (f'cosine over {args.max_steps:,} steps, '
                f'{args.warmup_steps:,} warmup, floor {args.min_lr_frac:g} x lr')

    begin, length = decay_start(args.max_steps, args.decay_frac, args.decay_steps)

    return (f'wsd over {args.max_steps:,} steps: {args.warmup_steps:,} warmup, '
            f'stable to step {begin:,}, {args.decay_shape} decay over the last '
            f'{length:,} to {args.min_lr_frac:g} x lr')


def add_arguments(group):
    '''The schedule flags, so the trainer and the eval script agree on them.'''
    group.add_argument('--schedule', choices=SCHEDULE_CHOICES, default='wsd')
    group.add_argument('--max-steps', type=int, default=0)
    group.add_argument('--epochs', type=float, default=0.0,
                       help='converted to --max-steps from a measured estimate')
    group.add_argument('--hours', type=float, default=0.0,
                       help='only with --schedule time; 0 means no clock bound')
    group.add_argument('--decay-frac', type=float, default=0.2,
                       help='wsd: share of --max-steps spent decaying')
    group.add_argument('--decay-steps', type=int, default=0,
                       help='wsd: absolute decay length, overrides --decay-frac')
    group.add_argument('--decay-shape', choices=('linear', 'cosine', 'sqrt'),
                       default='linear')


#: Fields a resume may change.  Everything in ``RegressiveConfig`` may not - see
#: ``src.train_hidden.check_resumable``.
SCHEDULE_FIELDS = (
    'schedule', 'max_steps', 'epochs', 'hours', 'decay_frac', 'decay_steps',
    'decay_shape', 'lr', 'min_lr_frac', 'warmup_steps',
)
