'''Score any checkpoint on the validation shards, in the 7-class format.

The point of this module is one number that is honestly comparable across three
things that are not the same model: fowhist-23105760's 13-way head, a new
opponent-only head, and the int8 ONNX graph the bot actually deploys.  It gets
there by making the *measurement* identical and letting the models differ.

The apples-to-apples slice
--------------------------

fowhist-23105760 was trained on white's perspective only, on windows that had a
real ply in every slot.  The new runs train on both perspectives and on padded
early-game windows, so their overall validation number is taken over strictly
more of the distribution.  Comparing those two overall numbers would charge the
old model for data it never saw.

So every slice is reported, and one of them - ``fair_*`` - is white's
perspective and full windows alone.  That is the slice fowhist's own
``val.csv`` was computed on, and it is the one to quote when asking whether the
new run beat it.  ``logs/fowhist-23105760/val.csv`` at step 429,890 says
``hidden_loss`` 0.2427 and ``hidden_piece_acc`` 0.7745; ``fair_hidden_loss``
here should land near the first of those for the same checkpoint, a little
below it because folding 13 classes to 7 can only help - see
:func:`~src.hidden.fold_to_opponent`.

Folding, not retraining
-----------------------

The 13-way head is scored by selecting its seven reachable logits and
softmaxing over those.  A softmax over a subset of logits *is* the
mask-and-renormalise the spec asks for, so the old model is handed the
knowledge that its own six classes cannot occur on a hidden square.  It is a
generous baseline on purpose: a new run that beats it beats it with no excuse
available.

What int8 costs
---------------

``--int8`` scores the torch model, the fp32 ONNX graph and the dynamically
quantised one on the *same* windows, at batch 1 - the deployed shape, because
dynamic quantisation picks activation scales per call and a wide batch would
pick them over data the bot will never have in hand at once.  The delta it
reports is therefore the delta the bot pays.
'''

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from src import hidden as hid
from src import preprocess as pp
from src.history import (
    PERSPECTIVE_CHOICES,
    PERSPECTIVE_NAMES,
    encode_histories,
    histories_loader,
)
from src.model import N_CLASSES, N_OPPONENT_CLASSES
from src.regressive import DEFAULT_HISTORY, RegressiveConfig, RegressiveFogOfWar, parameter_count
from src.train import Totals

REPO = Path(__file__).resolve().parent.parent

#: The validation loader's seed.  Fixed, and the same value
#: ``src/train_hidden.py`` uses, so every model ever scored here sees the same
#: windows in the same order.
VAL_SEED = 12345

#: The slices reported, in the order a person wants to read them.  ``fair`` is
#: the one that compares with fowhist's ``val.csv``; see the module docstring.
SLICES = ('fair', 'overall', 'white', 'black') + hid.PLY_BUCKET_NAMES + ('full',)

#: Columns of the summary table, and how wide to print them.
HEADLINE = ('hidden_loss', 'hidden_acc', 'hidden_piece_acc', 'baseline', 'hidden_squares')


# --------------------------------------------------------------------------
# The things that can be scored
# --------------------------------------------------------------------------

class Torch:
    '''A ``.pt`` checkpoint, folded to seven classes if it has thirteen.'''

    def __init__(self, path, device='cpu', pad_attention_mask=False, label=None):
        state = torch.load(path, map_location='cpu', weights_only=False)
        config = RegressiveConfig(**state['config'])

        model = RegressiveFogOfWar(config)
        # A train_hidden checkpoint is saved unwrapped, so this is a plain load
        # for both kinds.  Anything with a `module.` prefix is a bug upstream
        # and should fail loudly here rather than be stripped silently.
        model.load_state_dict(state['model'])

        self.path = Path(path)
        self.label = label or self.path.parent.parent.name
        self.config = config
        self.model = model.to(device).eval()
        self.device = device
        self.pad_attention_mask = pad_attention_mask
        self.step = state.get('step')
        self.parameters = parameter_count(model)
        self.folded = config.n_classes == N_CLASSES

        if config.n_classes not in (N_CLASSES, N_OPPONENT_CLASSES):
            raise SystemExit(
                f'{path}: a head with {config.n_classes} classes is neither the '
                f'13-way nor the 7-way one'
            )

    @property
    def history(self):
        return self.config.history

    def describe(self):
        head = '13-way, folded to 7' if self.folded else '7-way'
        step = f', step {self.step:,}' if self.step is not None else ''

        return (f'{self.label}: {self.parameters:,} params, {head}, '
                f'history {self.history}{step}')

    @torch.no_grad()
    def log_probs(self, fields, keep):
        '''``[batch, 64, 7]`` fp32 log-probabilities for the newest ply.'''
        logits = self.model(
            fields['piece'], fields['side'], fields['visibility'],
            keep if self.pad_attention_mask else None,
        )[:, -1].float()

        if self.folded:
            logits = hid.fold_to_opponent(logits)

        return torch.log_softmax(logits, dim=-1)


class Onnx:
    '''An exported graph, scored through ONNX Runtime at a fixed batch.

    The graph already ends in an fp32 ``log_softmax`` over the newest ply - see
    ``src/export_onnx.py`` - so there is nothing to fold or normalise here.
    '''

    def __init__(self, path, history, batch=1, threads=None, label=None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=['CPUExecutionProvider']
        )
        self.path = Path(path)
        self.label = label or self.path.name
        self.history = history
        self.batch = batch
        self.folded = False

    def describe(self):
        return f'{self.label}: onnx, batch {self.batch}, {self.path.stat().st_size / 2**20:.1f} MiB'

    def log_probs(self, fields, keep):
        feed = {
            'piece': fields['piece'].cpu().numpy().astype(np.int64),
            'side': fields['side'].cpu().numpy().astype(np.int64),
            'visibility': fields['visibility'].cpu().numpy().astype(np.int64),
        }
        out = self.session.run(None, feed)[0]

        return torch.from_numpy(out).to(fields['piece'].device)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def slice_masks(ply, side, is_hidden, history):
    '''``{name: bool mask}`` over ``[batch, 64]``, one per entry of :data:`SLICES`.'''
    full = ply >= history
    white = side == PERSPECTIVE_NAMES.index('white')
    bucket = hid.ply_bucket(ply)

    masks = {
        'fair': is_hidden & (full & white)[:, None],
        'overall': is_hidden,
        'full': is_hidden & full[:, None],
    }
    for index, name in enumerate(PERSPECTIVE_NAMES):
        masks[name] = is_hidden & (side == index)[:, None]
    for index, name in enumerate(hid.PLY_BUCKET_NAMES):
        masks[name] = is_hidden & (bucket == index)[:, None]

    return masks


def score(model, loader, batches, device, history, log=print):
    '''Every slice of :data:`SLICES` for one model, over ``batches`` batches.'''
    totals = {name: Totals(device, n=hid.HIDDEN_SUMS) for name in SLICES}
    recall = {name: hid.Recall(device) for name in ('fair', 'overall')}

    windows = 0
    started = time.perf_counter()

    for seen, batch in enumerate(loader):
        if seen >= batches:
            break

        view = batch['view'].to(device)
        truth = batch['truth'].to(device)
        en_passant = batch['en_passant'].to(device)
        keep = batch['keep'].to(device)
        ply = batch['ply'].to(device)
        side = batch['perspective'].to(device)

        fields = encode_histories(view, truth, en_passant, keep)
        log_probs = model.log_probs(fields, keep)

        target = fields['opponent'][:, -1]
        is_hidden = fields['hidden'][:, -1]
        masks = slice_masks(ply, side, is_hidden, history)

        for name, mask in masks.items():
            # log_probs is already normalised, so pass it as the logits: a
            # log_softmax of a log_softmax is the identity up to fp error.
            totals[name].add(hid.step_sums(log_probs, target, mask)[1])

        for name, counter in recall.items():
            counter.add(log_probs, target, masks[name])

        windows += view.shape[0]

    elapsed = time.perf_counter() - started
    report = {'windows': windows, 'seconds': elapsed}

    for name in SLICES:
        summary = hid.summarise(totals[name].sums.tolist())
        prefix = '' if name == 'overall' else f'{name}_'
        for key, value in summary.items():
            report[f'{prefix}{key}'] = value

    for name, counter in recall.items():
        prefix = '' if name == 'overall' else f'{name}_'
        for key, value in counter.report().items():
            report[f'{prefix}{key}'] = value

    log(f'  {windows:,} windows in {elapsed:.1f} s '
        f'({report["fair_hidden_squares"]:,.0f} hidden squares in the fair slice)')

    return report


def val_loader(args, batch_size, workers):
    '''The held-out shards, as the trainer builds them: same split, same seed.'''
    shards = pp.list_shards(args.shards)
    if args.max_shards:
        shards = shards[:args.max_shards]

    _, val_paths = pp.split_shards(shards, args.val_shards, args.split_seed)

    cache = pp.ShardBytes(val_paths, cache=True, threads=args.cache_threads)
    subset = pp.ShardSubset(cache, range(len(val_paths)))

    return histories_loader(
        subset, batch_size, args.history, workers,
        pool_shards=args.pool_shards, seed=VAL_SEED, passes=1,
        pin_memory=False, perspective=args.perspective,
        pad_early=args.pad_early, rank=0, world_size=1,
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def table(reports, log=print):
    '''The fair slice for every model, side by side.'''
    names = list(reports)
    width = max(len(name) for name in names) + 2

    log('')
    log(f'the fair slice - white\'s perspective, full {reports[names[0]].get("history", "")}-ply '
        f'windows - as logs/fowhist-23105760/val.csv computed it')
    header = f'{"model":<{width}}' + ''.join(f'{key:>18}' for key in HEADLINE)
    log(header)
    log('-' * len(header))

    for name in names:
        row = reports[name]
        cells = ''
        for key in HEADLINE:
            value = row.get(f'fair_{key}', float('nan'))
            cells += f'{value:>18,.0f}' if key == 'hidden_squares' else f'{value:>18.4f}'
        log(f'{name:<{width}}{cells}')

    log('')
    pieces = [f'recall_{name}' for name in ('p', 'b', 'n', 'r', 'q', 'k')]
    header = f'{"model":<{width}}' + ''.join(f'{key:>12}' for key in pieces)
    log('per-piece recall, fair slice')
    log(header)
    log('-' * len(header))
    for name in names:
        row = reports[name]
        log(f'{name:<{width}}'
            + ''.join(f'{row.get(f"fair_{key}", float("nan")):>12.4f}' for key in pieces))


def breakdown(name, report, log=print):
    '''Every slice of one model, for the record.'''
    log('')
    log(f'{name}, all slices')
    header = (f'{"slice":<12}{"hidden_loss":>13}{"hidden_acc":>12}'
              f'{"piece_acc":>11}{"baseline":>10}{"squares":>14}')
    log(header)
    log('-' * len(header))

    for key in SLICES:
        prefix = '' if key == 'overall' else f'{key}_'
        log(f'{key:<12}'
            f'{report[prefix + "hidden_loss"]:>13.4f}'
            f'{report[prefix + "hidden_acc"]:>12.4f}'
            f'{report[prefix + "hidden_piece_acc"]:>11.4f}'
            f'{report[prefix + "baseline"]:>10.4f}'
            f'{report[prefix + "hidden_squares"]:>14,.0f}')


def quantisation_cost(args, models, log=print):
    '''What int8 costs in hidden_loss and hidden_piece_acc, on shared windows.

    Scored at batch 1 on a bounded number of windows: the deployed shape, and
    enough squares for four decimal places without spending an hour on it.
    '''
    from src.export_onnx import export, quantize

    out = {}
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    for model in models:
        if not isinstance(model, Torch):
            continue

        log('')
        log(f'int8 cost for {model.label}, batch 1 on '
            f'{args.int8_windows:,} windows')

        if model.folded:
            log('  skipped: a 13-way head is not what the bot deploys, so what '
                'quantising it would cost is not a number anyone needs')
            continue

        stem = scratch / f'{model.label}-eval'
        fp32_path = export(model.model, stem.with_suffix('.onnx'), model.history, batch=1)
        int8_path = quantize(fp32_path, stem.with_suffix('.int8.onnx'))

        scorers = {
            'torch': model,
            'onnx fp32': Onnx(fp32_path, model.history, batch=1, threads=args.threads),
            'onnx int8': Onnx(int8_path, model.history, batch=1, threads=args.threads),
        }

        batches = max(1, args.int8_windows)
        got = {}
        for name, scorer in scorers.items():
            loader = val_loader(args, 1, workers=0)
            got[name] = score(scorer, loader, batches, args.device, model.history, log=log)

        header = f'{"graph":<12}{"hidden_loss":>13}{"piece_acc":>11}{"d loss":>10}{"d piece":>10}'
        log(header)
        log('-' * len(header))
        reference = got['torch']
        for name, report in got.items():
            log(f'{name:<12}{report["hidden_loss"]:>13.4f}'
                f'{report["hidden_piece_acc"]:>11.4f}'
                f'{report["hidden_loss"] - reference["hidden_loss"]:>+10.4f}'
                f'{report["hidden_piece_acc"] - reference["hidden_piece_acc"]:>+10.4f}')

        out[model.label] = got

    return out


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Score checkpoints on the validation shards, 7-class format.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint', action='append', default=[],
                        help='a .pt to score; repeat to compare several')
    parser.add_argument('--label', action='append', default=[],
                        help='name for the matching --checkpoint, in order')

    parser.add_argument('--shards',
                        default=os.environ.get('FOW_PROCESSED', str(pp.PROCESSED_DIR)))
    parser.add_argument('--max-shards', type=int, default=0)
    parser.add_argument('--val-shards', type=int, default=32)
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--pool-shards', type=int, default=4)
    parser.add_argument('--cache-threads', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)

    parser.add_argument('--history', type=int, default=DEFAULT_HISTORY)
    parser.add_argument('--perspective', choices=PERSPECTIVE_CHOICES, default='both')
    parser.add_argument('--pad-early', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--pad-attention-mask', action='store_true')

    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--val-batches', type=int, default=128,
                        help='batches to score; 128 x 512 is ~65k windows')
    parser.add_argument('--device', default='auto')

    parser.add_argument('--int8', action='store_true',
                        help='also measure what dynamic quantisation costs')
    parser.add_argument('--int8-windows', type=int, default=4096)
    parser.add_argument('--threads', type=int, default=0,
                        help='onnxruntime intra-op threads; 0 leaves the default')
    parser.add_argument('--scratch', default=str(REPO / 'logs' / 'onnx'))

    parser.add_argument('--out', help='write every number as JSON here')

    args = parser.parse_args(argv)

    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not args.checkpoint:
        parser.error('at least one --checkpoint')

    if args.label and len(args.label) != len(args.checkpoint):
        parser.error(f'{len(args.label)} --label for {len(args.checkpoint)} --checkpoint')

    return args


def main(argv=None):
    args = parse_args(argv)
    log = print

    torch.manual_seed(0)
    labels = args.label or [None] * len(args.checkpoint)

    models = [
        Torch(path, args.device, args.pad_attention_mask, label)
        for path, label in zip(args.checkpoint, labels)
    ]

    histories = {model.history for model in models}
    if len(histories) != 1:
        raise SystemExit(f'checkpoints disagree on the window length: {sorted(histories)}')

    args.history = histories.pop()

    log(f'device       : {args.device}')
    log(f'val shards   : {args.val_shards} of {args.shards} '
        f'(split seed {args.split_seed})')
    log(f'windows      : {args.val_batches:,} x {args.batch_size:,} = '
        f'{args.val_batches * args.batch_size:,}, perspective {args.perspective}, '
        f'pad_early {args.pad_early}')
    log(f'history      : {args.history} plies')
    log('')
    for model in models:
        log(f'  {model.describe()}')

    reports = {}
    for model in models:
        log('')
        log(f'scoring {model.label}')
        loader = val_loader(args, args.batch_size, args.workers)
        reports[model.label] = score(
            model, loader, args.val_batches, args.device, args.history, log=log
        )
        reports[model.label]['history'] = args.history
        reports[model.label]['parameters'] = model.parameters
        reports[model.label]['folded'] = model.folded
        reports[model.label]['step'] = model.step

    table(reports, log=log)
    for name, report in reports.items():
        breakdown(name, report, log=log)

    quantisation = quantisation_cost(args, models, log=log) if args.int8 else {}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            'args': vars(args),
            'models': reports,
            'quantisation': quantisation,
        }, indent=2, default=str))
        log(f'\nwrote {args.out}')

    return reports


if __name__ == '__main__':
    main()
