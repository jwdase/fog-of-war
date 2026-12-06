'''ONNX export and the CPU latency budget that decides how big the model may be.

The bot gets **2 cores, 4 GiB and about 2 s a move**, and it spends that budget
on two things: one forward pass of this network, and a constrained sampler
(Hungarian assignment over the per-square log-probabilities, with Gumbel noise)
that turns 64 marginals into whole candidate boards.  The sampler is the part
that wants the time - a board is sampled many times per move - so the network
gets ~300 ms of it.

That makes latency an *architecture* constraint rather than something measured
afterwards, and it is measurable before a single gradient step: the shape of the
graph decides the time, not the values in it.  :func:`sweep` therefore benchmarks
*untrained* models across a ladder of configs, so the run that costs N
allocations trains the config that actually fits.

The number that matters is the **int8** one.  Dynamic quantisation is what the
bot deploys - it is a pure win on a CPU with no fp32 vector units to spare - so
``--budget`` is checked against int8 and fp32 is reported alongside only to show
what the quantisation bought.

Being honest about the measurement
----------------------------------

``--threads 2`` sets ONNX Runtime's intra-op pool to 2 and its inter-op pool to
1, and the process is expected to be pinned to 2 cores (``taskset -c 0,1``).
Both halves are needed: threads without pinning measures 2 threads migrating
across a 448-core node, and pinning without threads measures one core.
:func:`affinity` reports what the process actually got, and ``--require-pinned``
makes a mismatch an error rather than a footnote under a number.
'''

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from src.model import N_OPPONENT_CLASSES, N_SQUARES
from src.regressive import DEFAULT_HISTORY, RegressiveConfig, RegressiveFogOfWar, parameter_count

REPO = Path(__file__).resolve().parent.parent

#: Milliseconds of the move budget the network may spend.  The rest goes to the
#: sampler; see the module docstring.
DEFAULT_BUDGET_MS = 300.0

#: The ladder :func:`sweep` walks, widest first.  ``d_ff`` is 4x ``d_model``
#: throughout, as in fowhist-23105760, so the ladder varies capacity without
#: also varying the shape of a block.
#:
#: It reaches far above fowhist because it had to: fowhist's own config measures
#: ~31 ms at int8 on two pinned Zen 4 cores, a tenth of the budget, so the
#: interesting rungs are all *above* it.  A block is ~16 d_model^2 parameters
#: and the linears outweigh both attention axes about 40:1 at these widths, so
#: latency tracks the parameter count almost linearly - which is what makes a
#: ladder the right instrument rather than a formula.
#: ``(d_model, n_layers, d_ff, n_heads)``.  A head is 64 channels except on
#: fowhist's own rung, which keeps its 80 so that rung is literally fowhist.
LADDER = (
    (1024, 10, 4096, 16),
    (1024, 8, 4096, 16),
    (896, 8, 3584, 14),
    (768, 10, 3072, 12),
    (768, 8, 3072, 12),
    (768, 6, 3072, 12),
    (640, 8, 2560, 10),
    (640, 6, 2560, 10),
    (512, 8, 2048, 8),
    (512, 6, 2048, 8),
    (448, 6, 1792, 7),
    (384, 6, 1536, 6),
    (320, 6, 1280, 4),      # fowhist-23105760
    (256, 6, 1024, 4),
    (192, 6, 768, 3),
)


def cpu_model():
    """The CPU's marketing name, or ``platform.processor()`` if it has none.

    ``platform.processor()`` returns ``x86_64`` on Linux, which is the one piece
    of information this file cannot afford to be vague about: the ladder it
    writes is 4-5x slower on an EPYC 7713 than on a Xeon 8462Y+ at the wide
    rungs, so a table that does not say which chip it came from is not a
    measurement of anything.
    """
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:                                        # pragma: no cover
        pass

    return platform.processor() or 'unknown'


def affinity():
    '''``(cores, intra_op_threads_that_make_sense)`` for this process.'''
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:                                 # pragma: no cover
        cores = list(range(os.cpu_count() or 1))

    return cores


def ladder_config(d_model, n_layers, d_ff, n_heads, history=DEFAULT_HISTORY):
    '''One rung as a :class:`~src.regressive.RegressiveConfig`, opponent head.'''
    return RegressiveConfig(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=0.0,
        history=history,
        n_classes=N_OPPONENT_CLASSES,
    )


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def example_inputs(history, batch=1):
    '''The three integer tensors the graph takes, as the exporter wants them.

    Values are in range rather than zeros: an embedding lookup is the same cost
    whatever the index, but a constant-folding exporter that sees an all-zero
    input is entitled to fold things a real input would not.
    '''
    generator = torch.Generator().manual_seed(0)
    shape = (batch, history, N_SQUARES)

    return (
        torch.randint(0, 7, shape, generator=generator),
        torch.randint(0, 3, shape, generator=generator),
        torch.randint(0, 2, shape, generator=generator),
    )


def export(model, path, history, batch=1):
    '''``model`` as ONNX at ``path``, fixed shapes, newest-ply output only.

    The graph ends at ``[batch, 64, n_classes]`` log-probabilities rather than
    the ``[batch, T, 64, n_classes]`` the training forward returns.  Two
    reasons: the older plies are a training signal nobody queries at
    deployment, and log-probabilities are what the sampler consumes, so doing
    the ``log_softmax`` inside the graph keeps it in fp32 - and out of the
    quantiser's reach - without the bot having to remember to.
    '''
    class Deployed(torch.nn.Module):
        '''Newest ply, log-probabilities, fp32.'''

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, piece, side, visibility):
            logits = self.inner(piece, side, visibility)[:, -1]
            return torch.log_softmax(logits.float(), dim=-1)

    wrapped = Deployed(model).eval()
    args = example_inputs(history, batch)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            args,
            str(path),
            input_names=['piece', 'side', 'visibility'],
            output_names=['log_probs'],
            opset_version=17,
            dynamo=False,
        )

    return path


def quantize(fp32_path, int8_path):
    '''``quantize_dynamic`` at int8 weights - what the bot actually runs.'''
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = Path(int8_path)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    return int8_path


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------

def benchmark(path, history, batch=1, threads=2, warmup=20, iters=200):
    '''Per-call latency of ``path``, in milliseconds.

    Reports the median and the 95th percentile.  The median is what a move
    costs; the p95 is what decides whether the bot ever blows its clock, and on
    a shared node it is the number that moves when something else lands on the
    cores.
    '''
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(path), sess_options=options, providers=['CPUExecutionProvider']
    )

    piece, side, visibility = (t.numpy() for t in example_inputs(history, batch))
    feed = {'piece': piece, 'side': side, 'visibility': visibility}

    for _ in range(warmup):
        session.run(None, feed)

    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        session.run(None, feed)
        samples.append((time.perf_counter() - started) * 1e3)

    samples.sort()

    return {
        'median_ms': statistics.median(samples),
        'p95_ms': samples[int(0.95 * (len(samples) - 1))],
        'min_ms': samples[0],
        'iters': iters,
    }


def accuracy_delta(fp32_path, int8_path, history, batch=1, draws=8):
    '''How far int8's log-probabilities drift from fp32's, on random inputs.

    A cheap sanity check that the quantised graph is still computing the same
    function - the real measurement is ``src/eval_hidden.py``, which scores both
    on held-out games.  Returns the max and mean absolute difference in
    log-probability and the share of squares whose argmax moved.
    '''
    import onnxruntime as ort

    sessions = [
        ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        for path in (fp32_path, int8_path)
    ]

    # The graph is exported at a fixed batch, so the draws are separate calls
    # rather than one wide one.
    generator = torch.Generator().manual_seed(1)
    shape = (batch, history, N_SQUARES)
    collected = [[], []]

    for _ in range(draws):
        feed = {
            'piece': torch.randint(0, 7, shape, generator=generator).numpy(),
            'side': torch.randint(0, 3, shape, generator=generator).numpy(),
            'visibility': torch.randint(0, 2, shape, generator=generator).numpy(),
        }
        for i, session in enumerate(sessions):
            collected[i].append(session.run(None, feed)[0])

    fp32 = np.concatenate(collected[0])
    int8 = np.concatenate(collected[1])
    gap = np.abs(fp32 - int8)

    return {
        'max_abs_logp': float(gap.max()),
        'mean_abs_logp': float(gap.mean()),
        'argmax_moved': float((fp32.argmax(-1) != int8.argmax(-1)).mean()),
    }


# --------------------------------------------------------------------------
# The sweep
# --------------------------------------------------------------------------

def chosen_rungs(rungs):
    '''``--rungs`` as a subset of :data:`LADDER`, widest-first order kept.'''
    if not rungs:
        return LADDER

    tag = lambda rung: f'{rung[0]}x{rung[1]}'
    wanted = {part.strip() for part in rungs.split(',') if part.strip()}
    missing = wanted - {tag(rung) for rung in LADDER}

    if missing:
        raise SystemExit(
            f'--rungs: no such rung(s) {sorted(missing)}; the ladder is '
            + ', '.join(tag(rung) for rung in LADDER)
        )

    return tuple(rung for rung in LADDER if tag(rung) in wanted)


def emit(*parts):
    '''``print`` that flushes.

    A sweep's rows are the whole result and the wide rungs take minutes each, so
    a block-buffered stdout - which is what a redirect to a file gives - means a
    job killed by its wall clock leaves an empty log and nothing to show for the
    allocation.  Flushing per row costs nothing against a 500 ms benchmark.
    '''
    print(*parts, flush=True)


def sweep(args, log=emit):
    '''Every rung of :data:`LADDER`, and the widest one that fits the budget.'''
    ladder = chosen_rungs(args.rungs)
    cores = affinity()

    log(f'cpu          : {cpu_model()}')
    log(f'host         : {platform.node()}')
    log(f'cores        : {len(cores)} visible {cores if len(cores) <= 8 else "..."}')
    log(f'threads      : {args.threads} intra-op, 1 inter-op')
    log(f'budget       : {args.budget:.0f} ms, judged on int8 (what the bot runs)')
    log(f'history      : {args.history} plies, batch {args.batch}')
    if ladder != LADDER:
        log(f'rungs        : ' + ', '.join(f'{d}x{l}' for d, l, _, _ in ladder))
    log('')

    if args.require_pinned and len(cores) != args.threads:
        raise SystemExit(
            f'--require-pinned: {len(cores)} cores visible but {args.threads} '
            f'threads asked for - run under `taskset -c 0,1`'
        )

    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    header = (f'{"d_model":>7} {"layers":>6} {"d_ff":>6} {"params":>10} '
              f'{"fp32 ms":>9} {"int8 ms":>9} {"int8 p95":>9} {"speedup":>8} {"fits":>5}')
    log(header)
    log('-' * len(header))

    rows = []
    for d_model, n_layers, d_ff, n_heads in ladder:
        config = ladder_config(d_model, n_layers, d_ff, n_heads, args.history)
        model = RegressiveFogOfWar(config).eval()
        params = parameter_count(model)

        stem = f'{d_model}x{n_layers}'
        fp32_path = export(model, scratch / f'{stem}.onnx', args.history, args.batch)
        int8_path = quantize(fp32_path, scratch / f'{stem}.int8.onnx')

        fp32 = benchmark(fp32_path, args.history, args.batch, args.threads,
                         args.warmup, args.iters)
        int8 = benchmark(int8_path, args.history, args.batch, args.threads,
                         args.warmup, args.iters)

        fits = int8['median_ms'] <= args.budget
        rows.append({
            'd_model': d_model, 'n_layers': n_layers, 'd_ff': d_ff,
            'n_heads': config.n_heads, 'params': params,
            'fp32_median_ms': fp32['median_ms'], 'int8_median_ms': int8['median_ms'],
            'int8_p95_ms': int8['p95_ms'], 'fits': fits,
        })

        log(f'{d_model:>7} {n_layers:>6} {d_ff:>6} {params:>10,} '
            f'{fp32["median_ms"]:>9.1f} {int8["median_ms"]:>9.1f} '
            f'{int8["p95_ms"]:>9.1f} {fp32["median_ms"] / int8["median_ms"]:>7.2f}x '
            f'{"yes" if fits else "no":>5}')

        for path in (fp32_path, int8_path):
            path.unlink(missing_ok=True)
            Path(str(path) + '.data').unlink(missing_ok=True)

    log('')
    winner = next((row for row in rows if row['fits']), None)

    if winner is None:
        log(f'nothing on the ladder fits {args.budget:.0f} ms at int8 - '
            f'the narrowest rung is {rows[-1]["int8_median_ms"]:.0f} ms')
    else:
        log(f'widest that fits: d_model={winner["d_model"]} '
            f'n_layers={winner["n_layers"]} d_ff={winner["d_ff"]} '
            f'n_heads={winner["n_heads"]} ({winner["params"]:,} params, '
            f'{winner["int8_median_ms"]:.0f} ms int8, '
            f'p95 {winner["int8_p95_ms"]:.0f} ms)')
        log('')
        log('  --d-model %d --n-layers %d --d-ff %d --n-heads %d' % (
            winner['d_model'], winner['n_layers'], winner['d_ff'], winner['n_heads']))

    if args.out:
        Path(args.out).write_text(json.dumps({
            'cpu': cpu_model(),
            'host': platform.node(),
            'cores_visible': len(cores),
            'threads': args.threads,
            'budget_ms': args.budget,
            'history': args.history,
            'batch': args.batch,
            'rows': rows,
            'chosen': winner,
        }, indent=2))
        log(f'\nwrote {args.out}')

    return rows, winner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Export the history model to ONNX and measure CPU latency.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--sweep', action='store_true',
                        help='walk the config ladder instead of exporting one model')
    parser.add_argument('--checkpoint', help='a .pt to export rather than a fresh model')
    parser.add_argument('--onnx', help='where to write the fp32 graph')
    parser.add_argument('--int8', help='where to write the quantised graph')

    parser.add_argument('--history', type=int, default=DEFAULT_HISTORY)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--budget', type=float, default=DEFAULT_BUDGET_MS)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iters', type=int, default=200)
    parser.add_argument('--require-pinned', action='store_true')
    parser.add_argument('--scratch', default=str(REPO / 'logs' / 'onnx'))
    parser.add_argument('--rungs',
                        help='comma-separated <d_model>x<n_layers> tags to '
                             'measure instead of the whole ladder, e.g. '
                             '"1024x10,768x8". Widest-first order is kept.')
    parser.add_argument('--out', help='write the table as JSON here')

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)

    if args.sweep:
        sweep(args)
        return

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        config = RegressiveConfig(**state['config'])
        model = RegressiveFogOfWar(config)
        model.load_state_dict(state['model'])
        print(f'loaded {args.checkpoint}: {config}')

        if config.n_classes != N_OPPONENT_CLASSES:
            raise SystemExit(
                f'{args.checkpoint} has a {config.n_classes}-way head. The bot '
                f'consumes the {N_OPPONENT_CLASSES} opponent classes, and '
                f'folding a 13-way head is a thing src/eval_hidden.py does to '
                f'score the old run, not a thing to deploy. Export a run '
                f'trained by src/train_hidden.py.'
            )

        # The exported graph calls the model without `keep`, so a run that
        # trained with the padded plies hidden from the time axis would be
        # deployed as a different function than it was trained as.
        if (state.get('args') or {}).get('pad_attention_mask'):
            raise SystemExit(
                'this run trained with --pad-attention-mask, which the exported '
                'graph has no input for: the bot would be running a different '
                'function than was trained. Add a `keep` input to export() '
                'before exporting this checkpoint.'
            )
    else:
        config = ladder_config(320, 6, 1280, 4, args.history)
        model = RegressiveFogOfWar(config)
        print(f'fresh model: {config}')

    model.eval()
    fp32 = export(model, args.onnx or (Path(args.scratch) / 'model.onnx'),
                  config.history, args.batch)
    print(f'fp32 graph : {fp32} ({fp32.stat().st_size / 2**20:.1f} MiB)')

    int8 = quantize(fp32, args.int8 or Path(str(fp32).replace('.onnx', '.int8.onnx')))
    print(f'int8 graph : {int8} ({int8.stat().st_size / 2**20:.1f} MiB)')

    cores = affinity()
    print(f'cores      : {len(cores)} visible, {args.threads} threads')

    for name, path in (('fp32', fp32), ('int8', int8)):
        got = benchmark(path, config.history, args.batch, args.threads,
                        args.warmup, args.iters)
        print(f'{name} latency: {got["median_ms"]:.1f} ms median, '
              f'{got["p95_ms"]:.1f} ms p95')

    print(f'int8 drift : {json.dumps(accuracy_delta(fp32, int8, config.history))}')


if __name__ == '__main__':
    main()
