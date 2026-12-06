'''Are the two GPUs this job was given actually connected by NVLink?

Two H100s in one node is not the same thing as two H100s *next to each other*.
SLURM's ``--gres=gpu:h100:2`` promises two devices, not a link between them, and
on a four-GPU node the pair it hands out can sit across the PCIe root complex
instead of on the NVSwitch fabric.  Data-parallel training all-reduces every
gradient every step - roughly ``2 x parameters`` bytes per step, per rank - so
the difference is not a detail: NVLink moves it at hundreds of GB/s and PCIe at
a few tens, and a 100M-parameter model on PCIe spends more of the step talking
than computing.

The failure is also invisible from inside the run.  It trains, it converges, it
just does so at a fraction of the throughput - and on a 24-hour clock that
difference is the whole difference, because the run is limited by how much data
it gets through rather than by how many steps it takes.  So this is checked up
front and loudly, before an allocation is spent on it.

``nvidia-smi topo -m`` is the authority, and the one subtlety is which rows of
it are ours: inside the job it may list every device on the node while CUDA
shows only the two we were allocated.  Device UUIDs are what tie the two views
together, so that is what this resolves by, falling back to the index order
only when the UUIDs cannot be read.
'''

from __future__ import annotations

import argparse
import re
import subprocess
import sys

ROW = re.compile(r'^(GPU\d+)\s+(.*)$')
LINK = re.compile(r'^(X|NV\d+|SYS|NODE|PHB|PXB|PIX)$')


def parse_topo(text):
    '''``nvidia-smi topo -m`` output as ``{index: [link to GPU0, GPU1, ...]}``.

    A row carries more than the GPU columns - NIC columns, CPU and NUMA
    affinity - and the NIC columns use the same link vocabulary, so they cannot
    be told apart by their contents.  They can be told apart by position: the
    GPU columns come first and there are as many of them as there are GPU rows.
    '''
    rows = {}
    for line in text.splitlines():
        found = ROW.match(line.strip())
        if not found:
            continue

        rows[int(found.group(1)[3:])] = [
            cell for cell in found.group(2).split() if LINK.match(cell)
        ]

    return {index: cells[:len(rows)] for index, cells in rows.items()}


def topo():
    '''``nvidia-smi topo -m`` as ``(text, links)``.'''
    text = subprocess.run(
        ['nvidia-smi', 'topo', '-m'],
        capture_output=True, text=True, check=True,
    ).stdout

    return text, parse_topo(text)


def uuids():
    '''``{index: uuid}`` as nvidia-smi numbers the devices, lowercase, no prefix.'''
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
            capture_output=True, text=True, check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}

    found = {}
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) == 2:
            found[int(parts[0])] = parts[1].removeprefix('GPU-').lower()

    return found


def visible():
    '''The ``nvidia-smi`` indices of the devices CUDA has given this process.

    Resolved by UUID, because ``nvidia-smi`` and CUDA do not have to agree on
    ordering or on how many devices exist.  Returns ``None`` when the UUIDs are
    not available, which means "assume the indices line up".
    '''
    import torch

    if not torch.cuda.is_available():
        raise SystemExit('check_nvlink: CUDA is not available')

    count = torch.cuda.device_count()
    smi = uuids()

    mine = []
    for device in range(count):
        raw = getattr(torch.cuda.get_device_properties(device), 'uuid', None)
        if raw is None:
            return count, None
        mine.append(str(raw).replace('-', '').lower())

    index_of = {value.replace('-', ''): key for key, value in smi.items()}
    resolved = [index_of.get(value) for value in mine]

    if any(value is None for value in resolved):
        return count, None

    return count, resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--expect', type=int, default=2,
                        help='how many GPUs this job asked for')
    parser.add_argument('--warn-only', action='store_true',
                        help='report a bad topology instead of failing the job')
    args = parser.parse_args(argv)

    text, links = topo()
    print(text)

    count, resolved = visible()
    print(f'cuda sees {count} device(s)')

    if count != args.expect:
        complain(f'asked for {args.expect} GPU(s) and CUDA sees {count}',
                 args.warn_only)
        return 0 if args.warn_only else 1

    if count < 2:
        print('one GPU: nothing to link, nothing to check')
        return 0

    if resolved is None:
        resolved = list(range(count))
        print('could not resolve device UUIDs; assuming nvidia-smi indices '
              f'{resolved} are ours')
    else:
        print(f'cuda devices are nvidia-smi GPUs {resolved}')

    bad = []
    for left in range(count):
        for right in range(left + 1, count):
            a, b = resolved[left], resolved[right]
            try:
                link = links[a][b]
            except (KeyError, IndexError):
                complain(f'no topology entry for GPU{a} <-> GPU{b}', args.warn_only)
                return 0 if args.warn_only else 1

            print(f'cuda:{left} <-> cuda:{right}  (GPU{a} <-> GPU{b})  {link}')
            if not link.startswith('NV'):
                bad.append((left, right, link))

    if not bad:
        print(f'NVLink confirmed across all {count} device(s)')
        return 0

    detail = ', '.join(f'cuda:{a}-cuda:{b} is {link}' for a, b, link in bad)
    complain(f'these GPUs are not NVLink-connected: {detail}', args.warn_only)

    return 0 if args.warn_only else 1


def complain(message, warn_only):
    stream = sys.stdout if warn_only else sys.stderr
    label = 'WARNING' if warn_only else 'FATAL'

    print(f'\n{label}: {message}', file=stream)
    print(
        'Every gradient crosses this link every step. On PCIe the all-reduce '
        'costs more than the step does, and a 24-hour allocation buys a '
        'fraction of the data it should.\n'
        'Resubmit and ask SLURM for a pair on one switch, or pass --warn-only '
        'to spend the allocation anyway.',
        file=stream,
    )


if __name__ == '__main__':
    raise SystemExit(main())
