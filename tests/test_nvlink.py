'''``scripts/check_nvlink.py`` - the one thing the job must not get wrong quietly.

The check itself runs on a GPU node, which a test does not, so what is tested
here is the parse: given the matrix ``nvidia-smi`` prints, does it read the
right cell?  That is where the mistake would be, because a row carries NIC
columns in the same vocabulary as the GPU columns and reading one column too
far reports a healthy link for an unhealthy pair.
'''

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import check_nvlink as nv

# Four H100s on an NVSwitch node, as nvidia-smi prints it: NIC columns after
# the GPU ones, in the same link vocabulary.
SWITCHED = '''\t\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tNIC1\tCPU Affinity\tNUMA Affinity
GPU0\t X \tNV18\tNV18\tNV18\tPXB\tNODE\t0-31,128-159\t0
GPU1\tNV18\t X \tNV18\tNV18\tPXB\tNODE\t0-31,128-159\t0
GPU2\tNV18\tNV18\t X \tNV18\tSYS\tSYS\t32-63,160-191\t1
GPU3\tNV18\tNV18\tNV18\t X \tSYS\tSYS\t32-63,160-191\t1

Legend:

  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
'''

# The failure this exists to catch: a pair split across the root complex.
SPLIT = '''\t\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tCPU Affinity
GPU0\t X \tNV18\tSYS\tSYS\tPXB\t0-31
GPU1\tNV18\t X \tSYS\tSYS\tPXB\t0-31
GPU2\tSYS\tSYS\t X \tNV18\tSYS\t32-63
GPU3\tSYS\tSYS\tNV18\t X \tSYS\t32-63
'''


def test_the_gpu_columns_stop_where_the_nic_columns_start():
    '''Four GPU rows means four GPU columns, whatever follows them.'''
    links = nv.parse_topo(SWITCHED)

    assert sorted(links) == [0, 1, 2, 3]
    assert all(len(row) == 4 for row in links.values())
    assert links[0] == ['X', 'NV18', 'NV18', 'NV18']
    assert links[2][3] == 'NV18'


def test_a_split_pair_is_read_as_split():
    links = nv.parse_topo(SPLIT)

    assert links[0][1] == 'NV18'                 # same switch
    assert links[0][2] == 'SYS'                  # across the root complex
    assert links[1][2] == 'SYS'


def test_a_matrix_with_no_gpus_parses_to_nothing():
    '''A CPU node prints only NIC rows, and that is not a GPU topology.'''
    assert nv.parse_topo('NIC0\t X \tNODE\n\nLegend:\n  X = Self\n') == {}
