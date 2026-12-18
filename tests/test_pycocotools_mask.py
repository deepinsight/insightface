"""Regression tests for decoding untrusted RLE counts (issue #2889).

The Cython extension must be built in place before running:

    cd detection/retinaface/rcnn/pycocotools
    python setup.py build_ext --inplace
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'detection', 'retinaface', 'rcnn', 'pycocotools'))

_mask = pytest.importorskip('_mask')


def _counts_for(size, fill_rows):
    """Compressed counts string of a mask whose top fill_rows rows are set."""
    h, w = size
    mask = np.zeros((h, w, 1), order='F', dtype=np.uint8)
    mask[:fill_rows, :, 0] = 1
    return _mask.encode(mask)[0]['counts']


@pytest.mark.parametrize('counts', ('1111', '1', ''))
def test_decode_rejects_counts_not_matching_size(counts):
    """Run lengths not summing to h*w must raise, not decode out of bounds."""
    with pytest.raises(ValueError):
        _mask.decode([{'size': [4, 4], 'counts': counts}])


def test_decode_rejects_mixed_sizes():
    """rleDecode writes into one shared buffer, so all RLEs must match sizes."""
    counts44 = _counts_for((4, 4), 2)
    counts22 = _counts_for((2, 2), 1)
    with pytest.raises(ValueError):
        _mask.decode([
            {'size': [4, 4], 'counts': counts44},
            {'size': [2, 2], 'counts': counts22},
        ])


def test_decode_valid_single_mask():
    """A valid counts string still decodes to the mask it encodes."""
    if int(np.__version__.split('.')[0]) >= 2:
        pytest.skip('Masks.__array__ uses PyArray_ENABLEFLAGS, removed in numpy 2')
    counts = _counts_for((4, 4), 2)
    out = _mask.decode([{'size': [4, 4], 'counts': counts}])
    assert out.shape == (4, 4, 1)
    assert out.sum() == 8
