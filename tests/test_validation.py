import numpy as np
import pytest

from split_attention import backward, forward


@pytest.mark.parametrize("kwargs", [
    {"tile_q": 0}, {"tile_k": 4097}, {"tile_q": True}, {"tile_k": 2.5},
    {"scale": 0}, {"scale": -1}, {"scale": float("inf")}, {"scale": True},
    {"causal": 1}, {"q_positions": [0.0, 1.0]}, {"q_positions": [0]},
    {"k_positions": [0, 2**63]}, {"key_valid": [1, 0]}, {"query_valid": [True]},
])
def test_bad_options_rejected(kwargs):
    with pytest.raises(ValueError):
        forward(np.ones((2, 1)), np.ones((2, 1)), np.ones((2, 1)), **kwargs)


@pytest.mark.parametrize("q,k,v", [
    ([1, 2], [[1]], [[1]]), ([[True]], [[1]], [[1]]),
    ([[1+1j]], [[1]], [[1]]), ([["1"]], [[1]], [[1]]),
    ([[1, 2]], [[1]], [[1]]), ([[1]], [[1], [2]], [[1]]),
    (np.empty((0, 1)), [[1]], [[1]]), (np.empty((1, 0)), np.empty((1, 0)), [[1]]),
    ([[1]], [[float("nan")]], [[1]]), ([[1]], [[1]], [[float("inf")]]),
])
def test_bad_inputs_rejected(q, k, v):
    with pytest.raises(ValueError):
        forward(q, k, v)


def test_bad_upstream_gradient_and_nonfinite_padding_rejected():
    tape = forward([[1]], [[1]], [[1]])
    for grad in ([[1, 2]], [[float("nan")]], [[True]]):
        with pytest.raises(ValueError):
            backward(tape, grad)
    with pytest.raises(ValueError):
        backward(None, [[1]])
    with pytest.raises(ValueError):
        forward([[1]], [[1]], [[float("nan")]], key_valid=[False])
