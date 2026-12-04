from dataclasses import fields
from decimal import Decimal, localcontext

import numpy as np
import pytest

from split_attention import backward, forward, storage_accounting
from split_attention.reference import dense


@pytest.mark.parametrize("tile_q,tile_k", [(1, 1), (3, 4), (5, 7), (32, 64)])
@pytest.mark.parametrize("causal", [False, True])
def test_dense_jacobian_reference_and_tile_invariance(tile_q, tile_k, causal):
    rng = np.random.default_rng(109)
    q, k, v, g = [rng.normal(size=s) for s in ((9, 3), (11, 3), (11, 4), (9, 4))]
    kwargs = {"causal": causal, "q_positions": np.arange(9) - 3, "k_positions": np.arange(11) + 1,
              "query_valid": np.array([True] * 8 + [False]),
              "key_valid": np.array([False, False] + [True] * 8 + [False])}
    tape = forward(q, k, v, tile_q=tile_q, tile_k=tile_k, **kwargs)
    grad = backward(tape, g)
    out, derivatives, _ = dense(q, k, v, g, **kwargs)
    np.testing.assert_allclose(tape.output, out, rtol=1e-12, atol=1e-13)
    for actual, expected in zip((grad.q, grad.k, grad.v), derivatives):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def decimal_reference(q, k, v):
    """Scalar Decimal arithmetic, no NumPy matmul or shared softmax helpers."""
    with localcontext() as ctx:
        ctx.prec = 90
        qd, kd, vd = [[[Decimal.from_float(float(x)) for x in row] for row in a] for a in (q, k, v)]
        outputs = []
        for qi in qd:
            scores = [sum((a*b for a, b in zip(qi, kj)), Decimal(0)) for kj in kd]
            largest = max(scores)
            e = [(s-largest).exp() for s in scores]
            total = sum(e)
            outputs.append([float(sum((weight*row[c] for weight, row in zip(e, vd)), Decimal(0))/total) for c in range(len(vd[0]))])
        return np.array(outputs)


@pytest.mark.parametrize("base", [0.0, 1000.0, float(2**55)])
def test_scalar_high_precision_reference_large_representable_offsets(base):
    q = np.array([[1.0]])
    k = np.array([[base], [base + 8], [base + 16], [base + 24]])
    v = np.array([[0.25, -2.0], [1.0, 1.0], [-0.5, 0.0], [3.0, -1.0]])
    tape = forward(q, k, v, scale=1.0, tile_k=1)
    np.testing.assert_allclose(tape.output, decimal_reference(q, k, v), rtol=2e-15, atol=2e-15)


def test_split_statistics_preserve_uniform_backward_at_huge_offset():
    tape = forward([[1.0]], np.full((4, 1), float(2**55)), np.arange(4)[:, None], scale=1.0, tile_k=2)
    grad = backward(tape, [[1.0]])
    np.testing.assert_array_equal(tape.output, [[1.5]])
    np.testing.assert_array_equal(grad.v, np.full((4, 1), 0.25))
    np.testing.assert_array_equal(grad.k[:, 0], [-0.375, -0.125, 0.125, 0.375])
    collapsed = tape.row_max[0] + np.log(tape.row_mass[0])
    assert np.exp(tape.k[:, 0] - collapsed).sum() == 4.0  # Incorrect probability mass.


def test_all_masked_is_zero_not_nan_and_masked_inputs_have_zero_gradients():
    q, k, v = np.ones((4, 2)), np.ones((5, 2)), np.arange(15).reshape(5, 3)
    tape = forward(q, k, v, key_valid=np.zeros(5, bool), tile_k=2)
    grad = backward(tape, np.ones((4, 3)))
    for array in (tape.output, tape.row_mass, grad.q, grad.k, grad.v):
        np.testing.assert_array_equal(array, np.zeros_like(array))
    assert np.isneginf(tape.row_max).all()
    tape = forward(q, k, v, query_valid=[False, True, True, False], key_valid=[False, True, False, True, False])
    grad = backward(tape, np.ones((4, 3)))
    np.testing.assert_array_equal(grad.q[[0, 3]], 0)
    np.testing.assert_array_equal(grad.k[[0, 2, 4]], 0)
    np.testing.assert_array_equal(grad.v[[0, 2, 4]], 0)


def test_absolute_causal_positions_and_equality_boundary():
    q, k = np.ones((3, 1)), np.ones((4, 1))
    v = np.arange(4)[:, None]
    tape = forward(q, k, v, causal=True, q_positions=[9, 10, 12], k_positions=[10, 11, 12, 13], tile_q=2, tile_k=2)
    np.testing.assert_array_equal(tape.output[:, 0], [0, 0, 1])
    np.testing.assert_array_equal(tape.row_mass, [0, 1, 3])


def test_permuting_keys_with_positions_and_masks_preserves_computation():
    rng = np.random.default_rng(87)
    q, k, v, g = [rng.normal(size=s) for s in ((5, 3), (7, 3), (7, 2), (5, 2))]
    qp, kp = np.array([1, 4, 2, 6, 0]), np.arange(7)
    valid = np.array([True, False, True, True, False, True, True])
    perm = np.array([4, 0, 6, 2, 5, 1, 3])
    left = forward(q, k, v, causal=True, q_positions=qp, k_positions=kp, key_valid=valid, tile_k=2)
    right = forward(q, k[perm], v[perm], causal=True, q_positions=qp, k_positions=kp[perm], key_valid=valid[perm], tile_k=3)
    gl, gr = backward(left, g), backward(right, g)
    np.testing.assert_allclose(left.output, right.output, atol=1e-14)
    np.testing.assert_allclose(gl.q, gr.q, atol=1e-14)
    np.testing.assert_allclose(gl.k[perm], gr.k, atol=1e-14)
    np.testing.assert_allclose(gl.v[perm], gr.v, atol=1e-14)


def test_common_key_translation_and_value_gradient_conservation():
    rng = np.random.default_rng(555)
    q, k, v, g = [rng.normal(size=s) for s in ((6, 3), (8, 3), (8, 4), (6, 4))]
    left = forward(q, k, v, tile_q=2, tile_k=3)
    right = forward(q, k + np.array([7.0, -2.0, 5.0]), v, tile_q=4, tile_k=5)
    np.testing.assert_allclose(left.output, right.output, atol=1e-14)
    grad = backward(left, g)
    np.testing.assert_allclose(grad.v.sum(axis=0), g.sum(axis=0), atol=1e-14)
    np.testing.assert_allclose(grad.k.sum(axis=0), np.zeros(3), atol=1e-14)


def test_caller_mutation_does_not_change_tape_or_backward():
    q, k, v = np.arange(6.0).reshape(3, 2), np.arange(8.0).reshape(4, 2), np.arange(4.0)[:, None]
    qp, kv = np.arange(3), np.ones(4, bool)
    tape = forward(q, k, v, q_positions=qp, key_valid=kv)
    expected = backward(tape, np.ones((3, 1)))
    q[:], k[:], v[:], qp[:], kv[:] = 0, 0, 0, 99, False
    again = backward(tape, np.ones((3, 1)))
    for a, b in zip((expected.q, expected.k, expected.v), (again.q, again.k, again.v)):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        tape.output[0, 0] = 1


def test_storage_counts_match_all_retained_ndarrays_and_no_pair_matrix():
    tape = forward(np.ones((13, 3)), np.ones((17, 3)), np.ones((17, 5)), tile_q=4, tile_k=6)
    arrays = [getattr(tape, f.name) for f in fields(tape) if isinstance(getattr(tape, f.name), np.ndarray)]
    report = storage_accounting(tape)
    assert report["retained_array_bytes"] == sum(a.nbytes for a in arrays)
    assert report["one_largest_pair_tile_bytes"] == 4 * 6 * 8
    assert report["one_dense_pair_array_bytes"] == 13 * 17 * 8
    assert report["tiles_per_pass"] == 4 * 3
    assert report["row_statistics_bytes"] == 13 * 2 * 8
    assert all(a.shape != (13, 17) for a in arrays)


def test_overflow_is_reported_and_underflow_is_allowed():
    with pytest.raises(FloatingPointError):
        forward([[1e200]], [[1e200]], [[1.0]])
    tape = forward([[1.0]], [[-1000.0], [1000.0]], [[-1.0], [2.0]], tile_k=1)
    np.testing.assert_array_equal(tape.output, [[2.0]])
    with pytest.raises(FloatingPointError):
        backward(forward([[1.0]], [[1.0]], [[1e200]]), [[1e200]])
