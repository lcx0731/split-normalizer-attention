"""Online row normalization with separately retained maxima and exponential sums."""

from dataclasses import dataclass
from math import ceil
from numbers import Real

import numpy as np


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be a Python int in [{low}, {high}]")
    return value


def _readonly(array):
    array.setflags(write=False)
    return array


def _matrix(value, name):
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a two-dimensional real numeric array")
    with np.errstate(over="raise", invalid="raise"):
        result = np.array(raw, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values, including masked entries")
    return _readonly(result)


def _positions(value, length, name):
    raw = np.arange(length, dtype=np.int64) if value is None else np.asarray(value)
    if (raw.shape != (length,) or raw.dtype.kind not in "iu"
            or np.any(raw < -(2**62)) or np.any(raw > 2**62)):
        raise ValueError(f"{name} must contain {length} integer positions in [-2**62, 2**62]")
    return _readonly(np.array(raw, dtype=np.int64, copy=True))


def _valid(value, length, name):
    raw = np.ones(length, dtype=bool) if value is None else np.asarray(value)
    if raw.shape != (length,) or raw.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean vector of length {length}")
    return _readonly(raw.copy())


def _scores(q, k, scale, qpos, kpos, qvalid, kvalid, causal):
    scores = (q @ k.T) * scale
    if not np.isfinite(scores).all():
        raise FloatingPointError("nonfinite dot-product logits")
    allowed = qvalid[:, None] & kvalid[None, :]
    if causal:
        allowed &= kpos[None, :] <= qpos[:, None]
    scores[~allowed] = -np.inf
    return scores


@dataclass(frozen=True)
class Tape:
    """Read-only snapshots for backward; construct via forward, do not mutate.

    row_max=-inf, row_mass=0, output=0 defines a row without allowed keys.
    Arrays are copied from caller inputs, but NumPy write flags are not a security
    boundary. Manually changing the tape or its flags is unsupported.
    """

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    q_positions: np.ndarray
    k_positions: np.ndarray
    query_valid: np.ndarray
    key_valid: np.ndarray
    causal: bool
    scale: float
    tile_q: int
    tile_k: int
    output: np.ndarray
    row_max: np.ndarray
    row_mass: np.ndarray


@dataclass(frozen=True)
class Gradients:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray


def forward(q, k, v, *, q_positions=None, k_positions=None,
            query_valid=None, key_valid=None, causal=False,
            scale=None, tile_q=32, tile_k=64):
    """Compute O=softmax(scale*Q K^T, mask)V using float64 tiles.

    Q: (nq,d), K: (nk,d), V: (nk,dv). No batch or head dimension.
    Causality compares caller-supplied absolute positions, not tile indices.
    Input lengths are 1..4096, feature widths 1..256. Finite input is required;
    arithmetic overflow raises FloatingPointError rather than returning NaNs.
    Underflow of negligible exponential weights to zero is permitted.
    """
    q, k, v = _matrix(q, "Q"), _matrix(k, "K"), _matrix(v, "V")
    nq, d = q.shape
    nk, dk = k.shape
    _integer(nq, 1, 4096, "query count")
    _integer(nk, 1, 4096, "key count")
    _integer(d, 1, 256, "key width")
    _integer(v.shape[1], 1, 256, "value width")
    if d != dk or v.shape[0] != nk:
        raise ValueError("Q/K widths and K/V lengths must match")
    if type(causal) is not bool:
        raise ValueError("causal must be a bool")
    _integer(tile_q, 1, 4096, "tile_q")
    _integer(tile_k, 1, 4096, "tile_k")
    scale = d**-0.5 if scale is None else scale
    if isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a finite positive real number")
    scale = float(scale)
    qp, kp = _positions(q_positions, nq, "q_positions"), _positions(k_positions, nk, "k_positions")
    qv, kv = _valid(query_valid, nq, "query_valid"), _valid(key_valid, nk, "key_valid")
    output = np.zeros((nq, v.shape[1]))
    maxima, masses = np.full(nq, -np.inf), np.zeros(nq)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for start in range(0, nq, tile_q):
            a = slice(start, min(start + tile_q, nq))
            m = np.full(len(q[a]), -np.inf)
            ell = np.zeros(len(q[a]))
            numerator = np.zeros((len(q[a]), v.shape[1]))
            for offset in range(0, nk, tile_k):
                b = slice(offset, min(offset + tile_k, nk))
                scores = _scores(q[a], k[b], scale, qp[a], kp[b], qv[a], kv[b], causal)
                new_max = np.maximum(m, np.max(scores, axis=1))
                safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
                factor = np.zeros_like(m)
                active = np.isfinite(m)
                factor[active] = np.exp(m[active] - safe_max[active])
                weights = np.exp(scores - safe_max[:, None])
                numerator = factor[:, None] * numerator + weights @ v[b]
                ell = factor * ell + weights.sum(axis=1)
                m = new_max
            np.divide(numerator, ell[:, None], out=output[a], where=ell[:, None] > 0)
            maxima[a], masses[a] = m, ell
    if not np.isfinite(output).all() or not np.isfinite(masses).all():
        raise FloatingPointError("nonfinite attention output or normalizer")
    return Tape(q, k, v, qp, kp, qv, kv, causal, scale, tile_q, tile_k,
                _readonly(output), _readonly(maxima), _readonly(masses))


def backward(tape, grad_output):
    """Differentiate sum(grad_output * O) at fixed masks, positions and scale.

    Recompute probabilities as exp(S - row_max) / row_mass. Combining the two
    statistics into row_max + log(row_mass) can lose the small correction when
    row_max is large. All-masked rows contribute zero to every gradient.
    """
    if not isinstance(tape, Tape):
        raise ValueError("tape must be returned by forward")
    g = _matrix(grad_output, "grad_output")
    if g.shape != tape.output.shape:
        raise ValueError("grad_output must match the output shape")
    q, k, v = tape.q, tape.k, tape.v
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        delta = np.sum(g * tape.output, axis=1)
        for start in range(0, len(q), tape.tile_q):
            a = slice(start, min(start + tape.tile_q, len(q)))
            safe_max = np.where(tape.row_mass[a] > 0, tape.row_max[a], 0.0)
            for offset in range(0, len(k), tape.tile_k):
                b = slice(offset, min(offset + tape.tile_k, len(k)))
                scores = _scores(q[a], k[b], tape.scale, tape.q_positions[a], tape.k_positions[b],
                                 tape.query_valid[a], tape.key_valid[b], tape.causal)
                p = np.exp(scores - safe_max[:, None])
                np.divide(p, tape.row_mass[a, None], out=p, where=tape.row_mass[a, None] > 0)
                dp = g[a] @ v[b].T
                ds = p * (dp - delta[a, None])
                dq[a] += (ds @ k[b]) * tape.scale
                dk[b] += (ds.T @ q[a]) * tape.scale
                dv[b] += p.T @ g[a]
    if not all(np.isfinite(x).all() for x in (dq, dk, dv)):
        raise FloatingPointError("nonfinite attention gradients")
    return Gradients(_readonly(dq), _readonly(dk), _readonly(dv))


def storage_accounting(tape):
    """Array payload counts, NOT peak RAM, GPU traffic, or runtime measurements.

    Several tile arrays can coexist; one tile's size is not total workspace.
    Inputs are copied into the tape and their storage is included explicitly.
    Caller originals, gradient arrays, transient arrays, BLAS buffers and Python
    overhead are excluded from retained_array_bytes.
    """
    nq, nk = len(tape.q), len(tape.k)
    inputs = sum(x.nbytes for x in (tape.q, tape.k, tape.v))
    stats = tape.row_max.nbytes + tape.row_mass.nbytes
    masks = sum(x.nbytes for x in (tape.q_positions, tape.k_positions, tape.query_valid, tape.key_valid))
    return {
        "input_snapshot_bytes": inputs,
        "output_bytes": tape.output.nbytes,
        "row_statistics_bytes": stats,
        "position_and_validity_bytes": masks,
        "retained_array_bytes": inputs + tape.output.nbytes + stats + masks,
        "one_dense_pair_array_bytes": nq * nk * 8,
        "one_largest_pair_tile_bytes": min(nq, tape.tile_q) * min(nk, tape.tile_k) * 8,
        "tiles_per_pass": ceil(nq / tape.tile_q) * ceil(nk / tape.tile_k),
    }
