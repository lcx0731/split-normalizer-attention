"""Dense row-by-row reference for small examples; not used by the tiled kernel."""

import numpy as np


def dense(q, k, v, grad_output, *, scale=None, causal=False,
          q_positions=None, k_positions=None, query_valid=None, key_valid=None):
    """Explicit probabilities and explicit per-row softmax Jacobians.

    Intended for already validated small inputs. Allocates the full probability
    matrix and one key-by-key Jacobian per row, making it a correctness reference
    rather than a performance baseline.
    """
    q, k, v, g = [np.asarray(x, dtype=float) for x in (q, k, v, grad_output)]
    nq, nk = len(q), len(k)
    scale = q.shape[1] ** -0.5 if scale is None else scale
    qp = np.arange(nq) if q_positions is None else np.asarray(q_positions)
    kp = np.arange(nk) if k_positions is None else np.asarray(k_positions)
    qv = np.ones(nq, bool) if query_valid is None else np.asarray(query_valid)
    kv = np.ones(nk, bool) if key_valid is None else np.asarray(key_valid)
    p = np.zeros((nq, nk))
    scores = scale * (q @ k.T)
    for i in range(nq):
        allowed = [j for j in range(nk) if qv[i] and kv[j] and (not causal or kp[j] <= qp[i])]
        if allowed:
            row = scores[i, allowed]
            weights = np.exp(row - np.max(row))
            p[i, allowed] = weights / sum(weights)
    output = p @ v
    ds = np.zeros_like(p)
    for i in range(nq):
        jacobian = np.diag(p[i]) - np.outer(p[i], p[i])
        ds[i] = jacobian @ (v @ g[i])
    return output, (scale * (ds @ k), scale * (ds.T @ q), p.T @ g), p
