# Split-normalizer attention

A small, runnable study of **tiled softmax attention, manual backward gradients,
and floating-point failure modes**. The forward pass merges key blocks with
online normalization; backward recomputes probability tiles from separately
saved row maxima and exponential sums. No full query-by-key matrix is retained.

The central counterexample is deliberately extreme and easy to inspect. Four
equal float64 logits of `2**55` should give probabilities `[1/4,1/4,1/4,1/4]`.
But storing only `logsumexp = 2**55 + log(4)` rounds away the correction. Rebuilding
probabilities as `exp(logit-logsumexp)` then gives `[1,1,1,1]`. Keeping the maximum
and sum separate preserves normalization in this case. This is a limitation of
that deliberately lossy calculation, **not a claim that a particular framework
or every attention implementation has this behavior**.

![Synthetic numerical and storage audit](results/attention_audit.png)

## Scope

- Single-head, unbatched scaled dot-product attention in NumPy float64.
- Independent query/key tile sizes, rectangular sequence lengths, causal masks
  based on absolute positions, and query/key padding masks.
- A defined zero-output/zero-gradient convention for rows with no allowed keys.
- Manual gradients with respect to `Q`, `K`, and `V`, with masks, positions, and
  scale held fixed.
- Dense softmax-Jacobian, scalar 90-digit Decimal, finite-difference, and
  metamorphic checks.
- Reproducible synthetic examples and explicit array storage accounting.

This is an educational CPU implementation written for this repository. It is
not a CUDA kernel, a replacement for FlashAttention, a trained model, or a speed
benchmark. Tiling and recomputation follow established methods; no algorithmic
novelty or real-world model accuracy is claimed.

## Reproduce

Use Python 3.11 or later; CI runs Python 3.11 and 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
attention-audit --output results
```

The command writes `results/metrics.json` and `results/attention_audit.png` only
after the built-in numerical checks pass. Inputs are explicitly synthetic NumPy
arrays generated with seed `1729`; the finite-difference case uses seed `2718`.
No external dataset, downloaded model, personal information, or unpublished
research is used. The core dependency is NumPy; Matplotlib and pytest are the
example and test dependencies. Direct dependencies are pinned in
`requirements.txt`; transitive dependencies are not fully locked.

To generate a separate copy without overwriting the committed artifacts:

```bash
attention-audit --output /tmp/attention-audit
```

Floating-point reductions may differ slightly across BLAS libraries and
platforms. Exact byte equality of JSON or PNG files is not promised. The demo
checks dense-reference errors below `1e-10` and finite-difference errors below
`2e-8`; the test suite also contains tighter small-case checks and exact
identities where appropriate.

## Operation and mask semantics

For `Q` of shape `(nq,d)`, `K` of shape `(nk,d)`, and `V` of shape `(nk,dv)`,

```text
S_ij = scale * dot(Q_i, K_j)
P_ij = exp(S_ij) / sum_{h allowed for i} exp(S_ih), if (i,j) is allowed
O_i  = sum_j P_ij V_j.
```

The default scale is `1/sqrt(d)`. A pair is allowed when both validity masks are
true and, if causal mode is enabled, `k_positions[j] <= q_positions[i]`.
Equality is allowed. Positions default independently to `arange(nq)` and
`arange(nk)`: **provide the actual positions for an offset query segment**.
The code does not infer a right-aligned mask from the two lengths.

Rows with no allowed keys use `O=0`, `row_max=-inf`, `row_mass=0`; their probability
row and contribution to all gradients are zero. This is an explicit extension
of the operation because ordinary softmax on an empty set is undefined. Masked
input entries must still be finite: NaNs are rejected rather than hidden by
masking. There are no additive attention biases or arbitrary dense masks.

## Online merge and backward

For a query row and keys seen so far, retain the maximum `m`, exponential sum
`ell`, and unnormalized weighted-value sum `u`. For a new block with scores `s`,

```text
m_new   = max(m, max(s))
alpha   = exp(m - m_new)
e       = exp(s - m_new)
ell_new = alpha * ell + sum(e)
u_new   = alpha * u   + sum_j e_j V_j
O       = u / ell   after all blocks.
```

Empty prefixes and all-masked blocks are handled explicitly without evaluating
`-inf - -inf`. The final tape retains `O`, `m`, and `ell`, along with read-only
copies of inputs, positions, and validity masks. Backward reconstructs a tile as

```text
P_tile = exp(S_tile - m[:,None]) / ell[:,None].
```

For upstream gradient `G`, the derivative calculation is

```text
delta_i = dot(G_i, O_i)
dP      = G V^T
dS_ij   = P_ij * (dP_ij - delta_i)
dQ      = scale * dS K
dK      = scale * dS^T Q
dV      = P^T G.
```

These products are evaluated tile by tile and accumulated. They compute the
same real-arithmetic operator as dense attention; results are subject to float64
rounding and underflow. Keeping `m` and `ell` separate fixes the showcased loss of
the small normalizer correction. It cannot recover information already lost in
the dot products, guarantee accurate gradients at every scale, or prevent all
possible cancellation.

## Two inspectable negative controls

**Collapsing the normalizer.** With `Q=[[1]]`, four keys equal to `2**55`, and
values `[0,1,2,3]`, the correct output is `1.5`. For upstream gradient 1,
`dV=[1/4,1/4,1/4,1/4]` and its sum is 1. The float64 spacing at `2**55` is 8,
so the correction `log(4)` disappears when added to that offset. The deliberately
collapsed normalizer gives probability mass 4, output 6 if used for reconstruction,
and incorrect `dV` mass 4. The figure sweeps powers of two to show where the effect
becomes visible; this is a synthetic numerical stress test, not a typical-logit
distribution or a measured training failure rate.

**Averaging normalized blocks.** For logits `[0,0,12,12]` and values `[0,0,1,1]`,
the two equal-size blocks have locally normalized outputs 0 and 1. Their equal
average is `0.5`, while the full output is
`1/(1+exp(-12)) ≈ 0.9999938558`. Equal block sizes do not imply equal softmax mass.
The online merge preserves the relative mass rather than averaging block outputs.

## What the demonstration checks

Six cases compare outputs and all three gradients against a separately written
dense reference with explicit per-row softmax Jacobians: unmasked, causal with
padding, offset causal queries with an empty prefix, all keys masked, sharp
logits, and a singleton. The main arrays have shapes `(37,7)`, `(53,7)`, `(53,5)`,
with query/key tiles `(7,11)`. The offset case has six empty rows; the all-masked
case has 37. The demo also checks conservation of the value-gradient sum over
active query rows.

In the committed local run, the largest output/gradient discrepancy across
these six cases was about `2.04e-14`. The maximum finite-difference discrepancy
was about `5.42e-10`. The JSON contains the individual measurements; small
platform-dependent changes in these rounding errors are expected.

The small finite-difference audit perturbs every one of 26 scalar entries in
`Q`, `K`, and `V`, using step `1e-6` and an independent dense scalar objective.
It is performed at moderate scales, where such perturbations are representable.
The huge-offset case instead has an analytic uniform-probability reference.

## Storage accounting, without a speed claim

The figure reports three **different array categories**:

- One dense float64 pair array: `8*nq*nk` bytes.
- One largest float64 pair tile: `8*min(tile_q,nq)*min(tile_k,nk)` bytes.
- All arrays retained in the tape: input snapshots, output, two row statistics,
  positions, and boolean validity masks.

At self-attention length 2048, with `d=16`, `dv=8`, and `(tile_q,tile_k)=(32,64)`,
one dense pair array occupies 32 MiB and one pair tile occupies 16 KiB. The tape
retains 856,064 bytes. **These are array payload counts, not peak memory.** Multiple
tile temporaries coexist; the tile size is not the total workspace. Caller-owned
input originals, backward gradient arrays, transient arrays, BLAS workspaces,
Python objects, and allocator overhead are excluded from the retained count.
Input copies are included in that count and cost extra storage relative to a
kernel that can safely borrow inputs.

The main arithmetic remains quadratic in sequence length. Backward recomputes
scores; the implementation does not skip causally masked tiles or measure GPU
memory traffic. Python loops can be slower than dense BLAS. No runtime, peak-RAM,
or end-to-end training speedup is asserted. The dense reference also forms an
explicit `nk`-by-`nk` Jacobian per row and is intended only as a small correctness
oracle, not as a competitive baseline.

## Minimal API

```python
import numpy as np
from split_attention import forward, backward, storage_accounting

q = np.array([[1.0]])
k = np.full((4, 1), 2.0**55)
v = np.arange(4.0)[:, None]
tape = forward(q, k, v, scale=1.0, tile_q=1, tile_k=2)
grad = backward(tape, np.ones_like(tape.output))

np.testing.assert_array_equal(tape.output, [[1.5]])
np.testing.assert_array_equal(grad.v, np.full((4, 1), 0.25))
assert storage_accounting(tape)["row_statistics_bytes"] == 16
```

Input sequence lengths are limited to 1–4096, feature widths to 1–256, and tile
sizes to 1–4096. Inputs are converted to float64; complex, boolean, string, and
nonfinite matrices are rejected. Validity masks must be boolean vectors.
Positions must be integer vectors in `[-2**62,2**62]`; their order need not be
sorted. Masks and scale are fixed for differentiation. Overflow or other invalid
arithmetic raises an error; underflow of negligible exponential weights to zero
is allowed. Finite inputs alone do not guarantee that every intermediate will
remain representable.

Caller input mutation does not change the tape's snapshots. Tape arrays are
read-only for ordinary use, but NumPy flags are not an integrity boundary:
manually constructing or altering a tape is unsupported. Dropout, batching,
multiple heads, low-precision types, autodiff integration, higher derivatives,
GPU kernels, and model training are outside the scope.

## Validation and references

The tests exercise multiple tile sizes, independent dense Jacobians, 90-digit
scalar Decimal outputs, finite differences, key permutation with positions,
common-key translation, gradient conservation, all-masked rows, causality at
position equality, snapshot isolation, storage counts, and invalid inputs.
GitHub Actions installs the package, runs the suite, and executes the full demo.
The workflow runs on pushes and pull requests and can also be rerun manually
from the repository's Actions tab.

Method sources:

- [Milakov and Gimelshein (2018), *Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867)
  explains stable online updates of the maximum and exponential sum.
- [Dao et al. (2022), *FlashAttention*](https://arxiv.org/abs/2205.14135)
  develops tiled attention and backward recomputation with hardware-aware
  implementation and analysis. This repository uses those general mathematical
  ideas in a small NumPy implementation; its reported hardware results do not
  apply to this project.

MIT licensed. All examples and artifacts are synthetic.
