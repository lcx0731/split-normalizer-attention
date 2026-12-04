"""Seeded synthetic accuracy checks, explicit numerical failures, array accounting."""

import argparse
import json
from pathlib import Path

import numpy as np

from .kernel import backward, forward, storage_accounting
from .reference import dense


def error(left, right):
    return float(np.max(np.abs(left - right)))


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def check_case(name, q, k, v, g, **kwargs):
    tape = forward(q, k, v, tile_q=7, tile_k=11, **kwargs)
    grad = backward(tape, g)
    expected, derivatives, p = dense(q, k, v, g, **kwargs)
    differences = {"output": error(tape.output, expected),
                   "dQ": error(grad.q, derivatives[0]),
                   "dK": error(grad.k, derivatives[1]),
                   "dV": error(grad.v, derivatives[2])}
    require(max(differences.values()) < 1e-10, f"dense comparison failed: {name}")
    active = np.sum(p, axis=1) > 0
    conservation = error(grad.v.sum(axis=0), g[active].sum(axis=0))
    require(conservation < 1e-10, f"gradient conservation failed: {name}")
    require(np.array_equal(tape.output[~active], np.zeros_like(tape.output[~active])), "nonzero all-masked output")
    require(np.array_equal(grad.q[~active], np.zeros_like(grad.q[~active])), "nonzero all-masked dQ")
    return {"name": name, "query_count": len(q), "key_count": len(k),
            "all_masked_rows": int(np.sum(~active)), "max_absolute_errors": differences,
            "dV_sum_conservation_error": conservation,
            "storage": storage_accounting(tape)}


def finite_difference_audit():
    rng = np.random.default_rng(2718)
    arrays = [rng.normal(size=shape) for shape in ((3, 2), (4, 2), (4, 3))]
    g = rng.normal(size=(3, 3))
    kwargs = {"causal": True, "q_positions": [1, 3, 4], "k_positions": [0, 1, 2, 4],
              "key_valid": [True, True, False, True], "tile_q": 2, "tile_k": 3}
    grad = backward(forward(*arrays, **kwargs), g)
    differences = {}
    step = 1e-6
    # Differentiate the independent dense scalar objective, not the tiled code.
    dense_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("tile_")}
    def objective():
        return float(np.sum(dense(*arrays, g, **dense_kwargs)[0] * g))
    for name, a, analytic in zip(("dQ", "dK", "dV"), arrays, (grad.q, grad.k, grad.v)):
        numeric = np.zeros_like(a)
        for index in np.ndindex(a.shape):
            original = a[index]
            a[index] = original + step
            high = objective()
            a[index] = original - step
            low = objective()
            a[index] = original
            numeric[index] = (high - low) / (2 * step)
        differences[name] = error(analytic, numeric)
    require(max(differences.values()) < 2e-8, "finite differences failed")
    return {"step": step, "max_absolute_errors": differences, "scalar_derivatives_checked": 26}


def common_offset_audit():
    v = np.arange(4, dtype=float)[:, None]
    rows = []
    for power in (0, 10, 20, 30, 40, 45, 48, 50, 52, 54, 55):
        offset = float(2**power)
        tape = forward([[1.0]], np.full((4, 1), offset), v, scale=1.0, tile_k=2)
        grad = backward(tape, [[1.0]])
        # Deliberately lossy alternative: collapse two statistics into one float.
        log_normalizer = tape.row_max[0] + np.log(tape.row_mass[0])
        collapsed_p = np.exp(np.full(4, offset) - log_normalizer)
        require(error(grad.v, np.full((4, 1), 0.25)) == 0.0, "uniform gradient reference failed")
        require(tape.output[0, 0] == 1.5, "uniform output reference failed")
        rows.append({"offset_power_of_two": power,
                     "split_dV_mass": float(grad.v.sum()),
                     "collapsed_lse_dV_mass": float(collapsed_p.sum()),
                     "collapsed_lse_output": float(collapsed_p @ v[:, 0]),
                     "split_output": float(tape.output[0, 0])})
    require(rows[-1]["collapsed_lse_dV_mass"] == 4.0, "large-offset counterexample failed")
    return rows


def block_average_audit():
    q = np.array([[1.0]])
    k = np.array([[0.0], [0.0], [12.0], [12.0]])
    v = np.array([[0.0], [0.0], [1.0], [1.0]])
    exact = 1 / (1 + np.exp(-12.0))
    correct = float(forward(q, k, v, scale=1.0, tile_k=2).output[0, 0])
    block_outputs = [float(forward(q, k[a:a+2], v[a:a+2], scale=1.0).output[0, 0]) for a in (0, 2)]
    wrong = sum(block_outputs) / 2
    require(abs(correct - exact) < 1e-15 and wrong == 0.5, "block-mass counterexample failed")
    return {"correct_output": correct, "analytic_output": float(exact),
            "equal_average_of_locally_normalized_blocks": wrong}


def run(output):
    rng = np.random.default_rng(1729)
    q, k, v, g = [rng.normal(size=shape) for shape in ((37, 7), (53, 7), (53, 5), (37, 5))]
    qv, kv = np.ones(37, bool), np.ones(53, bool)
    qv[::11], kv[::7] = False, False
    cases = [
        check_case("unmasked", q, k, v, g),
        check_case("causal_with_padding", q, k, v, g, causal=True, query_valid=qv, key_valid=kv),
        check_case("offset_causal_empty_prefix", q, k, v, g, causal=True, q_positions=np.arange(37) - 4, k_positions=np.arange(53) + 2),
        check_case("all_keys_masked", q, k, v, g, key_valid=np.zeros(53, bool)),
        check_case("sharp_logits", 30*q, 30*k, v, g),
        check_case("singleton", q[:1], k[:1], v[:1], g[:1]),
    ]
    storage = []
    for length in (64, 128, 256, 512, 1024, 2048):
        a = rng.normal(size=(length, 16))
        b = rng.normal(size=(length, 16))
        c = rng.normal(size=(length, 8))
        tape = forward(a, b, c, tile_q=32, tile_k=64, causal=True)
        storage.append({"sequence_length": length, **storage_accounting(tape)})
    report = {
        "data": "Seeded synthetic NumPy arrays; no external or private data",
        "dtype": "float64", "seed": 1729,
        "dense_comparisons": cases,
        "finite_difference_check": finite_difference_audit(),
        "large_common_offset": common_offset_audit(),
        "block_average_negative_control": block_average_audit(),
        "storage_sweep": storage,
        "storage_scope": "Array payload accounting only; not peak RAM, GPU traffic, or a speed benchmark. One pair tile is not total workspace.",
        "validation": {"dense_checks_passed": True, "finite_differences_passed": True,
                       "counterexamples_reproduced": True},
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    plot(report, output)
    return report


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    blue, orange, green = "#21618c", "#c65d22", "#26734d"
    ax = axes[0, 0]
    data = report["dense_comparisons"]
    for key, color in (("output", blue), ("dQ", orange), ("dK", green), ("dV", "#884ea0")):
        ax.plot(range(len(data)), [max(r["max_absolute_errors"][key], 1e-17) for r in data], "o-", label=key, color=color)
    ax.set(yscale="log", ylabel="Maximum absolute error", title="Tiled vs dense reference (float64)",
           xticks=range(len(data)), xticklabels=["Full", "Causal +\npadding", "Offset\nprefix", "All\nmasked", "Sharp", "Single"])
    ax.legend(ncols=4, fontsize=9)
    ax.text(0.5, -0.19, "Exact zeros displayed at 1e-17", transform=ax.transAxes, ha="center", fontsize=9)
    ax = axes[0, 1]
    rows = report["large_common_offset"]
    ax.plot([r["offset_power_of_two"] for r in rows], [r["collapsed_lse_dV_mass"] for r in rows], "o-", color=orange, label="Collapsed log-normalizer")
    ax.plot([r["offset_power_of_two"] for r in rows], [r["split_dV_mass"] for r in rows], "s-", color=blue, label="Separate max and sum")
    ax.set(title="Equal logits: backward probability mass", xlabel="Common logit offset = 2^exponent", ylabel="Sum of dV (upstream gradient = 1)", ylim=(0.5, 4.4))
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    neg = report["block_average_negative_control"]
    bars = ax.bar(["Merged using\nrelative masses", "Equal average of\nblock outputs"], [neg["correct_output"], neg["equal_average_of_locally_normalized_blocks"]], color=[blue, orange])
    ax.bar_label(bars, fmt="%.6f", padding=4)
    ax.set(title="Local normalization loses block weights", ylabel="Output", ylim=(0, 1.18))
    ax.text(0.5, -0.21, "Logits [0, 0, 12, 12]; values [0, 0, 1, 1]", transform=ax.transAxes, ha="center", fontsize=9)
    ax = axes[1, 1]
    rows = report["storage_sweep"]
    lengths = [r["sequence_length"] for r in rows]
    for key, label, color in (("one_dense_pair_array_bytes", "One dense pair array", orange),
                              ("retained_array_bytes", "All retained tape arrays", blue),
                              ("one_largest_pair_tile_bytes", "One largest pair tile", green)):
        ax.plot(lengths, [r[key]/1024 for r in rows], "o-", label=label, color=color)
    ax.set(xscale="log", yscale="log", title="Array payload accounting; d=16, dv=8", xlabel="Sequence length", ylabel="KiB (not peak RAM)", xticks=lengths, xticklabels=lengths)
    ax.legend(fontsize=9)
    fig.suptitle("Split-normalizer attention | synthetic correctness and numerical limits", fontsize=14)
    fig.savefig(output / "attention_audit.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({"dense_cases": len(report["dense_comparisons"]),
                      "largest_dense_error": max(max(r["max_absolute_errors"].values()) for r in report["dense_comparisons"]),
                      "finite_difference_max_error": max(report["finite_difference_check"]["max_absolute_errors"].values()),
                      "validation": report["validation"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
