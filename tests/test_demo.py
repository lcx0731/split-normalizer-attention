import json
import subprocess

from split_attention.demo import block_average_audit, common_offset_audit, finite_difference_audit


def test_every_small_objective_derivative_against_finite_differences():
    result = finite_difference_audit()
    assert result["scalar_derivatives_checked"] == 26
    assert max(result["max_absolute_errors"].values()) < 2e-8


def test_numerical_negative_controls_reproduce():
    offset = common_offset_audit()[-1]
    assert offset["split_dV_mass"] == 1
    assert offset["collapsed_lse_dV_mass"] == 4
    assert offset["split_output"] == 1.5
    assert offset["collapsed_lse_output"] == 6
    block = block_average_audit()
    assert block["correct_output"] > 0.99999
    assert block["equal_average_of_locally_normalized_blocks"] == 0.5


def test_installed_cli_and_full_synthetic_report(tmp_path):
    result = subprocess.run(["attention-audit", "--output", str(tmp_path)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["dense_cases"] == 6
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert all(report["validation"].values())
    cases = {r["name"]: r for r in report["dense_comparisons"]}
    assert cases["all_keys_masked"]["all_masked_rows"] == 37
    assert cases["offset_causal_empty_prefix"]["all_masked_rows"] == 6
    assert max(max(r["max_absolute_errors"].values()) for r in cases.values()) < 1e-10
    assert report["storage_sweep"][-1]["sequence_length"] == 2048
    assert report["storage_sweep"][-1]["one_largest_pair_tile_bytes"] == 16384
    assert (tmp_path / "attention_audit.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {p.name for p in tmp_path.iterdir()} == {"metrics.json", "attention_audit.png"}
