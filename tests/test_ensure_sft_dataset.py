"""Regression tests for tools/ensure_sft_dataset.py (the SFT-dataset maintainer).

They pin the invariants the loop depends on:
  - verify() reports 'missing' when no receipt exists
  - verify() reports 'exists' only when the dataset file matches the receipt's
    row count AND sha256 AND train_ready AND a compliant overlap verdict
  - verify() reports 'stale' on sha/row tamper (a dataset that no longer equals
    the verified artifact must be rebuilt, never trusted)
  - a rebuild reproduces from the receipt's OWN recorded sources (so the result
    is byte-identical to what was verified), not from a heuristic source guess

Tests build tiny corpora in a temp dir; they do not touch the real datasets.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools.ensure_sft_dataset as E  # noqa: E402


def test_verify_missing_when_no_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "REPO", str(tmp_path))
    r = E.verify("none")
    assert r["status"] == "missing"


def _make_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "REPO", str(tmp_path))
    (tmp_path / "results").mkdir()
    (tmp_path / "train/out").mkdir(parents=True)
    ds = tmp_path / "train/out/sft_dataset_x.jsonl"
    ds.write_text('{"id": "a"}\n{"id": "b"}\n')
    sha = E._sha256(str(ds))
    rcpt = {
        "dataset": {"path": str(ds), "n_rows": 2, "sha256": sha},
        "sources": [{"path": "S1"}],
        "train_ready": True,
        "overlap": {"verdict": "COMPLIANT_NO_PROBLEM_LEAKAGE"},
    }
    (tmp_path / "results/sft_dataset_x_receipt.json").write_text(json.dumps(rcpt))
    return ds, rcpt


def test_verify_exists_when_matches_receipt(tmp_path, monkeypatch):
    ds, _ = _make_verified(tmp_path, monkeypatch)
    r = E.verify("x")
    assert r["status"] == "exists"
    assert r["n_rows"] == 2


def test_verify_stale_on_tamper(tmp_path, monkeypatch):
    ds, _ = _make_verified(tmp_path, monkeypatch)
    ds.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n')  # rows changed
    r = E.verify("x")
    assert r["status"] == "stale"
    assert "rows" in r["reason"]


def test_verify_stale_when_not_train_ready(tmp_path, monkeypatch):
    ds, rcpt = _make_verified(tmp_path, monkeypatch)
    rcpt["train_ready"] = False
    (tmp_path / "results/sft_dataset_x_receipt.json").write_text(json.dumps(rcpt))
    r = E.verify("x")
    assert r["status"] == "stale"


def test_sources_prefers_receipt(tmp_path, monkeypatch):
    _make_verified(tmp_path, monkeypatch)
    # S1 does not exist on disk, so provenance should fall back to discovery.
    srcs, prov = E.sources_for("x")
    assert prov in ("receipt", "discovery")
    # With S1 present, the receipt list wins verbatim (resolved to REPO).
    (tmp_path / "S1").write_text("x\n")
    srcs, prov = E.sources_for("x")
    assert prov == "receipt"
    assert srcs == [os.path.join(str(tmp_path), "S1")]


def test_ensure_check_only_does_not_build(tmp_path, monkeypatch):
    ds, _ = _make_verified(tmp_path, monkeypatch)
    ds.write_text('{"id": "z"}\n')  # tamper -> stale
    r = E.ensure("x", check_only=True)
    assert r["status"] == "stale"
    assert r["action"] == "would_rebuild"


def test_best_from_reports_ranks_full_dual_style_over_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "REPO", str(tmp_path))
    (tmp_path / "results").mkdir()
    # Full dual-style report: hard 25 + qhe 54 = 79.
    (tmp_path / "results/round_report_good.md").write_text(
        "## TRUE evaluation (aligned grader, frozen IBM-139)\n\n"
        "| style | passed | total | rate |\n"
        "|---|---|---|---|\n"
        "| hard_instruction | 25 | 139 | 18.0% |\n"
        "| qhe_completion | 54 | 139 | 38.9% |\n\n"
        "## SAPO rollout problem list\n\n"
        "| # | task_id | driver |\n|---|---|---|\n"
        "| 1 | qiskitHumanEval/1 | removed_api_import |\n"
    )
    # Single-style report with a high qhe number that must NOT win: 60 total, 1 style.
    (tmp_path / "results/round_report_qheonly.md").write_text(
        "## TRUE evaluation\n\n"
        "| style | passed | total | rate |\n|---|---|---|---|\n"
        "| qhe_completion | 60 | 139 | 43% |\n"
    )
    b = E.best_from_reports()
    assert b["tag"] == "good"
    assert b["n_styles"] == 2
    assert b["total"] == 79
    assert b["styles"] == {"hard_instruction": 25, "qhe_completion": 54}
    # SAPO table must not leak into styles (task_id cells are not style names).
    assert "qiskitHumanEval/1" not in b["styles"]
