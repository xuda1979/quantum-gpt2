"""Offline tests for the next-round SAPO problem-list harness (no NPU, no net).

Run:  python3 -m pytest tests/test_sapo_next_round_harness.py -q
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import sapo_next_round_harness as H  # noqa: E402


def _env(style, tasks):
    return {"style": style, "per_task": tasks}


# ---- envelope shapes -----------------------------------------------------
def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return str(p)


def test_load_single_dict_envelope(tmp_path):
    env = _env("hard_instruction", [
        {"task_id": "qiskitHumanEval/1", "passed": False,
         "stderr_tail": "ImportError: cannot import name 'execute' from 'qiskit'"}])
    p = _write(tmp_path, "a.json", json.dumps(env))
    envs, prov = H.load_envelopes([p])
    assert len(envs) == 1 and H._envelope_style(envs[0]) == "hard_instruction"
    assert len(prov[0]["sha256"]) == 64


def test_load_list_of_envelopes(tmp_path):
    envs_in = [_env("hard_instruction", []), _env("qhe_completion", [])]
    p = _write(tmp_path, "b.json", json.dumps(envs_in))
    envs, _ = H.load_envelopes([p])
    assert [H._envelope_style(e) for e in envs] == ["hard_instruction", "qhe_completion"]


def test_load_wrapped_envelopes(tmp_path):
    obj = {"source": "x", "envelopes": [_env("hard_instruction", []),
                                        _env("qhe_completion", [])]}
    p = _write(tmp_path, "c.json", json.dumps(obj))
    envs, _ = H.load_envelopes([p])
    assert len(envs) == 2


def test_load_jsonl_envelopes(tmp_path):
    lines = [json.dumps(_env("hard_instruction", [])),
             json.dumps(_env("qhe_completion", []))]
    p = _write(tmp_path, "d.jsonl", "\n".join(lines) + "\n")
    envs, _ = H.load_envelopes([p])
    assert len(envs) == 2


def test_load_rejects_unsupported(tmp_path):
    p = _write(tmp_path, "e.json", json.dumps({"no": "per_task"}))
    try:
        H.load_envelopes([p])
    except SystemExit:
        return
    raise AssertionError("expected SystemExit on unsupported shape")


# ---- collapse + scoring --------------------------------------------------
def test_build_problems_collapses_two_styles():
    envs = [
        _env("hard_instruction", [
            {"task_id": "T/1", "passed": False,
             "stderr_tail": "ImportError: cannot import name 'execute'"},
            {"task_id": "T/2", "passed": True, "stderr_tail": ""}]),
        _env("qhe_completion", [
            {"task_id": "T/1", "passed": False, "stderr_tail": "AssertionError"}]),
    ]
    probs, summary = H.build_problems(envs)
    assert len(probs) == 1
    p = probs[0]
    assert p.task_id == "T/1" and p.failed_styles == 2
    assert set(p.styles) == {"hard_instruction", "qhe_completion"}
    # driver is the higher-priority class (import > assertion)
    assert p.driver == "removed_api_import"
    assert summary["per_style"]["hard_instruction"] == {"total": 2, "passed": 1, "failed": 1}


def test_scoring_orders_two_style_import_above_single_assertion():
    envs = [
        _env("hard_instruction", [
            {"task_id": "T/import", "passed": False,
             "stderr_tail": "ImportError: cannot import name 'execute'"},
            {"task_id": "T/assert", "passed": False, "stderr_tail": "AssertionError"}]),
        _env("qhe_completion", [
            {"task_id": "T/import", "passed": False,
             "stderr_tail": "ImportError: cannot import name 'execute'"}]),
    ]
    probs, _ = H.build_problems(envs)
    order = [p.task_id for p in probs]
    assert order[0] == "T/import"          # 2-style import ranks first
    assert order[-1] == "T/assert"         # 1-style assertion ranks last


def test_scoring_deterministic_tiebreak():
    envs = [_env("hard_instruction", [
        {"task_id": "T/9", "passed": False, "stderr_tail": "AssertionError"},
        {"task_id": "T/2", "passed": False, "stderr_tail": "AssertionError"},
        {"task_id": "T/5", "passed": False, "stderr_tail": "AssertionError"}])]
    probs, _ = H.build_problems(envs)
    assert [p.task_id for p in probs] == ["T/2", "T/5", "T/9"]


# ---- compliance restriction ---------------------------------------------
def test_restrict_heldout_filters(tmp_path):
    split = _write(tmp_path, "split.json",
                   json.dumps({"heldout_ids": ["T/1"]}))
    envs = [_env("hard_instruction", [
        {"task_id": "T/1", "passed": False, "stderr_tail": "AssertionError"},
        {"task_id": "T/2", "passed": False, "stderr_tail": "AssertionError"}])]
    probs, _ = H.build_problems(envs)
    allowed = H.load_restrict_ids(split)
    selected, stats = H.select_problems(probs, limit=None, restrict=allowed)
    assert [p.task_id for p in selected] == ["T/1"]
    assert stats["dropped_by_restrict"] == 1


def test_limit_caps_after_restrict():
    envs = [_env("hard_instruction", [
        {"task_id": f"T/{i}", "passed": False, "stderr_tail": "AssertionError"}
        for i in range(5)])]
    probs, _ = H.build_problems(envs)
    selected, stats = H.select_problems(probs, limit=2, restrict=None)
    assert len(selected) == 2 and stats["dropped_by_limit"] == 3


# ---- dataset schema ------------------------------------------------------
def test_dataset_rows_use_build_line_schema():
    envs = [_env("hard_instruction", [
        {"task_id": "qiskitHumanEval/0", "passed": False, "stderr_tail": "AssertionError"}])]
    probs, _ = H.build_problems(envs)
    frozen = H._load_frozen_styles(["hard_instruction"])
    rows = H.build_dataset_rows(probs, ["hard_instruction"], frozen)
    assert len(rows) == 1
    r = rows[0]
    assert r["messages"][0]["role"] == "system"
    assert r["messages"][1]["role"] == "user"
    assert r["task_id"] == "qiskitHumanEval/0"
    assert r["style"] == "hard_instruction"
    # Schema must be EXACTLY build_line's (no extra columns -> lean ms-swift load).
    from train.make_dataset_qhe139 import build_line
    assert set(r) == set(build_line(frozen["hard_instruction"]["qiskitHumanEval/0"],
                                    "hard_instruction"))


def test_dataset_skips_unknown_task_fail_closed():
    envs = [_env("hard_instruction", [
        {"task_id": "qiskitHumanEval/999999", "passed": False,
         "stderr_tail": "AssertionError"}])]
    probs, _ = H.build_problems(envs)
    frozen = H._load_frozen_styles(["hard_instruction"])
    rows = H.build_dataset_rows(probs, ["hard_instruction"], frozen)
    assert rows == []  # no such frozen task -> dropped, never fabricated


# ---- end-to-end edge cases (exit codes / empty outputs) ------------------
def _run_args(tmp_path, eval_path, *, restrict="none", limit=0):
    return H.build_parser().parse_args([
        "--eval", eval_path, "--out-manifest", str(tmp_path / "m.json"),
        "--out-dataset", str(tmp_path / "d.jsonl"),
        "--restrict", restrict, "--limit", str(limit)])


def test_all_pass_eval_yields_empty_list_exit_nonzero(tmp_path):
    p = _write(tmp_path, "ap.json", json.dumps(_env("hard_instruction", [
        {"task_id": "qiskitHumanEval/0", "passed": True},
        {"task_id": "qiskitHumanEval/1", "passed": True}])))
    rc = H.run(_run_args(tmp_path, p))
    assert rc == 1  # nothing to train on
    man = json.load(open(tmp_path / "m.json"))
    assert man["eval_summary"]["n_problems"] == 0
    assert man["selection"]["selected"] == 0
    assert (tmp_path / "d.jsonl").read_text() == ""  # valid empty dataset


def test_restrict_filtering_everything_yields_empty_exit_nonzero(tmp_path):
    ev = _write(tmp_path, "f.json", json.dumps(_env("hard_instruction", [
        {"task_id": "qiskitHumanEval/0", "passed": False, "stderr_tail": "AssertionError"}])))
    allow = _write(tmp_path, "split.json",
                   json.dumps({"heldout_ids": ["qiskitHumanEval/999999"]}))
    rc = H.run(_run_args(tmp_path, ev, restrict=allow))
    assert rc == 1
    man = json.load(open(tmp_path / "m.json"))
    assert man["selection"]["selected"] == 0
    assert man["selection"]["dropped_by_restrict"] == 1


def test_limit_keeps_full_ranked_list_in_manifest(tmp_path):
    tasks = [{"task_id": f"qiskitHumanEval/{i}", "passed": False,
              "stderr_tail": "AssertionError"} for i in range(5)]
    # use real frozen ids so dataset rows can be emitted
    ev = _write(tmp_path, "l.json", json.dumps(_env("hard_instruction", tasks)))
    rc = H.run(_run_args(tmp_path, ev, limit=2))
    assert rc == 0
    man = json.load(open(tmp_path / "m.json"))
    assert man["selection"]["selected"] == 2
    assert man["selection"]["dropped_by_limit"] == 3
    assert len(man["all_problems"]) == 5       # full ranking preserved
    assert len(man["problems"]) == 2           # only the selected slice
