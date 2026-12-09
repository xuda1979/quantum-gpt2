"""Offline unit tests for the knowledge-SFT harness (no network, no NPU).

Run:  python3 -m pytest train/knowledge_harness/test_knowledge_harness.py -q
"""
import json
import os

from train.knowledge_harness import classify, emit, kb, overlap, runner

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_KB = os.path.join(HERE, "kb_qiskit_1x_to_2x.jsonl")


def _env(style, tasks):
    return {"style": style, "per_task": tasks}


def test_classify_classes():
    cases = {
        "ImportError: cannot import name 'execute' from 'qiskit'": "removed_api_import",
        "ModuleNotFoundError: No module named 'qiskit.test'": "removed_api_call",
        "TypeError: generate_preset_pass_manager() got an unexpected keyword argument 'level'": "kwarg_error",
        "TypeError: unsupported operand type(s)": "type_error",
        "AttributeError: 'QuantumCircuit' object has no attribute 'x2'": "attribute_error",
        "NameError: name 'qc' is not defined": "name_error",
        "SyntaxError: invalid syntax": "syntax_error",
        "SyntaxError: unterminated string literal (detected at line 3)": "truncation",
        "AssertionError": "assertion_semantic",
        "EXEC_TIMEOUT": "timeout",
        "SomeWeirdError: boom": "other",
    }
    for stderr, want in cases.items():
        recs = classify.records_from_envelope(
            _env("hard_instruction", [{"task_id": "t", "passed": False,
                                       "stderr_tail": stderr}]))
        assert len(recs) == 1
        assert recs[0].cls == want, f"{stderr!r} -> {recs[0].cls} (want {want})"
        assert recs[0].is_knowledge == (want in classify.KNOWLEDGE_CLASSES)


def test_classify_skips_passed():
    recs = classify.records_from_envelope(
        _env("qhe", [{"task_id": "a", "passed": True},
                     {"task_id": "b", "passed": False, "stderr_tail": "ImportError"}]))
    assert [r.task_id for r in recs] == ["b"]


def test_kb_loads_and_is_unique():
    facts = kb.load_kb(DEFAULT_KB)
    assert len(facts) >= 20
    assert len({f.id for f in facts}) == len(facts)
    for f in facts:
        assert f.answer and f.rule and f.symbol


def test_kb_answers_execute_locally():
    facts = kb.load_kb(DEFAULT_KB)
    verified, drops = kb.attest(facts, runner.LocalRunner())
    assert not drops, drops
    assert len(verified) == len(facts)


def test_targeted_emission_prefers_evidence():
    facts = kb.load_kb(DEFAULT_KB)
    failures = classify.records_from_envelope(_env("hard_instruction", [
        {"task_id": "t", "passed": False,
         "stderr_tail": "ImportError: cannot import name 'execute' from 'qiskit'"},
    ]))
    rows, stats = emit.emit(facts, failures, emit.EmitConfig(families=("rewrite",)))
    assert stats["by_reason"].get("symbol_in_stderr", 0) >= 1
    assert any(r["id"] == "kh_rewrite_execute_to_transpile_run" for r in rows)
    # the prompt that surfaces the failure fact warns about `execute`
    exec_row = next(r for r in rows if r["id"] == "kh_rewrite_execute_to_transpile_run")
    assert "execute" in exec_row["messages"][1]["content"]


def test_assertion_failures_produce_no_rows():
    facts = kb.load_kb(DEFAULT_KB)
    failures = classify.records_from_envelope(_env("hard_instruction", [
        {"task_id": "t", "passed": False, "stderr_tail": "AssertionError"},
    ]))
    # class-based widening keeps assertion ===> no knowledge facts selected
    rows, stats = emit.emit(facts, failures, emit.EmitConfig())
    assert stats["targeted_facts"] == 0
    assert rows == []


def test_overlap_gate_clean_on_diverse_corpus():
    facts = kb.load_kb(DEFAULT_KB)
    rows, _ = emit.emit(facts, [], emit.EmitConfig(include_all_facts=True))
    verdict = overlap.check(rows)
    assert verdict["verdict"] == "COMPLIANT_NO_PROBLEM_LEAKAGE", verdict
    assert verdict["bands"]["10"] == 0


def test_runner_spec_builder():
    assert isinstance(runner.build_runner("local"), runner.LocalRunner)
    assert isinstance(runner.build_runner("http://127.0.0.1:1"), runner.HttpExecRunner)
    assert isinstance(runner.build_runner("shell:python3"), runner.ShellTemplateRunner)
