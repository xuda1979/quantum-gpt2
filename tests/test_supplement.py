"""Tests for the eval-side websearch supplement overlay (evals/supplement.py)
and its CLI wiring. Network is always mocked so this runs offline."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evals.supplement as S  # noqa: E402


def test_disabled_is_passthrough():
    msgs = [{"role": "user", "content": "solve X"}]
    assert S.make_supplementer(enabled=False)(msgs) is msgs


def test_enabled_without_hits_is_passthrough(monkeypatch):
    monkeypatch.setattr(S, "format_supplement", lambda *a, **k: "")
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": "solve X"}]
    assert S.make_supplementer()(msgs) is msgs


def test_injects_into_last_user_message(monkeypatch):
    monkeypatch.setattr(
        S, "format_supplement",
        lambda *a, **k: "Relevant reference notes (from public documentation; "
                        "use them to produce a correct, current API answer):\n"
                        "Use qiskit.transpile.")
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "build GHZ"}]
    out = S.make_supplementer()(msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1]["content"].startswith("Relevant reference notes")
    assert out[1]["content"].endswith("build GHZ")
    assert "\n\nbuild GHZ" in out[1]["content"]


def test_cache_reuses_block(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(problem, **k):
        calls["n"] += 1
        return "Relevant reference notes (from public documentation; use them to produce a correct, current API answer):\nX."
    monkeypatch.setattr(S, "format_supplement", fake)
    inj1 = S.make_supplementer(cache_dir=str(tmp_path))
    inj2 = S.make_supplementer(cache_dir=str(tmp_path))
    msgs = [{"role": "user", "content": "same problem"}]
    inj1(msgs)
    inj2(msgs)  # new supplementer, same cache dir -> must hit disk cache
    assert calls["n"] == 1


def test_failure_falls_back_to_passthrough(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(S, "format_supplement", boom)
    msgs = [{"role": "user", "content": "q"}]
    assert S.make_supplementer()(msgs) is msgs
