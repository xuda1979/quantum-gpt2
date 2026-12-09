"""Regression tests for the unified evaluation harness (evals/).

These pins the harness's contracts so the reusable path cannot silently drift
from the frozen graders:

  * ibm12: reference -> 100%, template -> 0% (positive/negative control)
  * qhe139: canonical -> 100%, template -> 0%, both prompt styles
  * slicing, split selection, id selection
  * crash-safe resume: completed tasks are skipped and not regenerated
  * per-run workdir isolation: two harness runs never share a scratch dir
  * fail-closed: a generation that raises is recorded as FAIL, not an abort
  * openai backend routes messages -> chat-completions (mock server)
  * decoupled grading interpreter: QHE139_GRADE_PYTHON is honored
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evals.benchmarks import get_benchmark  # noqa: E402
from evals.backends import make_backend  # noqa: E402
from evals.harness import run_eval  # noqa: E402


def _stub(bench, kind):
    from evals.cli import build_stub_map
    pm = build_stub_map(bench)
    gen, meta = make_backend("stub", kind_=kind, prompt_to_code=pm)
    return gen, meta


# ---- benchmark controls ---------------------------------------------------

def test_ibm12_reference_full_pass():
    b = get_benchmark("ibm12")
    gen, meta = _stub(b, "reference")
    r = run_eval(b, gen, meta=meta, verbose=False)
    assert r["total"] == 12 and r["passed"] == 12 and r["rate"] == 1.0


def test_ibm12_template_all_fail():
    b = get_benchmark("ibm12")
    gen, meta = _stub(b, "template")
    r = run_eval(b, gen, meta=meta, verbose=False)
    assert r["total"] == 12 and r["passed"] == 0


# qiskitHumanEval/93 has a DEGENERATE frozen check(): it overwrites the
# candidate's output with synth_clifford_full(random_clifford(n)) and asserts
# that against itself, so *any* code (incl. a do-nothing stub) passes. That is
# a property of the frozen benchmark, not the harness. A nonsense stub may
# therefore pass at most this one task; every non-degenerate task must fail.
DEGENERATE = {"qiskitHumanEval/93"}


@pytest.mark.parametrize("style", ["qhe_completion", "hard_instruction"])
def test_qhe139_canonical_full_pass(style):
    b = get_benchmark("qhe139", style=style)
    gen, meta = _stub(b, "reference")
    r = run_eval(b, gen, meta=meta, verbose=False)
    assert r["passed"] == r["total"] == 139, (style, r["passed"])


@pytest.mark.parametrize("style", ["qhe_completion", "hard_instruction"])
def test_qhe139_nonsense_stub_fails_all_real_tasks(style):
    b = get_benchmark("qhe139", style=style)
    gen, meta = _stub(b, "template")
    r = run_eval(b, gen, meta=meta, verbose=False)
    passed_ids = {t["task_id"] for t in r["per_task"] if t["passed"]}
    # Only the known-degenerate task may pass; everything else must fail.
    assert passed_ids <= DEGENERATE, (style, passed_ids)
    assert r["passed"] <= 1, (style, r["passed"])


def test_qhe139_split_and_ids():
    assert len(get_benchmark("qhe139", style="hard_instruction").rows()) == 139
    assert len(get_benchmark("qhe139", style="hard_instruction", split="train").rows()) == 88
    held = get_benchmark("qhe139", style="hard_instruction", split="heldout").rows()
    assert len(held) == 51
    b = get_benchmark("qhe139", style="hard_instruction")
    two = b.rows(ids=[held[0].task_id, held[1].task_id])
    assert {t.task_id for t in two} == {held[0].task_id, held[1].task_id}


def test_slicing():
    b = get_benchmark("qhe139", style="hard_instruction")
    s = b.rows(task_start=2, task_count=3)
    assert [t.task_id for t in s] == [t.task_id for t in b.rows()[2:5]]


# ---- resume / isolation / robustness -------------------------------------

def _seq_stub(b, kind="reference"):
    """Stub that counts how many tasks it actually generates."""
    from evals.cli import build_stub_map
    pm = build_stub_map(b)
    gen0, _ = make_backend("stub", kind_=kind, prompt_to_code=pm)
    calls = {"n": 0}

    def gen(messages):
        calls["n"] += 1
        return gen0(messages)
    return gen, calls


def test_resume_skips_completed(tmp_path):
    out = str(tmp_path / "r.json")
    b = get_benchmark("qhe139", style="hard_instruction")
    gen, calls = _seq_stub(b)
    r1 = run_eval(b, gen, out=out, verbose=False,
                  rows_kwargs={"task_start": 0, "task_count": 4})
    assert r1["passed"] == 4 and calls["n"] == 4

    # Second run over the same range must resume: regenerate nothing.
    gen2, calls2 = _seq_stub(b)
    r2 = run_eval(b, gen2, out=out, verbose=False,
                  rows_kwargs={"task_start": 0, "task_count": 4})
    assert calls2["n"] == 0, "resume regenerated already-done tasks"
    assert r2["passed"] == 4

    # Attempting a larger range only generates the NEW tail.
    gen3, calls3 = _seq_stub(b)
    r3 = run_eval(b, gen3, out=out, verbose=False,
                  rows_kwargs={"task_start": 0, "task_count": 6})
    assert calls3["n"] == 2 and r3["total"] == 6 and r3["passed"] == 6


def test_no_resume_regenerates(tmp_path):
    out = str(tmp_path / "r.json")
    b = get_benchmark("ibm12")
    gen, calls = _seq_stub(b)
    run_eval(b, gen, out=out, verbose=False, rows_kwargs={"task_count": 2})
    gen2, calls2 = _seq_stub(b)
    run_eval(b, gen2, out=out, resume=False, verbose=False, rows_kwargs={"task_count": 2})
    assert calls2["n"] == 2


def test_workdir_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("QHE139_WORKDIR", str(tmp_path / "wd"))
    from evals.harness import _fresh_workdir
    d1, d2 = _fresh_workdir(), _fresh_workdir()
    assert d1 != d2 and os.path.isdir(d1) and os.path.isdir(d2)


def test_generation_error_is_fail_closed():
    b = get_benchmark("ibm12")

    def boom(_messages):
        raise RuntimeError("model crashed")
    r = run_eval(b, boom, verbose=False, rows_kwargs={"task_count": 3})
    assert r["total"] == 3 and r["passed"] == 0
    assert all(t["gen_error"] for t in r["per_task"])
    assert all(t["passed"] is False for t in r["per_task"])


def test_atomic_result_written(tmp_path):
    out = str(tmp_path / "res.json")
    b = get_benchmark("ibm12")
    gen, meta = _stub(b, "reference")
    run_eval(b, gen, out=out, meta=meta, verbose=False, rows_kwargs={"task_count": 2})
    d = json.load(open(out))
    assert d["passed"] == 2 and d["total"] == 2 and d["backend"] == "stub"


# ---- openai backend -------------------------------------------------------

def test_openai_backend_mock(monkeypatch):
    """The openai backend must POST messages and return choices[0].content."""
    b = get_benchmark("ibm12")
    from evals.cli import build_stub_map
    pm = build_stub_map(b)

    class _Resp:
        def __init__(self, body):
            self._b = body

        def read(self):
            return json.dumps(self._b).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = {}

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode())
        seen["messages"] = body["messages"]
        user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        code = pm[user]["reference"]
        return _Resp({"choices": [{"message": {"content": "```python\n" + code + "\n```"}}]})

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    gen, meta = make_backend("openai", endpoint="http://x:1", model="m")
    r = run_eval(b, gen, meta=meta, verbose=False, rows_kwargs={"task_count": 2})
    assert r["passed"] == 2
    assert seen["messages"][0]["role"] == "user"


# ---- decoupled grading interpreter ---------------------------------------

def test_grade_python_honored(monkeypatch):
    """run_candidate must exec in QHE139_GRADE_PYTHON when set."""
    from grader import qhe139_runner as R
    rows = R.load_rows("hard_instruction")
    row = rows[0]
    # Point the grader at a non-existent interpreter: the subprocess fails,
    # proving the env var is actually consulted (not ignored -> sys.executable).
    monkeypatch.setenv("QHE139_GRADE_PYTHON", "/nonexistent/python")
    res = R.run_candidate(row["canonical_solution"], row, "hard_instruction",
                          workdir=R.tempdir_for())
    assert res["passed"] is False


def test_ibm12_grade_python_honored(monkeypatch):
    """grader.runner must honor GRADE_PYTHON and fail closed on a bad path."""
    import problems.dataset as D
    from grader.runner import run_candidate
    p = D.PROBLEMS[0]
    assert run_candidate(p["reference"], p)["passed"] is True
    monkeypatch.setenv("GRADE_PYTHON", "/nonexistent/python")
    res = run_candidate(p["reference"], p)
    assert res["passed"] is False and "interpreter error" in res["reason"]


def _build_tiny_model(tmp_path):
    """A randomly-initialized Qwen2 + word tokenizer: real HF load path, no net."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4,
             "def": 5, "build": 6, "(": 7, ")": 8, ":": 9, "\n": 10,
             "return": 11, "qc": 12}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.decoder = decoders.WordPiece()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>",
                                   eos_token="<eos>", unk_token="<unk>")
    fast.chat_template = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n"
                          "{% endfor %}assistant:")
    d = str(tmp_path / "tiny")
    fast.save_pretrained(d)
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=64, tie_word_embeddings=True)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    return d


def test_hf_backend_end_to_end(tmp_path):
    """The HF backend (primary 14B path) must load + generate with no dtype warning."""
    import warnings
    pytest.importorskip("tokenizers")
    d = _build_tiny_model(tmp_path)
    from evals.backends import make_backend
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gen, meta = make_backend("hf", model=d, device="cpu", dtype="fp32",
                                 max_new_tokens=4)
        text = gen([{"role": "user", "content": "def build"}])
        dep = [x for x in w if "torch_dtype" in str(x.message)]
    assert isinstance(text, str)          # generation ran
    assert meta["backend"] == "hf" and meta["device"] == "cpu"
    assert not dep, "torch_dtype deprecation warning -> dtype kwarg not version-robust"


def test_hf_backend_cpu_dtype_downgrade(tmp_path):
    """bf16 on CPU must silently downgrade to fp32 and still generate."""
    pytest.importorskip("tokenizers")
    d = _build_tiny_model(tmp_path)
    from evals.backends import make_backend
    gen, _ = make_backend("hf", model=d, device="cpu", dtype="bf16", max_new_tokens=3)
    assert isinstance(gen([{"role": "user", "content": "hello"}]), str)
