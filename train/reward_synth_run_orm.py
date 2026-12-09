"""§4-compliant dense ms-swift ORM for SAPO on the SYNTHETIC corpus.

Why this exists: harness_sapo.py previously trained on `make_dataset_qhe139`
prompts and graded with `qhe139p` (IBM-139 tests). STATE_L0 §17/§69 rule
train==eval on IBM-139 a leak ("最高约束"), so the SAPO harness must get BOTH
its prompts and its reward from the purely synthetic modern-API corpus
(train/out/synthetic_modern_corpus.jsonl — contains NO IBM text/canonicals).

Reward design (monotone, fail-closed, dense enough for GRPO groups):
    0.0   no extractable code
    0.1   not runnable (syntax/import/module-level error)
    0.4   module runs but prompt's entry function is missing
    0.6   entry defined but call raises or returns None
    0.8   entry returns a value, but legacy pre-2.x Qiskit API patterns found
    1.0   entry returns a value AND zero legacy-API patterns (modern style)

The legacy-API ban list is qiskit 2.x reality (execute/Aer/opflow/providers.aer/
Unroller/bind_parameters/IBMQ/qiskit.test|tools|extensions), NOT derived from
any IBM benchmark task. Entry point is parsed from the prompt's `fn()` marker;
call args are synthesized from the signature (defaults first, else 2/1024/0.7
by name). Grading runs each candidate in the separate grade interpreter
(QHE139_GRADE_PYTHON) via subprocess with a per-task timeout.

Registers under name "synthrun".
"""
import ast
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

DEFAULT_CORPUS = os.path.join(REPO, "train", "out",
                              "synthetic_modern_corpus.jsonl")
PER_TASK_TIMEOUT_S = 30

# --- legacy pre-2.x API detectors (pure AST, no qiskit import needed) ------- #
_BANNED_IMPORT_NAMES = {
    "Aer", "execute", "BasicAer", "Unroller", "IBMQ", "opflow", "test",
    "tools", "extensions",
}
_BANNED_IMPORT_MODULES = {
    "qiskit.opflow", "qiskit.test", "qiskit.tools", "qiskit.extensions",
    "qiskit.providers.aer", "qiskit.providers.basicaer",
}
_BANNED_CALL_ATTRS = {"execute", "bind_parameters", "run_validation"}
_BANNED_NAME_CALLS = {"execute", "Unroller", "IBMQ"}


def legacy_api_hits(source):
    """Return sorted list of banned-API descriptors found via AST scan."""
    hits = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                mod = ".".join(a.name.split(".")[:3])
                if mod in _BANNED_IMPORT_MODULES:
                    hits.add("import:" + mod)
                elif root == "qiskit" and a.name.split(".")[-1] in (
                        "Aer", "execute", "BasicAer", "IBMQ"):
                    hits.add("import:" + a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in _BANNED_IMPORT_MODULES:
                hits.add("from:" + mod)
            elif mod == "qiskit" or mod.startswith("qiskit."):
                for a in node.names:
                    if a.name in _BANNED_IMPORT_NAMES:
                        hits.add(f"from:{mod}.{a.name}")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _BANNED_NAME_CALLS:
                hits.add("call:" + f.id)
            elif isinstance(f, ast.Attribute) and f.attr in _BANNED_CALL_ATTRS:
                hits.add("call:" + f.attr)
    return sorted(hits)


_ENTRY_RE = re.compile(r"`([A-Za-z_]\w*)\s*\([^)`]*\)`")
_ENTRY_BANNED = {"execute", "aer", "bind_parameters", "unroller", "ibmq",
                 "basicaer"}


def entry_from_prompt(prompt):
    """First backticked call-like marker whose name is not a banned-API
    mention (e.g. 'do not use the removed execute()')."""
    cands = _ENTRY_RE.findall(prompt or "")
    for name in cands:
        if name.lower() not in _ENTRY_BANNED:
            return name
    return cands[0] if cands else None


def extract_candidate_code(text):
    """Strip markdown fences; prefer the last fenced python block."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


# --- grading --------------------------------------------------------------- #
# Candidate code is embedded base64 and exec'd into its own globals dict — no
# indentation injection, no name collisions with the harness prologue.
_PROGRAM_TMPL = """
import base64 as _b64, json as _sj, inspect as _si
_src = _b64.b64decode({src_b64!r}).decode('utf-8', 'replace')
_g = {{'__name__': '__main__'}}
try:
    exec(compile(_src, 'candidate', 'exec'), _g)
except Exception as _me:
    print('SYNTH_MOD_ERR', type(_me).__name__)
else:
    _fn = _g.get({entry!r})
    _defined = callable(_fn)
    _ret = None
    _cerr = None
    if _defined:
        try:
            _args = []
            for _p in _si.signature(_fn).parameters.values():
                if _p.default is not _si.Parameter.empty:
                    _args.append(_p.default)
                elif _p.name == 'shots':
                    _args.append(1024)
                elif _p.name == 'seed':
                    _args.append(0)
                elif _p.name in ('theta', 'angle', 'x', 'val', 'p', 't'):
                    _args.append(0.7)
                else:
                    _args.append(2)
            _ret = _fn(*_args)
        except Exception as _ce:
            _cerr = type(_ce).__name__
    print('SYNTH_MARK', _sj.dumps({{
        'defined': _defined, 'ret': _ret is not None,
        'type': type(_ret).__name__, 'err': _cerr}}))
"""


def _grade_py():
    return os.environ.get("QHE139_GRADE_PYTHON") or sys.executable


def run_synth_grade(code, entry, timeout_s=None, workdir=None):
    """Execute candidate in the grade interpreter; parse the SYNTH_MARK json."""
    timeout_s = timeout_s or PER_TASK_TIMEOUT_S
    src_b64 = base64.b64encode((code or "").encode("utf-8")).decode("ascii")
    program = _PROGRAM_TMPL.format(src_b64=src_b64, entry=entry or "__none__")
    wd = workdir or tempfile.mkdtemp(prefix="synthgrade_")
    prog = os.path.join(wd, "synth_cand.py")
    with open(prog, "w") as f:
        f.write(program)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    t0 = time.time()
    try:
        r = subprocess.run([_grade_py(), prog], capture_output=True, text=True,
                           timeout=timeout_s, cwd=wd, env=env)
        out = r.stdout or ""
        err = r.stderr or ""
        rc = r.returncode
    except subprocess.TimeoutExpired:
        return {"ran": False, "mod_err": "EXEC_TIMEOUT", "defined": False,
                "ret": False, "err": None, "stderr_tail": "EXEC_TIMEOUT"}
    mod_err = re.search(r"SYNTH_MOD_ERR\s+(\w+)", out)
    mark = None
    for ln in out.splitlines():
        if ln.startswith("SYNTH_MARK"):
            try:
                mark = json.loads(ln.split(" ", 1)[1])
            except Exception:
                mark = None
    return {
        "ran": not mod_err and rc == 0 and mark is not None,
        "mod_err": mod_err.group(1) if mod_err else None,
        "defined": bool(mark and mark.get("defined")),
        "ret": bool(mark and mark.get("ret")),
        "err": mark.get("err") if mark else None,
        "stderr_tail": err[-300:], "dt_s": round(time.time() - t0, 2),
    }


def synth_reward(code, entry):
    """Map a candidate to its tier reward (see module docstring)."""
    if not code or not code.strip():
        return 0.0, {"tier": "no_code"}
    g = run_synth_grade(code, entry)
    if not g["ran"]:
        return 0.1, {"tier": "not_runnable", "mod_err": g["mod_err"],
                     "stderr_tail": g.get("stderr_tail", "")}
    if not g["defined"]:
        return 0.4, {"tier": "entry_missing"}
    if not g["ret"]:
        return 0.6, {"tier": "entry_fails", "err": g["err"]}
    hits = legacy_api_hits(code)
    if hits:
        return 0.8, {"tier": "legacy_api", "hits": hits[:6]}
    return 1.0, {"tier": "modern_pass", "type": g.get("type")}


# --- ORM ------------------------------------------------------------------- #
try:
    from swift.rewards.orm import ORM  # noqa: E402
except ImportError:
    ORM = object


def _build_index(corpus_path):
    idx = {}
    with open(corpus_path) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("synthetic") is not True or \
                    r.get("reference_verified") is not True:
                raise ValueError(
                    f"non-synthetic/unverified corpus row (leak): {r.get('id')}")
            user = None
            for m in r.get("messages") or []:
                if m.get("role") == "user":
                    user = m.get("content")
            if user and user not in idx:
                idx[user] = {
                    "id": r.get("id"),
                    "entry": entry_from_prompt(user),
                    "reference": extract_candidate_code(
                        next((m["content"] for m in reversed(r["messages"])
                              if m.get("role") == "assistant"), "")),
                }
    return idx


class SynthRunORM(ORM):
    def __init__(self, args=None, **kwargs):
        if ORM is not object:
            super().__init__(args, **kwargs)
        self._idx = None
        self._diag = False

    def _index(self):
        if self._idx is None:
            self._idx = _build_index(
                os.environ.get("SYNTH_CORPUS_PATH", DEFAULT_CORPUS))
        return self._idx

    def __call__(self, completions, **kwargs):
        messages = kwargs.get("messages") or []
        rewards, tiers = [], []
        for i, text in enumerate(completions):
            prompt = None
            if i < len(messages):
                for msg in reversed(messages[i] or []):
                    if msg.get("role") == "user":
                        prompt = msg["content"]
                        break
            task = self._index().get(prompt) if prompt else None
            if task is None:
                rewards.append(0.0)
                tiers.append({"tier": "prompt_unmatched"})
                continue
            rw, info = synth_reward(extract_candidate_code(text), task["entry"])
            rewards.append(float(rw))
            tiers.append(dict(info, id=task["id"]))
        if not self._diag:
            from collections import Counter
            hist = Counter(round(r, 2) for r in rewards)
            print(f"[SynthRunORM] first call: n={len(rewards)} "
                  f"hist={dict(sorted(hist.items()))}", flush=True)
            self._diag = True
        return rewards


def register(orms_dict, name="synthrun"):
    if name not in orms_dict:
        orms_dict[name] = SynthRunORM
    return orms_dict


if __name__ == "__main__":
    # Self-test: pure-AST unit checks always run; execution tiers need the
    # grade interpreter (skipped with a clear reason if unavailable).
    ok = 0
    assert legacy_api_hits("from qiskit.opflow import X") == \
        ["from:qiskit.opflow"]
    assert legacy_api_hits("from qiskit import QuantumCircuit, transpile") == []
    assert legacy_api_hits("b = backend.bind_parameters(x)") == \
        ["call:bind_parameters"]
    assert legacy_api_hits("from qiskit import execute, Aer\nx = execute(c, b)"
                           ) == ["call:execute", "from:qiskit.Aer",
                                 "from:qiskit.execute"]
    assert entry_from_prompt("Write `build()` returning a circuit.") == "build"
    assert entry_from_prompt("no marker") is None
    assert extract_candidate_code("```python\ndef build():\n    pass\n```"
                                  ).startswith("def build")
    ok += 1
    gp = _grade_py()
    try:
        subprocess.run([gp, "-c", "import qiskit"], capture_output=True,
                       timeout=60, check=True)
        have_qiskit = True
    except Exception as e:  # noqa: BLE001
        print(f"SYNTH_RUN_ORM_SELFTEST grade-env check failed "
              f"({gp}: {type(e).__name__}); execution tiers SKIPPED")
        print(f"SYNTH_RUN_ORM_SELFTEST_OK ast_checks={ok} exec_tiers=skipped")
        sys.exit(0)
    idx = _build_index(os.environ.get("SYNTH_CORPUS_PATH", DEFAULT_CORPUS))
    tasks = list(idx.values())[:2]
    for t in tasks:
        r1 = synth_reward(t["reference"], t["entry"])
        assert r1[0] == 1.0, (t["id"], r1)
        r2 = synth_reward("", t["entry"])
        assert r2[0] == 0.0, (t["id"], r2)
        r3 = synth_reward("def %s():\n    raise ValueError('x')" % t["entry"],
                          t["entry"])
        assert r3[0] == 0.6, (t["id"], r3)
        r4 = synth_reward("print('hi')", t["entry"])
        assert r4[0] == 0.4, (t["id"], r4)
    print(f"SYNTH_RUN_ORM_SELFTEST_OK ast_checks={ok} "
          f"exec_tasks={len(tasks)} (ref=1.0 empty=0.0 raise=0.6 nodef=0.4)")
