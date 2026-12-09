"""Rollout -> grade pipeline for the IBM-quantum-coding benchmark.

For each problem:
  1. build the prompt the model sees (spec prompt + starter template)
  2. ask a model for `build()`  (OpenAI-style endpoint, or a local callable)
  3. extract the code block
  4. grade it with grader.runner.run_candidate
  5. record pass/fail per problem

The model is abstracted behind `complete(prompt) -> str` so the exact same
grading path is exercised by:
  - a remote ASI endpoint (openai chat-completions)
  - a local HF/PEFT-served model
  - a deterministic stub (to prove the pipeline end-to-end offline)

CLI:
  python3 -m rollout.grade_rollout --stub reference   # expect 100%
  python3 -m rollout.grade_rollout --stub template     # expect 0%
  python3 -m rollout.grade_rollout --endpoint URL --model NAME
"""
import argparse
import json
import re
import sys

import problems.dataset as D
from grader.runner import run_candidate


PROMPT_SUFFIX = (
    "\n\nReturn ONLY the complete Python module (imports + def build()). "
    "Do not add explanations. The grader will exec() your code and call build()."
)


def make_prompt(prob):
    return prob["prompt"].strip() + "\n\nStarter code:\n```python\n" + prob["template"].strip() + "\n```" + PROMPT_SUFFIX


_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text):
    """Pull the first fenced code block; else return text stripped of fences."""
    m = _FENCE.search(text or "")
    body = m.group(1) if m else (text or "")
    # If model wrapped a whole module, keep it. Drop a trailing ``` if unmatched.
    body = body.replace("```python", "").replace("```", "")
    return body.strip()


# ---- model backends -------------------------------------------------------

def stub_backend(kind):
    def complete(_prompt):
        return None  # signal: use per-problem canned answer
    return complete, kind


def openai_backend(endpoint, model, temperature=0.8, max_tokens=2048, api_key=None):
    import urllib.request

    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    def complete(prompt):
        payload = json.dumps({
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)
        return data["choices"][0]["message"]["content"]

    return complete, None


# ---- driver ---------------------------------------------------------------

def grade(complete, stub_kind=None, timeout=30, verbose=True):
    per = []
    passed = 0
    for prob in D.PROBLEMS:
        if stub_kind == "reference":
            code = prob["reference"]
        elif stub_kind == "template":
            code = prob["template"]
        else:
            code = extract_code(complete(make_prompt(prob)))
        res = run_candidate(code, prob, timeout=timeout)
        ok = bool(res["passed"])
        passed += ok
        per.append({"id": prob["id"], "mode": prob["mode"],
                    "passed": ok, "reason": res.get("reason", "")})
        if verbose:
            mark = "PASS" if ok else "FAIL"
            extra = "" if ok else f"  <- {res.get('reason', '')}"
            print(f"  {prob['id']:<22} {mark}{extra}")
    n = len(D.PROBLEMS)
    rate = passed / n if n else 0.0
    return {"passed": passed, "total": n, "rate": rate, "per_problem": per}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", choices=["reference", "template"], help="offline self-test backend")
    ap.add_argument("--endpoint", help="OpenAI-style base URL or /v1/chat/completions")
    ap.add_argument("--model", default=None, help="model name for the endpoint")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if args.stub:
        complete, kind = stub_backend(args.stub)
        stub_kind = kind
    elif args.endpoint and args.model:
        complete, kind = openai_backend(args.endpoint, args.model,
                                        args.temperature, args.max_tokens)
        stub_kind = None
    else:
        ap.error("provide --stub {reference,template} OR --endpoint URL --model NAME")

    sys.path.insert(0, ".")
    result = grade(complete, stub_kind=stub_kind, timeout=args.timeout)
    print(f"\nPASS RATE: {result['passed']}/{result['total']} "
          f"= {result['rate']*100:.1f}%")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {args.json_out}")
    return 0 if result["rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
