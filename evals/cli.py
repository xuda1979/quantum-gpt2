"""Command-line front end for the unified evaluation harness.

Examples (all work without the ASI box for the stub backend):

  # offline pipeline self-test: canonical code must score 100%, template 0%
  python3 -m evals --benchmark ibm12 --stub reference
  python3 -m evals --benchmark ibm12 --stub template
  python3 -m evals --benchmark qhe139 --style hard_instruction --stub reference

  # base model, greedy, full 139 in both styles
  python3 -m evals --benchmark qhe139 --style qhe_completion \
      --model /root/work/filestorage/Qwen2.5-14B \
      --out results/eval_base_qhe.json

  # adapter on the held-out split only, resumable
  python3 -m evals --benchmark qhe139 --style hard_instruction --split heldout \
      --model /root/work/filestorage/Qwen2.5-14B --adapter CKPT \
      --out results/eval_ckpt_hard_heldout.json

  # OpenAI endpoint (remote ASI server / local_openai_server)
  python3 -m evals --benchmark qhe139 --style hard_instruction \
      --endpoint http://127.0.0.1:8791 --model local --out results/ep.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evals.benchmarks import get_benchmark, list_benchmarks
from evals.backends import make_backend
from evals.harness import run_eval
from evals.supplement import make_supplementer

STYLES_HELP = "qhe139 prompt style (qhe_completion|hard_instruction)"


def build_stub_map(benchmark):
    """Map each task's user prompt -> {reference, template} code for the stub."""
    m = {}
    for task in benchmark.rows():
        user = next((x["content"] for x in benchmark.messages(task)
                     if x["role"] == "user"), None)
        if user is None:
            continue
        m[user] = {
            "reference": benchmark.stub_code(task, "reference"),
            "template": benchmark.stub_code(task, "template"),
        }
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evals", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=list_benchmarks())
    # split / slicing
    ap.add_argument("--style", default="hard_instruction", help=STYLES_HELP)
    ap.add_argument("--split", default="all", choices=["all", "train", "heldout"])
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-count", type=int, default=0, help="0 = all remaining")
    ap.add_argument("--ids", default="", help="comma-separated task ids to keep")
    # backend selection
    ap.add_argument("--stub", choices=["reference", "template"],
                    help="offline deterministic backend (no model)")
    ap.add_argument("--model", help="HF model path or endpoint model name")
    ap.add_argument("--adapter", default="", help="PEFT/LoRA checkpoint dir ('' = base)")
    ap.add_argument("--endpoint", help="OpenAI-compatible base URL")
    ap.add_argument("--device", default=None, help="npu:0|cuda:0|mps|cpu (auto if unset)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy; >0 samples (pass@k / diversity)")
    ap.add_argument("--top-p", type=float, default=1.0)
    # output / execution
    ap.add_argument("--out", default=None, help="result JSON path (enables resume)")
    ap.add_argument("--timeout", type=float, default=None, help="per-task grade timeout")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing journal")
    ap.add_argument("--quiet", action="store_true")
    # optional RAG overlay: prepend a websearch-derived knowledge paragraph
    ap.add_argument("--ws-supplement", action="store_true",
                    help="prepend a websearch knowledge paragraph per problem")
    ap.add_argument("--ws-max-words", type=int, default=160)
    ap.add_argument("--ws-cache", default="results/ws_cache",
                    help="on-disk cache dir for generated paragraphs")
    a = ap.parse_args(argv)

    rows_kwargs = {"task_start": a.task_start, "task_count": a.task_count}
    if a.ids:
        rows_kwargs["ids"] = [s.strip() for s in a.ids.split(",") if s.strip()]

    bkwargs = {}
    if a.benchmark == "qhe139":
        bkwargs = {"style": a.style, "split": a.split}
    benchmark = get_benchmark(a.benchmark, **bkwargs)

    if a.stub:
        prompt_map = build_stub_map(benchmark)
        generate, meta = make_backend("stub", kind_=a.stub, prompt_to_code=prompt_map)
    elif a.endpoint:
        generate, meta = make_backend(
            "openai", endpoint=a.endpoint, model=a.model or "local",
            temperature=a.temperature or 0.8, max_tokens=a.max_new_tokens)
    elif a.model:
        generate, meta = make_backend(
            "hf", model=a.model, adapter=(a.adapter or None), device=a.device,
            max_new_tokens=a.max_new_tokens, temperature=a.temperature,
            top_p=a.top_p, dtype=a.dtype)
    else:
        ap.error("select a backend: --stub {reference,template} | --model PATH | --endpoint URL")

    # The stub backend keys on the exact user prompt, so it must not be
    # rewritten; only apply the overlay to a real model/endpoint.
    if a.ws_supplement and a.stub:
        print("[evals] --ws-supplement ignored for --stub (control backend)",
              file=sys.stderr)
        a.ws_supplement = False

    if a.ws_supplement:
        inject = make_supplementer(max_words=a.ws_max_words,
                                   enabled=True, cache_dir=a.ws_cache)
        base_generate = generate

        def generate(messages):  # noqa: F811 - intentionally wrap the backend
            return base_generate(inject(messages))
        meta = {**meta, "ws_supplement": {"max_words": a.ws_max_words,
                                          "cache": a.ws_cache}}

    result = run_eval(benchmark, generate, out=a.out, timeout=a.timeout,
                      resume=not a.no_resume, meta=meta, verbose=not a.quiet,
                      rows_kwargs=rows_kwargs)
    return 0 if result["rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
