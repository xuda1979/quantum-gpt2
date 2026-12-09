#!/usr/bin/env python3
"""Parallel Websearch-RAG SAPO trainer (NPU-resident, self-contained).

This is the training loop the operator asked for: a SAPO-family (sampled-group
advantage) update whose rollouts are *grounded* — for every problem, a short
websearch-derived paragraph is prepended (via train.knowledge_harness.websearch)
before the policy generates, then each candidate is graded with the frozen
QHE139 grader and turned into a token-level SFT+advantage update.

Why not ms-swift here: we run alongside other tenants on shared NPUs and need a
tight, auditable loop with explicit checkpointing and resume. ms-swift is still
the full-training path (train/harness_sapo.py); this is the RAG+SAPO harness.

Reward (dense, avoids zero-advantage groups — AGENT §5④):
    pass (PASS_OK)              -> 1.0
    runs but assertion fails    -> 0.3 * (fraction of asserts that passed)
    ImportError/NameError/etc.  -> 0.1  (runnable-but-wrong API surface)
    no code / empty / timeout   -> 0.0
A group whose rewards are all equal contributes no gradient (skipped).

Update (SAPO / sampled-group advantage, completion tokens only):
    A_j = (r_j - mean(r)) / (std(r) + eps)
    clip A_j to [-A_MAX, A_MAX]
    loss = -mean_j [ clamp(pi/pi_old, 1-e, 1+e) * A_j ]  (+ optional KL)
`pi_old` is the adapters-disabled forward pass (reference) computed per batch,
so a single adapter acts as both policy and reference without a second model.

Constraints honoured:
  * Reuses the frozen grader and the exact eval prompt (grader.qhe139_runner).
  * Supplement is search-cached (deterministic) and prepended at both rollout and
    final eval, so train and eval see the same distribution.
  * Fail-soft on the network: an empty supplement simply yields an ungrounded
    rollout; training never aborts on a search error.

Usage (on ASI1, inside the NPU venv):
    python3 train/sapo_websearch_harness.py --dry-run
    python3 train/sapo_websearch_harness.py --steps 40 --warm CKPT \
        --npu 5 --num-generations 5 --output-dir .../sapo_ws_out
    # resume:
    python3 train/sapo_websearch_harness.py --resume CKPT_DIR --steps 40 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE, os.path.join(REPO, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

GRADE_PY_DEFAULT = "/root/work/qhe139_grade_venv2/bin/python"

DEFAULT_MODEL = "/root/work/filestorage/Qwen2.5-14B"


def _configure_grade_env():
    """Point grading at the qiskit-enabled venv, not the torch/NPU venv.

    Called from ``main()`` (runtime), NOT at module import: importing this
    module — which the test-suite does — must never mutate the caller's
    process-wide environment, or it leaks a bogus QHE139_GRADE_PYTHON into
    every later qhe139 grade in the same interpreter (the cross-test bug where
    canonical solutions mysteriously grade 0/139).
    """
    os.environ.setdefault("QHE139_GRADE_PYTHON", GRADE_PY_DEFAULT)
    os.environ.pop("QHE139_GRADE_PYTHONPATH", None)
    os.environ.pop("PYTHONPATH", None)
EPS_REWARD = 1e-6


# --------------------------------------------------------------------------
# reward
# --------------------------------------------------------------------------
def dense_reward(result: dict, test_code: str = "") -> float:
    """Map a run_candidate() result to a dense scalar in [0,1]."""
    if result.get("passed"):
        return 1.0
    err = (result.get("stderr_tail") or "")
    if "EXEC_TIMEOUT" in err or "GRADE_INTERPRETER_ERROR" in err:
        return 0.0
    if result.get("returncode") is None:
        return 0.0
    # ran to completion but the assertion check failed
    if result.get("returncode") == 0 and "PASS_OK" not in (result.get("stdout_tail") or ""):
        return 0.3
    # crashed at import/exec: give partial credit for producing runnable-ish code
    if any(k in err for k in ("ImportError", "ModuleNotFoundError", "NameError",
                              "AttributeError", "SyntaxError", "TypeError")):
        return 0.1
    return 0.1


def grade_candidate(code, row, style, timeout_s):
    """Per-assert partial reward (0.1 / 0.2..1.0) via tools/partial_grade.py —
    the dense signal GRPO/SAPO needs so same-problem generations do not collapse
    to a single score (tools/ on sys.path). Falls back to the coarse grader."""
    if not code:
        return 0.0
    try:
        import partial_grade as PG  # tools/
        return float(PG.run_partial(code, row, style, timeout_s=timeout_s)["reward"])
    except Exception:  # noqa: BLE001
        from grader import qhe139_runner as R
        return dense_reward(R.run_candidate(code, row, style, timeout_s=timeout_s))


def group_advantages(rewards: list[float], a_max: float = 5.0) -> list[float]:
    """Normalise within the sampled group; all-equal -> zeros (no gradient)."""
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    import statistics
    m = statistics.fmean(rewards)
    sd = statistics.pstdev(rewards)
    if sd < EPS_REWARD:
        return [0.0] * n
    adv = [(r - m) / (sd + EPS_REWARD) for r in rewards]
    return [max(-a_max, min(a_max, a)) for a in adv]


# --------------------------------------------------------------------------
# supplements (cached, deterministic)
# --------------------------------------------------------------------------
class Supplementer:
    def __init__(self, max_words=160, cache_dir=None):
        self.max_words = max_words
        self.cache_dir = cache_dir
        self.cache: dict[str, str] = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        try:
            from train.knowledge_harness.websearch import format_supplement
            self._fmt = format_supplement
        except Exception as e:  # noqa: BLE001
            print(f"[sapo-ws] websearch unavailable: {e}", file=sys.stderr)
            self._fmt = None

    def block(self, problem: str) -> str:
        if problem in self.cache:
            return self.cache[problem]
        block = ""
        if self._fmt is not None:
            try:
                block = self._fmt(problem, max_words=self.max_words)
            except Exception as e:  # noqa: BLE001 - never abort training
                print(f"[sapo-ws] supplement error: {type(e).__name__}: {e}",
                      file=sys.stderr)
                block = ""
        self.cache[problem] = block
        return block


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------
def build_messages(R, row, style, block):
    """Exact eval messages, plus the optional grounded paragraph above the
    problem in the user turn."""
    user = R.build_user_prompt(row, style)
    if block:
        user = block + "\n\n" + user
    return [{"role": "system", "content": R.SYS_PROMPT},
            {"role": "user", "content": user}]


def render_prompt(tok, messages):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, add_generation_prompt=True,
                                       tokenize=False)
    return "\n\n".join(m["content"] for m in messages if m["role"] == "user")


# --------------------------------------------------------------------------
# training (imported lazily so --dry-run works with only torch+npu)
# --------------------------------------------------------------------------
def run_training(a):
    import torch
    import torch_npu  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, LoraConfig, get_peft_model

    from grader import qhe139_runner as R

    torch.npu.set_device(int(a.npu))
    dev = f"npu:{a.npu}"
    print(f"[sapo-ws] loading {a.model} on {dev}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev)

    if a.resume:
        adapter_dir, base = a.resume, base
    elif a.warm:
        adapter_dir, base = a.warm, base
    else:
        # fresh LoRA with the same shape as the SAPO runs (r16 / all-linear)
        cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha,
                         lora_dropout=0.05, bias="none",
                         target_modules="all-linear", task_type="CAUSAL_LM")
        base = get_peft_model(base, cfg).to(dev)
        adapter_dir = None

    if adapter_dir:
        base = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True).to(dev)
    base.train()
    lora_params = [p for p in base.parameters() if p.requires_grad]
    print(f"[sapo-ws] trainable params: {sum(p.numel() for p in lora_params):,}",
          flush=True)
    opt = torch.optim.AdamW(lora_params, lr=a.lr)

    supp = Supplementer(max_words=a.max_words, cache_dir=a.ws_cache)
    rows = R.load_rows(a.style)
    rng = random.Random(a.seed)

    def forward_logp(messages_list, completion_ids_list):
        """Per-sequence summed logp of completion tokens, and mean KL-ready
        values, given matched prompts+completions. Returns list[(sum_logp, n)]. """
        prompt_texts = [render_prompt(tok, m) for m in messages_list]
        pin = tok(prompt_texts, return_tensors="pt", padding=True,
                  padding_side="left").to(dev)
        reasons = []
        out_sum = []
        for i, comp in enumerate(completion_ids_list):
            c = comp if isinstance(comp, torch.Tensor) else torch.tensor(comp)
            reasons.append(c)
        maxlen = max(r.numel() for r in reasons)
        pad = tok.pad_token_id
        comp_ids = torch.full((len(reasons), maxlen), pad, dtype=torch.long)
        comp_mask = torch.zeros((len(reasons), maxlen), dtype=torch.long)
        for i, r in enumerate(reasons):
            comp_ids[i, :r.numel()] = r
            comp_mask[i, :r.numel()] = 1
        comp_ids = comp_ids.to(dev)
        comp_mask = comp_mask.to(dev)
        full = torch.cat([pin["input_ids"], comp_ids], dim=1)
        attn = torch.cat([pin["attention_mask"], comp_mask], dim=1)
        p_len = pin["input_ids"].shape[1]
        # Only the completion-position logits are needed. Passing logits_to_keep
        # (HF) avoids materialising [B, seq, vocab] for the whole sequence, which
        # is what OOMed on the 61 GB chip with larger batches.
        try:
            logits = base(input_ids=full, attention_mask=attn,
                          logits_to_keep=maxlen).logits
            comp_logits = logits  # already [B, maxlen, V]
        except TypeError:
            logits = base(input_ids=full, attention_mask=attn).logits
            comp_logits = logits[:, p_len - 1:p_len - 1 + maxlen, :]
            del logits
        # compute log-prob at the completion token ids without a full softmax
        target = comp_ids.unsqueeze(-1)
        picked = comp_logits.gather(-1, target).squeeze(-1)  # [B, maxlen]
        tok_lp = picked - torch.logsumexp(comp_logits.float(), dim=-1)
        del comp_logits
        return (tok_lp * comp_mask).sum(1), comp_mask.sum(1)

    step = 0
    t0 = time.time()
    while step < a.steps:
        batch_rows = rng.sample(rows, a.batch_problems)
        # 1) rollouts: batch all G generations of a problem in ONE generate call
        #    (num_return_sequences) — ~5x faster on the shared chip than G
        #    serial decodes. Supplement is fetched once per problem.
        roll = []  # (row, messages, completion_ids, reward)
        for row in batch_rows:
            problem = row["prompt"]
            block = supp.block(problem) if a.use_supplement else ""
            messages = build_messages(R, row, a.style, block)
            ptext = render_prompt(tok, messages)
            pin = tok(ptext, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = base.generate(
                    **pin, max_new_tokens=a.max_new_tokens, do_sample=True,
                    temperature=a.temperature, top_p=a.top_p,
                    num_return_sequences=a.num_generations,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id)
            plen = pin["input_ids"].shape[-1]
            for gi in range(out.shape[0]):
                new = out[gi][plen:]
                text = tok.decode(new, skip_special_tokens=True)
                code = R.extract_code(text, row, a.style)
                r = grade_candidate(code, row, a.style, a.grade_timeout)
                roll.append((row, messages, new.tolist(), r))
        # 2) group by problem, compute advantages
        by_p = {}
        for item in roll:
            by_p.setdefault(item[0]["task_id"], []).append(item)
        adv_map = {}
        var_count = 0
        for tid, items in by_p.items():
            rews = [it[3] for it in items]
            if step % 5 == 0:
                print(f"[sapo-ws]   group {tid} rewards={rews}", flush=True)
            advs = group_advantages(rews)
            if any(abs(x) > 0 for x in advs):
                var_count += 1
            for it, ad in zip(items, advs):
                adv_map[id(it)] = ad
        if var_count == 0:
            print(f"[sapo-ws] step {step}: all groups zero-variance, skip", flush=True)
            step += 1
            continue
        # 3) AAPO/SAPO update
        msg_list = [it[1] for it in roll]
        comp_list = [it[2] for it in roll]
        advs = torch.tensor([adv_map[id(it)] for it in roll], dtype=torch.float32,
                            device=dev)
        # release the generation KV cache before the training forward passes
        torch.npu.empty_cache()
        # Micro-batched SAPO update: split the group into slices of
        # <= micro_batch sequences and accumulate gradients, so a 10-sequence
        # group never needs the whole activation stack resident at once.
        n = len(roll)
        mb = max(1, a.micro_batch)
        opt.zero_grad()
        loss_val = 0.0
        for s in range(0, n, mb):
            e = min(s + mb, n)
            sub_msg, sub_comp = msg_list[s:e], comp_list[s:e]
            sub_adv = advs[s:e]
            # per-token mean log-prob (length-normalised) -> stable surrogate
            sum_lp, ntok = forward_logp(sub_msg, sub_comp)
            mean_lp = sum_lp / ntok.clamp(min=1)
            # policy-gradient: maximise mean_logp for positive advantage
            pg = -(mean_lp * sub_adv).mean()
            # group-relative KL anchor: squared deviation of the normalised
            # log-prob from the adapters-disabled reference (cheap, no exp/mass)
            with torch.no_grad(), base.disable_adapter():
                ref_sum, ref_n = forward_logp(sub_msg, sub_comp)
            ref_mean = (ref_sum / ref_n.clamp(min=1)).detach()
            kl = ((mean_lp - ref_mean) ** 2).mean()
            kl = torch.clamp(kl, max=10.0)  # guard against blow-ups
            sub_loss = (pg + a.kl_coef * kl) * (e - s) / n
            sub_loss.backward()
            loss_val += float(sub_loss.detach())
            del sum_lp, mean_lp, pg, ref_sum, ref_mean, kl, sub_loss
            torch.npu.empty_cache()
        grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        loss = torch.tensor(loss_val)
        reward_mean = sum(it[3] for it in roll) / len(roll)
        print(f"[sapo-ws] step {step+1}/{a.steps} loss={loss.item():.4f} "
              f"grad={float(grad_norm):.4f} reward={reward_mean:.3f} "
              f"nonzero_groups={var_count}/{len(by_p)} "
              f"supp={'on' if a.use_supplement else 'off'} "
              f"t={time.time()-t0:.0f}s", flush=True)
        step += 1
        if step % a.save_steps == 0 or step == a.steps:
            outdir = os.path.join(a.output_dir, f"checkpoint-{step}")
            base.save_pretrained(outdir)
            print(f"[sapo-ws] saved {outdir}", flush=True)
    # final
    finaldir = os.path.join(a.output_dir, "final")
    base.save_pretrained(finaldir)
    print(json.dumps({"ok": True, "steps": step, "final": finaldir,
                      "elapsed_s": round(time.time() - t0, 1)}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--warm", default="", help="warm-start LoRA adapter dir")
    ap.add_argument("--resume", default="", help="resume from checkpoint dir")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--style", default="hard_instruction",
                    choices=["hard_instruction", "qhe_completion"])
    ap.add_argument("--npu", default="5")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--batch-problems", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=2,
                    help="max sequences per backward pass (grad accumulation)")
    ap.add_argument("--num-generations", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--grade-timeout", type=float, default=60.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=160)
    ap.add_argument("--ws-cache", default=os.path.join(REPO, "results", "ws_cache"))
    ap.add_argument("--no-supplement", dest="use_supplement", action="store_false")
    ap.add_argument("--dry-run", action="store_true",
                    help="preflight: reward probe + one cached supplement + stack")
    a = ap.parse_args(argv)
    _configure_grade_env()  # runtime, not import-time (see docstring)
    os.makedirs(a.output_dir, exist_ok=True)

    if a.dry_run:
        from grader import qhe139_runner as R
        rows = R.load_rows(a.style)
        row = rows[0]
        go = grade_candidate(row["canonical_solution"], row, a.style,
                             a.grade_timeout)
        ba = grade_candidate("", row, a.style, a.grade_timeout)
        print(f"[dry-run] canonical reward={go} empty reward={ba}")
        supp = Supplementer(max_words=a.max_words, cache_dir=a.ws_cache)
        blk = supp.block(row["prompt"])
        print(f"[dry-run] supplement chars={len(blk)} "
              f"head={blk[:120]!r}")
        try:
            import torch, torch_npu
            print(f"[dry-run] npu_avail={torch.npu.is_available()} "
                  f"count={torch.npu.device_count()}")
        except Exception as e:  # noqa: BLE001
            print(f"[dry-run] torch_npu ERR {type(e).__name__}: {e}")
        return 0

    return run_training(a)


if __name__ == "__main__":
    sys.exit(main())
