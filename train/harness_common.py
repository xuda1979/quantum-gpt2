#!/usr/bin/env python3
"""Shared plumbing for the ASI4 SFT / SAPO launch harnesses.

Both harnesses (harness_sft.py, harness_sapo.py) are *thin, fail-fast* wrappers
around ms-swift's in-process entry points (sft_main / rlhf_main). This module
holds everything they share so the launchers stay small and identical in
behavior:

  * path / interpreter preflight (fail fast, actionable errors)
  * LoRA flag block (single source of truth: r16 / alpha32 / dropout0.05)
  * post-run verification of a *completed* job: finite loss & grad_norm,
    checkpoint actually written, adapter weights actually changed
  * a tiny JSON result contract printed on the last line so a supervising
    shell can grep one line and know PASS/FAIL

Design rules (why it looks like this):
  - Never import torch/swift at module import time; preflight runs first so a
    bare host (e.g. the Mac) can at least run --help and arg validation.
  - Never shell out to `swift` CLI: that re-execs a subprocess and loses the
    in-process registered custom ORM (the reason train/sapo_smoke_14b.py
    bypasses the CLI). We call *_main(args) in-process.
  - Every check raises HarnessError with a single actionable sentence.
"""
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)


class HarnessError(RuntimeError):
    """One-line, actionable preflight/verification failure."""


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def log(msg):
    print(f"[harness] {msg}", flush=True)


def emit_result(ok, harness, **fields):
    """Print the single-line machine-readable contract the supervisor greps."""
    payload = {"ok": bool(ok), "harness": harness}
    payload.update(fields)
    line = "HARNESS_RESULT " + json.dumps(payload, sort_keys=True)
    print(line, flush=True)
    return payload


# --------------------------------------------------------------------------- #
# preflight
# --------------------------------------------------------------------------- #
def require_dir(path, desc):
    if not path or not os.path.isdir(path):
        raise HarnessError(f"{desc} missing: {path!r} is not a directory")
    return path


def require_file(path, desc, min_bytes=1):
    if not path or not os.path.isfile(path):
        raise HarnessError(f"{desc} missing: {path!r} is not a file")
    sz = os.path.getsize(path)
    if sz < min_bytes:
        raise HarnessError(f"{desc} is empty/truncated: {path!r} ({sz} bytes)")
    return path


def check_model_dir(model_dir):
    """A usable HF checkpoint: config.json + a *.safetensors weight shard."""
    require_dir(model_dir, "base model dir")
    require_file(os.path.join(model_dir, "config.json"), "model config.json")
    shards = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not shards:
        raise HarnessError(
            f"base model dir has no *.safetensors weights: {model_dir!r}")
    tok = [p for p in ("tokenizer.json", "tokenizer_config.json",
                       "vocab.json", "merges.txt")
           if os.path.isfile(os.path.join(model_dir, p))]
    if not tok:
        raise HarnessError(
            f"base model dir has no tokenizer files: {model_dir!r}")
    return {"model_dir": model_dir, "weight_shards": len(shards),
            "tokenizer_files": len(tok)}


def check_grade_interpreter(py, need_ibm_runtime=False):
    """Verify the SEPARATE qiskit interpreter used to grade rollouts imports the
    deps the reward path needs. The swift/torch venv typically lacks
    qiskit_ibm_runtime; grading there silently collapses every reward to 0.1.
    Fail fast instead."""
    require_file(py, "grade interpreter", min_bytes=0)
    mods = ["qiskit", "qiskit_aer", "numpy"]
    if need_ibm_runtime:
        mods += ["qiskit_ibm_runtime"]
    code = (
        "import importlib, json\n"
        "out={}\n"
        f"for m in {mods!r}:\n"
        "    try:\n"
        "        mod=importlib.import_module(m); out[m]=getattr(mod,'__version__','?')\n"
        "    except Exception as e:\n"
        "        out[m]='ERR:'+type(e).__name__+':'+str(e)[:80]\n"
        "print(json.dumps(out))\n"
    )
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HarnessError(f"grade interpreter not runnable: {py!r} ({e})")
    if r.returncode != 0:
        raise HarnessError(
            f"grade interpreter import probe failed (rc={r.returncode}): "
            f"{(r.stderr or '').strip()[-200:]}")
    info = json.loads(r.stdout.strip().splitlines()[-1])
    bad = {m: v for m, v in info.items() if isinstance(v, str) and v.startswith("ERR")}
    if bad:
        raise HarnessError(f"grade interpreter missing deps {bad} at {py!r}")
    return info


def check_torch_npu():
    """Confirm the expected Ascend stack is live *if* ASCEND_TOOLKIT_HOME is
    set. Returns a status dict; does not raise when the host is CPU-only so the
    harness can still be exercised off-box."""
    if "ASCEND_TOOLKIT_HOME" not in os.environ:
        return {"ascend": False, "reason": "ASCEND_TOOLKIT_HOME unset"}
    import torch_npu  # noqa: F401
    import torch
    if not torch.npu.is_available():
        raise HarnessError("ASCEND_TOOLKIT_HOME set but torch.npu not available")
    return {"ascend": True, "npu_count": torch.npu.device_count()}


# --------------------------------------------------------------------------- #
# shared flag block
# --------------------------------------------------------------------------- #
def lora_flags():
    """The single LoRA config used across every compliant run."""
    return [
        "--tuner_type", "lora",
        "--target_modules", "all-linear",
        "--lora_rank", "16",
        "--lora_alpha", "32",
        "--lora_dropout", "0.05",
    ]


def common_train_flags():
    return [
        "--torch_dtype", "bfloat16",
        "--per_device_train_batch_size", "1",
        "--gradient_accumulation_steps", "1",
        "--gradient_checkpointing", "true",
        "--logging_steps", "1",
        "--eval_strategy", "no",
        "--dataloader_num_workers", "1",
        "--dataset_num_proc", "1",
        "--report_to", "none",
    ]


# --------------------------------------------------------------------------- #
# post-run verification
# --------------------------------------------------------------------------- #
def _read_trainer_state_log(log_dir):
    """Return list of log_history dicts from the newest trainer_state.json."""
    states = glob.glob(os.path.join(log_dir, "checkpoint-*", "trainer_state.json"))
    if not states:
        root = os.path.join(log_dir, "trainer_state.json")
        states = [root] if os.path.isfile(root) else []
    if not states:
        return []
    newest = max(states, key=os.path.getmtime)
    try:
        with open(newest) as f:
            return json.load(f).get("log_history", []) or []
    except (OSError, ValueError):
        return []


def verify_finite(loss_history):
    """Assert every recorded loss AND grad_norm is a finite number.

    A non-finite loss/grad is the canonical 'silent training bug'; we treat its
    presence as a hard failure so a green harness means the optimization math
    is healthy."""
    losses = [e["loss"] for e in loss_history if "loss" in e]
    grads = [e["grad_norm"] for e in loss_history
             if "grad_norm" in e and e["grad_norm"] is not None]
    if not losses:
        raise HarnessError(
            "no loss recorded in trainer_state (training produced no steps?)")
    if len(losses) < 1:
        raise HarnessError("loss history empty")
    nonfinite = [x for x in losses if not (isinstance(x, (int, float))
                                           and math.isfinite(x))]
    if nonfinite:
        raise HarnessError(f"non-finite loss detected: {nonfinite[:5]}")
    nonfinite_g = [x for x in grads if not (isinstance(x, (int, float))
                                            and math.isfinite(x))]
    if nonfinite_g:
        raise HarnessError(f"non-finite grad_norm detected: {nonfinite_g[:5]}")
    return {"steps_logged": len(losses),
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
            "grad_logged": len(grads),
            "grad_max": round(max(grads), 6) if grads else None}


def newest_checkpoint(output_dir):
    ckpts = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if not ckpts:
        raise HarnessError(f"no checkpoint-* written under {output_dir!r}")
    return max(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1]))


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(ckpt_dir, prior_adapter_dir=None):
    """Assert the checkpoint holds a real LoRA adapter, and (when we warmed
    from an adapter) that the weights actually CHANGED — i.e. training moved the
    parameters rather than silently freezing them."""
    shard = os.path.join(ckpt_dir, "adapter_model.safetensors")
    if not os.path.isfile(shard):
        # some ms-swift builds name it .bin
        alt = os.path.join(ckpt_dir, "adapter_model.bin")
        if os.path.isfile(alt):
            shard = alt
        else:
            raise HarnessError(f"checkpoint has no adapter weights: {ckpt_dir!r}")
    size = os.path.getsize(shard)
    if size < 1024:
        raise HarnessError(f"adapter weights look truncated ({size} bytes): {shard!r}")
    info = {"checkpoint": ckpt_dir, "adapter_bytes": size,
            "adapter_sha256": _sha256_file(shard)[:16]}
    if prior_adapter_dir:
        prior = os.path.join(prior_adapter_dir, "adapter_model.safetensors")
        if os.path.isfile(prior):
            info["warm_sha256"] = _sha256_file(prior)[:16]
            if info["warm_sha256"] == info["adapter_sha256"]:
                raise HarnessError(
                    "adapter weights identical to warm-start after training "
                    "(parameters did NOT update)")
            info["params_changed"] = True
    return info


def finalize(output_dir, prior_adapter_dir=None):
    """Post-run gate shared by both harnesses. Raises on any health failure,
    else returns a summary dict suitable for the HARNESS_RESULT line."""
    loss_history = _read_trainer_state_log(output_dir)
    fin = verify_finite(loss_history)
    ckpt = newest_checkpoint(output_dir)
    ck = verify_checkpoint(ckpt, prior_adapter_dir=prior_adapter_dir)
    summary = {"finite": fin}
    summary.update(ck)
    return summary
