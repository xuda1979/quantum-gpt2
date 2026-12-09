#!/usr/bin/env bash
# =============================================================================
# SAPO GRPO training — quantum-gpt2 IBM-quantum 12-problem benchmark on ASI1
# (Qwen3.8-27B base, 8x Ascend 910B2). 纯 ms-swift 配置 (无 ms-swift 代码修改)。
#
# Reward = THE benchmark grader via --external_plugins (NOT a bare --reward_funcs
# string): v4.6.1 resolves strings only through the orms registry (else
# ValueError); the plugin registers orms['ibm_quantum'] = IBMQuantumGrader at
# import. Verified against the ms-swift 4.6.1 wheel source (grpo_trainer
# _prepare_rewards, grpo_algorithm compute_rewards_per_func: completions FIRST
# positional, prompts from kwargs['messages'][i][-1]['content']).
#
# Memory-safety batching = sibling-validated on ASI3 2026-08-30/31
# (num_generations 4, generation_batch_size 12, max_completion_length 512).
# Hyperparams (lora_r/alpha/dropout/lr/beta) = config.json SAPO block.
# NOTE: config.json beta=0.1 (KL) vs sibling sapo_qwen_grpo_asi1.sh beta=0.0 —
# first run keeps config.json; if SAPO collapses to base, try beta=0.0.
#
# Launch (run on the box, after /health ready=true):
#   bash train/sapo_ibm12_qwen_asi1.sh
# Then grade: rollout/grade_rollout.py --endpoint http://127.0.0.1:20646 --model <adapter>
# Promote only if SAPO > BASE (warm SFT excluded per contract).
# =============================================================================

# ---- 模型 & 数据 (adjust paths to the box layout) ----
export MODEL_DIR="${MODEL_DIR:-/root/software/quantum-gpt-new/models/Qwen3.8-27B}"
export REPO_DIR="${REPO_DIR:-/root/software/quantum-gpt2}"
export DATASET="${DATASET:-$REPO_DIR/train/asi12_sapo_train.jsonl}"
export VAL_DATASET="${VAL_DATASET:-$REPO_DIR/train/asi12_sapo_val.jsonl}"
export REWARD_PLUGIN="${REWARD_PLUGIN:-$REPO_DIR/train/sapo_reward_plugin.py}"
export OUT_DIR="${OUT_DIR:-$REPO_DIR/train/outputs/sapo_ibm12_$(date +%Y%m%dT%H%M%S)}"

# ---- 全部 8 NPU ----
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

SWIFT_ARGS=(
  --rlhf_type grpo
  --model "$MODEL_DIR"
  --dataset "$DATASET"
  --val_dataset "$VAL_DATASET"
  --torch_dtype bfloat16

  # SAPO soft sigmoid gate (ms-swift >= 4.5 原生支持)
  --loss_type sapo
  --tau_pos 1.0
  --tau_neg 1.05

  # GRPO 组采样 (sibling ASI3 memory-safe values; 27B ~54GB weights on 64GB HBM)
  --num_generations 4
  --num_iterations 1
  --generation_batch_size 12       # 须被 num_generations 整除 (12/4=3)
  --beta 0.1
  --importance_sampling_level token
  --temperature 1.0

  # Reward = benchmark grader (external plugin). Grader-only first run for a
  # clean SAPO-vs-BASE signal. If policy degenerates (all-zero rewards /
  # repetition), add guardrails:
  #   --reward_funcs ibm_quantum format repetition soft_overlong
  #   --reward_weights 1.0 0.2 0.2
  --external_plugins "$REWARD_PLUGIN"
  --reward_funcs ibm_quantum
  --reward_weights 1.0

  # LoRA (config.json SAPO block)
  --lora_rank 16
  --lora_alpha 32
  --lora_dropout 0.05
  --target_modules all-linear

  # 批量/长度 (ASI3 实测通过的内存安全值)
  --per_device_train_batch_size 4
  --per_device_eval_batch_size 2
  --num_generations_eval 2
  --gradient_accumulation_steps 4
  --max_length 4096
  --max_completion_length 512
  --soft_cache_length 384
  --soft_max_length 1024

  # 优化 (config.json SAPO block)
  --learning_rate 1e-5
  --num_train_epochs 1
  --warmup_steps 20
  --weight_decay 0.0
  --max_grad_norm 0.2
  --save_steps 50
  --save_total_limit 5
  --logging_steps 1
  --log_completions true
  --report_to none
  --output_dir "$OUT_DIR"
  --seed 42
  --dataloader_num_workers 4

  # NPU: sibling validated — disable fused NPU patch on 910B2 + Qwen3_5 arch
  --enable_npu_model_patch false
)

echo "OUT_DIR=$OUT_DIR"
echo "DATASET=$DATASET"
echo "REWARD_PLUGIN=$REWARD_PLUGIN"
# Invocation form: flags-only, matching sibling-proven launch_sapo_asi{1,2,3}.sh
# (ms-swift rlhf CLI contract has no leading positional path; the old
# `swift rlhf "$REPO_DIR" ...` would bind the repo dir to an unknown arg).
exec swift rlhf "${SWIFT_ARGS[@]}"
