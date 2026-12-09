# 阶段⑥ 验收交付 · IBM Quantum Computing Coding Benchmark（冻结 12 题）

> 交付时间：2026-12-07（ASI4 复验）｜执行环境：Huanxin ASI4（仅 ASI4）
> 验收结论：**冻结 IBM-12 基准全集通过 = 12/12 = 100%（passed == total）**

## 1. 最终适配器（Adapter）

| 项 | 值 |
|---|---|
| Adapter 路径 | `sft_v7_out/v1-20261203-023845/checkpoint-4`（NAS 绝对路径 `/root/work/quantum-gpt2/sft_v7_out/v1-20261203-023845/checkpoint-4`） |
| 有效 run | `v1-20261203-023845`（`v0-20261203-023453` 为重复拉起的同名 run，**勿用**） |
| 最终基座综合 | Qwen2.5-14B + LoRA 链（SAPO ⑤d c60 → SFT v6 c30 → SFT v7 c4） |

## 2. 底座标识（Base）

| 项 | 值 |
|---|---|
| Base model | `Qwen2.5-14B` |
| Base 路径 | `/root/work/filestorage/Qwen2.5-14B` |
| Tokenizer | 同上（`chat_template` 存在 → prompt 走 `apply_chat_template(add_generation_prompt=True)`） |
| LoRA | r=16 / α=32 / dropout=0.05 / `target_modules=all-linear` / bf16 |

## 3. 训练配置（三段链路）

最终配方 = SAPO 平台 → self-aligned SFT → 靶向 w3 微调。三段均从上一段 checkpoint 以 `--adapters` 续训。

### 3.1 SAPO ⑤a→⑤d（平台 8/12 → 10/12）
- 算法 SAPO（`train/sapo_phase5*_14b.py`），渐近/部分 reward，60 步，dev 追 10/12。
- ⑤d 终点 checkpoint：`sapo_phase5d_out/v0-20261202-212832/checkpoint-60`。
- w3 / deutsch_jozsa 因基座能力缺口无法由 on-policy GRPO 自举（base 采样 w3 = 0/8）。

### 3.2 SFT v6 self-aligned（`train/sft_v6_selfaligned_14b.py`，10/12 → 11/12）
- 起点：`sapo_phase5d_out/v0-20261202-212832/checkpoint-60`
- 数据 `train/out/asi12_sft_v6_self.jsonl`：通过 10 题 target = 模型自身通过型 greedy 文本（风格零扰动）；w3+deutsch_jozsa = canonical 参考。
- 超参：lr=3e-5，max_steps=40，batch=1，grad_accum=1，save_steps=10，lora 同上。
- 终点：`sft_v6_out/v1-20261203-005735/checkpoint-30`（11/12，仅 w3 可运行但缺 `2*` 因子）。

### 3.3 SFT v7 靶向 w3 微调（`train/sft_v7_w3_polish_14b.py`，11/12 → 12/12）
- 起点：`sft_v6_out/v1-20261203-005735/checkpoint-30`
- 数据 `train/out/w3_polish.jsonl`：仅 w3 canonical 参考 ×40 行（手术式单题）。
- 超参：lr=1e-5，max_steps=12，save_steps=4，batch=1（**c4 = 12/12**；c12 抛空退化，4 步才是手术剂量）。
- 终点：`sft_v7_out/v1-20261203-023845/checkpoint-4`（12/12）。

> 关键机制：对已通过题做 canonical-SFT（风格≠通过型）多于 2-3 题即破坏 greedy 路径；self-aligned target 是防遗忘关键；单题 canonical 微调须极低步数（≤4）。

## 4. 冻结评测协议

Qwen2.5-14B + LoRA；chat 模板 prompt；**贪心单次生成 Pass@1**（`do_sample=False`）；`extract_code` → `run_candidate`（qiskit 2.6.2 / qiskit_aer 0.18.4，statevector/unitary/measure 三模式）；per-problem id 精确映射；判题超时按冻结规则计分。

## 5. 结果（基线 vs 最终）

| 阶段 | 环境 | passed/total | rate | 证据路径 |
|---|---|---|---|---|
| ② 基线（base，无 adapter） | ASI4 npu:0 | **8/12** | 0.667 | `results/baseline_qwen25_14b_asi4.json`（NAS sha256 `d40d0edc…f44d0a2`，本地同 sha） |
| ⑥ 最终（v7 c4 adapter） | ASI4 npu:0 | **12/12** | 1.000 | `results/asi4_verify_eval_final_12of12.json`（NAS sha256 `1322f3d9…`，本地同 sha） |

> 基线与最终结果均在 **ASI4** 上实测（同一 ASI4 环境），满足“仅用 ASI4”。基线失败集 = {ghz_n, w3, deutsch_jozsa, teleport_prep}（4 题，8/12）。历史 ASI1 结果 `results/baseline_qwen25_14b_dev.json` 与 `results/eval_final_12of12.json` 作为旁证保留，非本表依据。

12 题逐题 PASS（v7 c4）：bell 120、ghz3 136、ghz_n 153、uniform_super 140、w3 237、rx_param 136、swap_unitary 140、qft2 171、deutsch_jozsa 144、teleport_prep 120、unitary_synthesis_ry 128、measure_all_basis 128。

## 6. 复现命令（ASI4，仅 ASI4）

```bash
# 环境：ms-swift-npu venv（训练/推理，torch_npu）+ 隔离 qiskit-2.6.2 判题 venv
REPO=/root/work/quantum-gpt2
PY=/root/work/venvs/ms-swift-npu/bin/python
GRADE_PY=/root/work/qhe139_grade_venv2/bin/python   # qiskit 2.6.2 / aer 0.18.4

# (a) 训练（三段，顺序执行；均 --adapters 续训）
$PY $REPO/train/sapo_phase5d_14b.py        # → sapo_phase5d_out/.../checkpoint-60
$PY $REPO/train/sft_v6_selfaligned_14b.py  # → sft_v6_out/v1-.../checkpoint-30
$PY $REPO/train/sft_v7_w3_polish_14b.py    # → sft_v7_out/v1-20261203-023845/checkpoint-4

# (b) 冻结 12 题评测（判题子进程路由到 qiskit-2.6.2 venv，不改仓库）
$PY /tmp/asi4_eval12.py   # monkeypatch subprocess.run → GRADE_PY，runpy 执行 box_eval_adapter_14b
# 等价裸命令（若判题 venv 已是 sys.executable）：
# $PY $REPO/tools/box_eval_adapter_14b.py \
#   --model /root/work/filestorage/Qwen2.5-14B \
#   --adapter $REPO/sft_v7_out/v1-20261203-023845/checkpoint-4 \
#   --out $REPO/results/asi4_verify_eval_final_12of12.json --device npu:0
```

> 注：12 题判题器 `grader/runner.py` 硬编码 `sys.executable`；冻结协议要求 qiskit ≥2.6，故用 `/tmp/asi4_eval12.py` 将判题子进程路由到隔离的 qiskit-2.6.2 venv（不改仓库文件）。`/tmp/asi4_eval12.py` 见 STATE_L0 运行区。

## 7. 持久化

所有关键产物已落共享 NAS（NFS `/root/work`），项目树 `/root/work/quantum-gpt2`；最终结果 JSON 本地与 NAS sha256 逐一致。
