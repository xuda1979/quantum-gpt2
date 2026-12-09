# logs/archive_L2 — quantum-gpt2 归档（L0 的证据级补充；§3）

> 按 AGENT_INSTRUCTIONS §3：阶段结束后追加关键命令、配置/数据版本、产物路径和结论。恢复时优先读 L0（STATE_L0.md）。

## 2026-12-08 · corpus-only 低剂量 c40 FULL-139 双风格定分归档（ASI4 / NAS）

### 产物（NAS `/root/work/quantum-gpt2/results/`，2026-12-07 19:59 落盘）
| 文件 | bytes | sha256（前16） | 内容 |
|---|---|---|---|
| `eval_corpuslowdose_c40_qhe.json` | 308,285 | `e1012b0bfffa7254` | qhe 风格：passed=51/139 rate=0.3669（139 行 per_task：task_id/passed/gen_text/code_text/gen_chars/code_chars/entry_point/stderr_tail） |
| `eval_corpuslowdose_c40_hard.json` | 304,856 | `4c57c7425e6be1bb` | hard 风格：passed=24/139 rate=0.1727（同结构） |

JSON 头（两文件一致）：model=`/root/work/filestorage/Qwen2.5-14B`，adapter=`/root/work/quantum-gpt2/sft_qhe_corpus_lowdose_out/v0-20261207-153928/checkpoint-40`，device=npu:0，stub=`qwen25-14b-adapter-greedy-chat-qhe139`。

### 关键验证命令（ASI1 上执行，2026-12-08）
```bash
# 重组装（/tmp 分片）与 NAS canonical 比对 → CANON_MATCH ×2
sha256sum /root/work/quantum-gpt2/results/eval_corpuslowdose_c40_{qhe,hard}.json
python3 - <<'EOF'   # 增益差分 vs baseline（NAS 同目录 baseline_qwen25_14b_qhe139_{qhe,hard}.json）
import json
R='/root/work/quantum-gpt2/results/'
def ids(f): return {int(x['task_id'].split('/')[-1]) for x in json.load(open(R+f))['per_task'] if x['passed']}
print('qhe GAINED', sorted(ids('eval_corpuslowdose_c40_qhe.json')-ids('baseline_qwen25_14b_qhe139_qhe.json')))
EOF
# → qhe GAINED {2,78,81,93,126,130,139,140,147} LOST {6,25,62,117}
# → hard GAINED {12,13,70,73,106,126,143} LOST {36,59,99,114}
```

### 错误分类（stderr_tail 关键词法，可复现；JSON 无显式类别字段）
qhe 88 失败 = import_other 42 / assert_semantic 19 / syntax 1 / drift 26；hard 115 失败 = drift 71 / assert_semantic 19 / syntax 13 / import_other 12。

### ASI4 守护进程 bootstrap（本次会话实测配方，跨会话关键）
```bash
QG=/Users/daxu/software/quantum-gpt
export HUANXIN_PROFILE_COPY_NAME="quantum-rnd-ASI4"
export HUANXIN_CDP_PORT=9227        # 仅 ASI4 用 9227（ASI1=9224/ASI2=9225/ASI3=9226）
export HUANXIN_TRAIN_DEV_URL="https://aihuanxin.cn/kunlun/kl-web?poolId=6&projectId=21b4208dde424e96b159362ef49c9c96#/train-dev/environment/dl-ba7c3f38819d3779be9d2536f1028cc5?name=ASI4"
export HUANXIN_HOST_RESOLVER_RULES='MAP aihuanxin.cn 36.212.177.181'
export HUANXIN_FORGE_KC_CALLBACK=1
export HUANXIN_CAPTURE_SCRIPT="$QG/scripts/huanxin_capture_chrome_fixed1.sh"
export HUANXIN_COOKIE_IMPORT_FILE="/tmp/huanxin_ck_import.json"
cd "$QG" && PATH="$(dirname "$NODE_BIN"):$PATH" nohup bash "$QG/scripts/sapo_detach_exec.sh" \
  "$NODE_BIN" browser-automation/huanxin_browser_daemon.js --env ASI4 \
  >> /Users/daxu/software/quantum-gpt-new/logs/huanxin_all_keepalive.log 2>&1 &
```
注意：`huanxin_env_config.py` 无 ASI4 条目（会回退 ASI1 env_id）→ 必须手工构造上方 URL（true envId `dl-ba7c3f38819d3779be9d2536f1028cc5`）。启动 1-3 min；本次 pid 44048，boot 后 health ready/idle 正常。

### 传输教训（本会话实测）
1. `run_shell` 里勿放长轮询循环（exec 线程卡死 ~26s 全超时）；长任务用 `setsid nohup … &` 派生 + 单发短查询轮询；卡死时先试 `run_code`（独立通道）再考虑重启守护进程。
2. 超长单行输出经 run_code 回传**不可靠**（实测 ~43KB 单行 b64 回显丢头部 ~120 字符；`read_file` 对 >300KB 文件只回尾部 3.4KB）。**大文件验证不要经上下文搬运**：在盒上直接跑 sha256/差分/分类，回传仅摘要。
3. `read_file` 的 base64-lossless 对常规小文件可靠（本次 cookie/小配置文件正常）。

---

## 2026-12-08 · 底座唯一性固化 + 合规合成语料扩容（ASI4）

### 指令变更（操作者）
- `AGENT_INSTRUCTIONS_v2.md` §1 增加最高优先级条目：**只用 Qwen2.5-14B 底座**，不训练/评测/迁移其他模型。
- `STATE_L0.md` 增加「底座唯一性」锁定小节。

### 合成语料扩容（唯一 §4-合规训练输入）
- `train/make_synthetic_modern_corpus.py`：53 → 76 条模板；新增覆盖 c40 full-139 失败桶：
  primitives(Sampler/Estimator 新 API)、transpiler(basis_gates / optimization_level)、
  cp/control(替代 cu1/controlled)、if_test、Delay(qiskit.circuit)、random_clifford(quantum_info)、
  qasm2 roundtrip、qasm3.dumps、PauliEvolutionGate(替代 MatrixExponential)、BasicSimulator(替代 BasicAer)、
  draw、SparsePauliOp、DensityMatrix.purity、Operator.power、以及 3 条 “Only code, no fences” 简洁模板。
- 每条 reference 在 **ASI4 冻结判题 venv（qiskit 2.6.2 / aer 0.18.4）** 实跑通过：76/76。
- 泄漏闸：与冻结 139 双风格 prompt/canonical 精确与子串重叠 **0**。
- 证据：`results/synthetic_modern_corpus_report.json`；sha256（两侧一致）
  corpus `8e22b02825be1d0cacba6522f8f80ac6ff379b54591a397a1a523db0d8d8ed50`
  generator `7ac6c006dd57c77c74af60e0993adec75f5d15a6b3178d10a7d37bff9d11dd2c`

### 训练（合规低剂量）
- `sft_qhe_corpus_v2_out/v0-20261208-050550`，lr 1e-5 线性衰减 / 60 步 / save10 / 76 行纯合成；ckpt 10..60 全在。
- train_loss 0.525，token_acc ~0.93，5.8 GiB，~100 s。

### 定向迁移语料（§261 落地，2026-12-08，ASI4）
- 生成器 `train/make_migration_pair_corpus.py`（修复两处 bug：`mig_random_clifford` 5-tuple→4-tuple + import 改 `qiskit.quantum_info`；`id` 去双重 `mig_mig_` 前缀）。
- 运行：`QHE139_GRADE_PYTHON=/root/work/qhe139_ibm_py ... make_migration_pair_corpus.py --out train/out/migration_pair_corpus.jsonl`，每条参考在判题解释器实跑校验。
- 产物 `train/out/migration_pair_corpus.jsonl`：16 verified rows / 15,248 B / sha256=48f69214…fcf0；DROPPED 1=`mig_partial_transpose`（2.x 已移除 partial_transpose，ImportError 真实）。
- 核验：16/16 目标无 1.x 残留 API；schema 与 synthetic_modern_corpus.jsonl 一致；全 synthetic + reference_verified + NO IBM。
- Receipt：`results/migration_pair_corpus_receipt.json`（NAS）。纯数据准备，**未启训**（§5 需放行）。
