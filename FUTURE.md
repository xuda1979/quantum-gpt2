# quantum-gpt2 — 每个会话自动加载的目标提醒

> 本文件是 future-code 的唯一自动加载入口（`FUTURE.md` 会被每个会话读入）。
> `AGENT_INSTRUCTIONS_v2.md` 本身**不会**被自动加载，所以下面用 `@` 把它引入。

## 最终目标（不要漂移）
IBM Quantum Computing Coding Benchmark 冻结题集全量通过（Pass@1，实际通过数 = 总题数）。底座唯一：Qwen2.5-14B。执行环境唯一：ASI4。

## 两个子目标（当前主线，逐项推进）
- [ ] A. **无 bug 启动 SFT/SAPO 训练**：满足 AGENT §5④ 门槛——loss 与 grad 为有限值、**奖励能区分已知通过与失败样本**（同组 rollout 不能全部同分 → 否则 advantage=0、零梯度）、Adapter 参数实际更新。
- [ ] B. **评测检查点 → 产出下一轮数据**：每个检查点按冻结协议评测，依据评测得到下一轮 SFT/SAPO 的题目/数据集。

规则：每次只聚焦**当前最影响交付的一个子目标**；完成判据以证据为准（实跑日志、检查点、评测分数），不以“看起来在跑”为准。每轮开始先读 `STATE_L0.md` 运行区。

@AGENT_INSTRUCTIONS_v2.md
