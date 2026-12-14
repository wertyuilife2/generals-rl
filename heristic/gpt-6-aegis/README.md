# Aegis 策略（v1–v2）

Aegis 是完全从零独立实现的单线程 C++17 启发式策略系列，不依赖 Kestrel/Razor/Meridian 的任何代码。策略仅使用本席位观测、公开统计与局内记忆，所有发布默认参数已内置于对应版本的 C++ 源码中，无需外部 `params.json`。

## 核心设计思路

Aegis 采用**“资源定价 + 统一指令拍卖（Command Auction）”**范式，将开局、扩张、侦察、投资、集结与防守统一折算到同一把“净兵力 / 收益”标尺下竞争每一步指令：

1. **资源与时间定价**：把指令回合（command）、留守兵力、沿途损耗、主城自然产兵和敌方反击风险统一折算成显式成本，路线按净回报出价。
2. **多通道报价拍卖（`bid` / `choose`）**：每一步同时收集局部扩张（`local_offers`）、中立城投资（`investment_offers`）、防御保险（`insurance_offers`）、持续战役续行（`continue_campaigns`）、集结突击与防守树（`defense_tree`）的候选报价，并执行最高净值动作的首步。
3. **开局蓄兵与可控防守**：默认在第 24 半回合左右完成首波蓄兵并集中出击（若视野内出现可立即击杀的敌方主城则立即打断蓄兵）；内建搜索时间截止控制，严格满足 Arena 10 ms 单步预算。

## 模块与版本演进（v1 → v2）

| 版本 | 源码 | 依赖头文件 | 主要演进 |
| --- | --- | --- | --- |
| v1 | [policy-v1.cpp](policy-v1.cpp) | `include/menace.h` | 首个独立发布版：搭建完整的资源定价指令拍卖引擎、开局第 24 步蓄兵集中出兵、敌方主城候选定位（`locate_capitals`）、防守集结树（`defense_tree`）、中立城投资与合法记忆威慑评估（`menace.h`，计入留守兵、驻军与行军期间每步 0.5 兵的主城产兵）。 |
| v2 | [policy-v2.cpp](policy-v2.cpp) | `include/world_model.h`, `include/menace.h`, `include/deployment.h` | 在 v1 上引入独立世界模型与前线部署模块（默认内置 `deployment_mode = 2`）：`world_model.h` 基于公开统计与视野历史维护敌方主城分布与迷雾兵力估计；`deployment.h` 改进前沿集结选点与部署先验（`goal_rally_roots`），但不固化路线；新增实际兵力交付比例评估（`delivered_fraction` / `prepare_delivery`）、前沿奖赏（`frontier_reward`）与上一指令回执校验（`previous_move_receipt` / `observed_departure`），避免把未送达或失效的兵力计入收益。 |

## 使用方式

```bash
generals-arena run \
  --player heristic/gpt-6-aegis/policy-v2.cpp \
  --player baseline/aggressive \
  --games 10
```
