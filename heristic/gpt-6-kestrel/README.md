# Kestrel 策略（v1–v7）

Kestrel 是早期轻量级单线程 C++17 启发式策略系列（移植自 `neko-dev` 分支，已全部适配当前 Arena ABI 2），也是后续 Razor 系列的战术安全层与观测记忆层基础。所有版本均无需外部 `params.json`。

## 核心设计思路

1. **轻量观测记忆与几何缓存（`update` / `bfs`）**：每步记录已见地形、结构、归属、兵力及最后观测时间，按需重建主城距离场（`gd`）、前沿距离场（`fd`）、敌军距离场（`ed`）及 3×3 迷雾探索收益（`fogGain` / `unknown`）。
2. **风险约束的局部搜索（`search` / `risk`）**：从若干最强机动兵源出发进行有界深度搜索，在比较占地、夺城、开雾和歼敌收益的同时，扣除被邻近敌军反杀的风险代价。
3. **主城防守与联合威胁估计（`defend` / `forecastDefend`）**：区分单敌威胁与多人局多方联合威胁，计算主城最小留守兵力与最短回援路径，在危急时刻优先保家。

## 版本演进（v1 → v7）

| 版本 | 源码 | 主要演进 |
| --- | --- | --- |
| v1 | [policy-v1.cpp](policy-v1.cpp) | 初始轻量版（397 行）：包含基础视野记忆、BFS 距离场、田野收益缓存（`cacheFieldRewards`）、风险感知搜索（`search` / `risk`）与基础主城回防（`defend`）。 |
| v2 | [policy-v2.cpp](policy-v2.cpp) | 新增多人局多对手联合威胁建模（`closeOwnerArmy` / `coalitionNeed` / `coalitionDeadline`），按每个敌对玩家只取其最强近处兵团的方式汇总潜在联攻压力，避免误加同一玩家的分散兵力；引入几何变更检测（`mapChanged`）减少重复计算。 |
| v3 | [policy-v3.cpp](policy-v3.cpp) | 优化兵源筛选策略：当候选机动兵源超过 16 个时，固定保留兵力最强的 12 支主力，并预留 4 个槽位给最靠近前沿的边界小队，平衡主力进攻与前沿扩张。 |
| v4 | [policy-v4.cpp](policy-v4.cpp) | 大幅增强防守与局部安全（+240 行，曾作为默认入口）：引入主城邻近 12 层几何缓存（`cacheHomeGeometry`）、占领安全检查（`captureSafe` / `captureDefense`）、合兵护盾（`mergerShield`）、2 人与多人即时出兵判断（`canMoveNow`）以及多层缓存以控制单步耗时。 |
| v5 | [policy-v5.cpp](policy-v5.cpp) | 引入中长程协同作战能力（+250 行）：新增带权最短路远征搜索（`weightedCampaign`，以兵力损耗与步数加权跑 Dijkstra）、野战集结（`fieldRally`）、城市救援（`cityRelief`）与前瞻防守（`forecastDefend`）。 |
| v6 | [policy-v6.cpp](policy-v6.cpp) | 精简并重构视野统计与状态缓存，移除旧版 `cacheFieldRewards` / `weightedCampaign` 冗余路径，整理观测更新逻辑。 |
| v7 | [policy-v7.cpp](policy-v7.cpp) | 恢复并改进 `weightedCampaign` 加权路线搜索，完整适配 Arena ABI 2：即时攻击严格使用观测中的当前兵数，处理交换主城后自动重建本方路径几何并刷新已知敌方主城位置。 |

## 使用方式

```bash
generals-arena run \
  --player heristic/gpt-6-kestrel/policy-v7.cpp \
  --player baseline/aggressive \
  --games 10
```
