# Meridian 策略（v1–v6）

Meridian 是单线程、仅依赖本席位局部观测与公开统计的 C++17 启发式策略系列（支持 2–8 人对局）。该系列建立了后续 Parallax 与 Gemini Neon 所复用的开局采样、迷雾定位、集结树与统一竞价框架。

## 核心设计思路

1. **首轮产兵前的开局调度（`openingSample`）**：在第 50 步首次土地增兵前，在时间预算内采样完整的合法多步扩张序列，兼顾首轮占地数量、出兵路径与后续可扩张空间。
2. **迷雾下的敌方主城定位（`locate` / `buildPrior`）**：利用障碍地形、出生点几何约束、敌军首次接触时间与方位、公开总地盘与中立城对称分布，维护每个未知格子作为敌方主城的概率权重。
3. **四类搜索统一竞价（`bid`）**：每一步只提交最优计划的首条指令，由以下模块同台比较出价：
   - **短程行军与扩张（`expansion`）**：多步束搜索（beam search）比较吃中立地、蚕食敌方薄弱领地与开视野收益；
   - **集结树与远征作战（`assemble` / `expedition` / `campaign` / `operations`）**：以目标点或前沿集结点为根，沿供给树汇集周边多支兵力，发动持续推进、侦察或斩首；
   - **经济投资（`investment`）**：评估中立城攻占成本、回本周期与安全余量；
   - **期限约束防守（`defend` / `guard`）**：基于敌方来袭到达时间，反推截止期内的回援集结树与局部对抗余量。

## 版本演进（v1 → v6）

| 版本 | 源码 | 主要演进 |
| --- | --- | --- |
| v1 | [policy-v1.cpp](policy-v1.cpp) | 建立完整基线框架：开局扩张采样、基础主城定位、束搜索短程扩张、供给树集结远征、资源投资与期限防守。 |
| v2 | [policy-v2.cpp](policy-v2.cpp) | 引入 `buildPrior` 与 `spawnBlocked`，在开局阶段基于地形连通性与不可出生区排除建立更精细的敌方主城先验分布。 |
| v3 | [policy-v3.cpp](policy-v3.cpp) | 新增双人局压迫态势判定（`updateDuelPressure`），根据阶段与局势切换常规扩张与持续压迫节奏。 |
| v4 | [policy-v4.cpp](policy-v4.cpp) | 大幅升级推理与局部战术（+660 行）：新增 2 步局部同时行动对抗推演（`checkTwoTurns` / `resolveLocal` / `localCommands` / `oneTurnMargin`）、敌方兵力与方向估计（`inferTerritory` / `originSupport` / `readHeading` / `estimateExposure`）、隐蔽绕行路线（`covertRoutes`）、购城承诺（`cityCommitment`）与兵力定价（`priceTroops`）。 |
| v5 | [policy-v5.cpp](policy-v5.cpp) | 强化双人局防守预警与地图对称推理（+490 行）：引入中立城对称配对定位（`readCityPairs`）、主城破防路径追踪与预警路线（`traceBreaches` / `alarmRoutes`）、哨兵视野图与巡防（`buildWatchMap` / `watchman`）、路径新增视野预测（`predictedVision`）以及动态截止时间选择（`chooseDeadline`）。 |
| v6 | [policy-v6.cpp](policy-v6.cpp) | 新增 `valueEnemyLand`（按 50 步产兵周期进度与敌邻接度给薄弱敌地加权，鼓励一队连续穿刺多块敌地）；将短程束搜索视野与宽度从 `15×48` 扩至 `18×72`，并在每个落点同时保留“最高分路径”与“最大剩余兵力路径”（`strongestRoute`），减少高兵力突破路线被剪枝。 |

## 使用方式

```bash
generals-arena run \
  --player heristic/gpt-6-2-meridian/policy-v6.cpp \
  --player baseline/aggressive \
  --games 50
```
