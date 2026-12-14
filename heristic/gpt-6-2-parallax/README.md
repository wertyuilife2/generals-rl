# Parallax 策略（v1–v3）

Parallax 是在 Meridian 地图、战斗与搜索原语基础上演进而来的单线程、仅依赖本席位观测的 C++17 启发式策略系列。该系列重点围绕**开局多出口协同、交付兵力定价、侧翼增援与第二产兵周期的统一期限调度**进行深化。

## 核心设计思路

1. **多出口开局搜索**：区别于单纯最大化前 50 步占地数，Parallax 在开局搜索中显式追求首轮产兵脉冲节点时具备相互独立的前沿出口，确保第 50 步之后能快速展开多方向抢地与接敌。
2. **按交付兵力定价的远征与拦截**：不仅计算出发规模，而是扣减沿途留兵、阻力与耗时后按实际可交付兵力评估远征价值，并依据可见敌军逼近我方主城的时间窗口安排拦截。
3. **动态防守几何与补给切断**：重算敌方来袭与我方回援到达时间，在保障主城底线的前提下寻找既能防御又能切断对手补给或反击的时机。

## 版本演进（v1 → v3）

| 版本 | 源码 | 主要演进 |
| --- | --- | --- |
| v1 | [policy-v1.cpp](policy-v1.cpp) | 基于 Meridian / Neon 原语构建：引入前沿独立出口分配（`assignFrontierExit`）优化开局结构；以可交付攻击潜力（`attackPotential`）评估远征；按可见敌军逼近节奏精确计算主城拦截时机。 |
| v2 | [policy-v2.cpp](policy-v2.cpp) | 升级为对抗式开局与精细战术（+485 行）：开局搜索同时采样对手可能的起步并联合评分双方至首轮增兵的出兵效果（`previewOpening` / `openingContact` / `openingCombatValue` / `openingTactic`）；行军搜索支持侧翼原地汇入增援而不额外前推；新增防线与咽喉点识别（`buildScreen` / `chokePoints`）、切断敌方补给（`cutSupplies`）以及计入留守兵力与敌方可见支援的安全反击出击（`safeSortie`）。 |
| v3 | [policy-v3.cpp](policy-v3.cpp) | 从 v1 分支深度重构中盘军政协同（+700 行）：针对第二轮土地产兵周期，以统一到达期限为约束联合求解主力集结树与外围小队占地分配（`solveGatheringTree` / `recoverGatheringOrders` / `allocateFieldWork` / `matchFieldOrders` / `scheduleExpedition` / `selectMilitaryPlan`），在满足到达时限前提下最大化同期占地与行军收益；新增 `scoutForTheArmy` / `scoutResolved`，一旦侦察目标已明即刻终止冗余侦察指令。 |

## 使用方式

```bash
generals-arena run \
  --player heristic/gpt-6-2-parallax/policy-v3.cpp \
  --player baseline/aggressive \
  --games 50
```
