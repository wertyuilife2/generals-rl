# Razor 策略（v1–v8）

Razor 是在 Kestrel 的战术安全与观测记忆层之上发展起来的单线程 C++17 启发式策略系列（移植自 `neko-dev` 分支，已全面适配 Arena ABI 2）。所有原 `params.json` 中的发布默认参数均已内置于对应版本源码中，无需外部 `params.json`。

## 核心设计思路

Razor 的核心演进主线是从**单步/短程有界路线搜索**逐步走向**显式可执行的兵力集结程序（Executable Programs）与共享兵力账本**：

1. **有界路线规划与显式集结树（v1–v5）**：将路线束搜索（`routePlan`）与显式集兵树（`gatherTree` / `siegePlan`）结合，避免“多个兵源重复许诺同一批兵力”，同时通过在线学习产兵顺序、全路径反击暴露定价与 3×3 视野重叠掩码提升估值准确度。
2. **统一可执行程序与共享账本调度（v6–v8）**：把进攻、防守、增援、购城和侦察统一表示为带顺序指令序列的 `Program`，通过短供给树（`planning.h`）做动作后安全校验，逐步加入分兵血缘记账、目标优先的持续战役（`strategy.h` / `operations.h`）以及 2 轮局部博弈树（`tactics.h`）。

## 版本演进（v1 → v8）

| 版本 | 源码 | 头文件依赖 | 主要演进 |
| --- | --- | --- | --- |
| v1 | [policy-v1.cpp](policy-v1.cpp) | 无 | 在 Kestrel 安全与观测层基础上建立 Razor 初始架构：有界路线搜索（`routePlan`）、显式集兵树（`gatherTree`）、攻城计划（`siegePlan`）、淘汰收益（`eliminationValue`）与加权远征。 |
| v2 | [policy-v2.cpp](policy-v2.cpp) | 无 | 引入在线产兵时序学习与回执追踪（`learnGrowth` / `rememberAction` / `futureGrowth` / `actionTurn`），并内置 `harvest_value=1`、`harvest_contact=1`、`harvest_income=1` 收割与接敌经济权重。 |
| v3 | [policy-v3.cpp](policy-v3.cpp) | 无 | 加入部署价值评估（`deploymentValue`）与城市半兵出击判定（`usefulCityHalf`），减少占城/守城时的兵力浪费。 |
| v3-release | [policy-v3-release.cpp](policy-v3-release.cpp) | 无 | 在 v3 基础上加入全路径着陆反击风险评估（`landingExposure`）与 3×3 视野重叠位掩码（`VISION_OVERLAP`），避免滚动时域反复推迟同一危险以及重复计算探索视野。 |
| v4 | [policy-v4.cpp](policy-v4.cpp) | 无 | 将全路径反击暴露定价（`landingExposure` / `pathExposure` / `weightedExposure`）正式合入主线，并扣除路径上已被攻占的敌格防止虚算反击。 |
| v5 | [policy-v5.cpp](policy-v5.cpp) | 无 | 将 `VISION_OVERLAP` 视野去重与可见敌邻接缓存（`enemyNeighbors`）合入主线，提高路线探索估值精度与运行速度。 |
| v5-release | [policy-v5-release.cpp](policy-v5-release.cpp) | 无 | 面向紧缩型快攻对手新增两大模块：本土连通域基础设施重构（`homeInfrastructure`，重连被割裂领土）与隐蔽突袭备战（`raidPreparation`，依据公开总兵力、近期接触与野战兵力分布动态预留主城守军）；开启 `network_value=1`、`raid_value=1`。 |
| v6 | [policy-v6.cpp](policy-v6.cpp) | `include/v6/planning.h` | 架构大重构：将分散的攻城/集结/救援统一为带顺序指令的可执行程序（`Program`）、短供给树调度与动作后风险评估（`dangerAfter`），确保同一批士兵不会被多路计划重复计入。 |
| v7 | [policy-v7.cpp](policy-v7.cpp) | `include/v7/planning.h` | 稳定主力版本：支持跨回合持续部署任务、分兵血缘记账（`sameFlow` / `assemblyCredit`，防止把同一支部队拆开再合回误算为新增集结兵力），以及按席位顺序的对手反击推演（`counterResponseSafe`）。 |
| v8 | [policy-v8.cpp](policy-v8.cpp) | `include/v8/{planning,operations,warfare,tactics,strategy,controller}.h` | 模块化实验版本（内置 `capital_horizon=80`）：拆分为 6 个头文件协同运作——统一控制器（`controller.h`）、目标优先的持续攻占与经济战役（`strategy.h` / `operations.h`）、共享兵力账本的完整侦察投资定价（`warfare.h`）、基于席位先后的 2 轮局部博弈树（`tactics.h`）以及规划时间预算保护（`planningTimeLeft`）。 |

## 使用方式

```bash
generals-arena run \
  --player heristic/gpt-6-razor/policy-v7.cpp \
  --player baseline/aggressive \
  --games 10 --output outputs/razor-test
```
