# Generals Arena

本地与线上对局评测、版本化策略注册、联赛排程与 Elo/GoR 排行榜系统（`generals-arena`）。

## 安装

```bash
python -m pip install -e ./env -e ./baselines -e ./arena
```

## 快速开始

### 1. 直接对比策略（临时运行，不写入正式联赛）

```bash
# C++ 策略（实现 env/src/generals/protocol/arena_policy.h 的 3 函数 ABI 2）
generals-arena run \
  --player heristic/gpt-6-2-meridian/policy-v6.cpp \
  --player baseline/aggressive \
  --games 20 --seed 42

# 匿名基线对战
generals-arena run \
  --player baseline/anonymous-v1 \
  --player baseline/expansion \
  --games 2
```

### 2. 正式联赛、提交与本地 Web 榜单

```bash
# 初始化联赛
generals-arena league init outputs/arena/main

# 提交 C++ 策略快照并排队评测
generals-arena commit heristic/gpt-6-2-meridian/policy-v6.cpp --name meridian-v6 --league outputs/arena/main

# 查看榜单 / 启动本地网页（默认 http://127.0.0.1:8086）
generals-arena league leaderboard outputs/arena/main
generals-arena serve outputs/arena/main --port 8086
```

## 目录结构

```text
arena/
├── pyproject.toml            # Python 包与静态资源配置
├── package.json              # Web 前端 ESM 测试配置
├── examples/cpp_wait/        # 最小 C++17 arena_policy.h 策略示例
├── benchmarks/               # 联赛校验与重评运维工具
│   ├── verify_league.py      # 联赛录像与逐 tick 一致性校验
│   └── reevaluate_league.py  # 联赛重建与重评脚本
├── src/generals_arena/
│   ├── cli.py / util.py      # CLI 入口与公共工具
│   ├── competitions/         # 联赛存储、排程、评分（1v1 GoR / FFA Codeforces）、评测任务
│   ├── matches/              # 批量与原生 C++ 对局循环、录像回放、worker 隔离
│   ├── policies/             # 策略打包、编译、ABI 宿主、超时监控与限流（共享 env 的 arena_policy.h）
│   └── web/                  # 本地 HTTP API 与实时对局（server.py / live.py / replays.py）
│       └── static/           # 纯原生前端静态页面与 JS/CSS 资源
└── tests/                    # Python 与 Web 前端自动化测试
```

## C++ 策略接口

Arena 与 `env`、`baselines`、`heristic` 共享同一份 [arena_policy.h](../env/src/generals/protocol/arena_policy.h)（ABI 2）：

- 入口函数：`arena_create(player, seed, params_json)`、`arena_act(instance, obs)`、`arena_destroy(instance)`；
- 仅可读取当前席位局部观测与公开统计，默认单步决策预算 `10 ms`、硬超时 `100 ms`；
- 支持单文件 `.cpp` 或带本地 `.h/.hpp` 的目录（传入单文件时自动递归收集其 `#include "..."` 本地头文件）。

## 测试

```bash
python -m pytest arena/tests -q
node --test arena/tests/web/*.test.mjs
```
