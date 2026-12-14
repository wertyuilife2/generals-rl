# Generals baselines

基准策略包 `generals_baselines`，与 [heristic](../heristic) 完全共享同一套标准 `arena_policy.h`（ABI 2，3 函数 C ABI：`arena_create` / `arena_act` / `arena_destroy`）抽象，不依赖 Torch、训练或 GUI。

## 架构设计

```text
baselines/src/generals_baselines/
├── __init__.py       # 公共导出（AI_KINDS / ANONYMOUS_KINDS / ALL_BASELINES / baseline_source / create_controller）
├── registry.py       # 极薄策略注册表（优先复用 Arena NativeController；无 Arena 时回退到 env 轻量加载器）
├── builtin/
│   ├── core.h        # 四个内置策略的纯 C++17 arena_policy.h 实现（SplitMix64 PRNG、时间戳 BFS）
│   ├── aggressive.cpp
│   ├── expansion.cpp
│   ├── defensive.cpp
│   └── random.cpp
└── anonymous/
    └── anonymous-v1/ # Flobot 独立 C++17 策略（标准 arena_policy.h）
```

- 五个已注册策略均实现 `arena_policy.h` 的三个函数。可直接传给 `generals-arena run --player <file.cpp>`，也可通过 `generals.controllers.native.load_arena_policy()` 在无 Arena 的 `env` 中直接编译运行。
- **零私有 ABI 胶水**：内置策略不再桥接 NumPy `BitGenerator` 回调，不再维护私有的 `BaseAI`/`PolicyBatch`/`baseline_*` 绑定层；Arena 对局复用统一 `NativeController` 与零 Python 原生循环，单机 `env` 模拟使用 [env/src/generals/controllers/native.py](../env/src/generals/controllers/native.py) 轻量加载器。

## 使用方式

```bash
python -m pip install -e ./env -e ./baselines
python -m generals simulate --players 2 --ais aggressive,random --games 2 --max-ticks 2000
```

```python
from generals_baselines import (
    AI_KINDS,
    ANONYMOUS_KINDS,
    ALL_BASELINES,
    baseline_source,
    create_controller,
    make_controllers,
)

policy = create_controller("aggressive", player_id=0, seed=42)
players = make_controllers(["expansion", "defensive"], seed=42)
```

```bash
PYTHONPATH=env/src:baselines/src python -m unittest discover -s baselines/tests -v
python -m pytest baselines/tests -q
```

## 集成的 Arena 匿名基线

| 名称 / Arena 选择器 | 策略 | 实现与说明 |
| --- | --- | --- |
| `anonymous-v1` / `baseline/anonymous-v1` | Flobot | 独立 C++17，标准 `arena_policy.h` 接口 |

```sh
python -m generals_arena run --player baseline/anonymous-v1 --player baseline/expansion --games 2
```

### anonymous-v2 离线候选

[入口文件](anonymous-v2/anonymous-v2.cpp) 和同目录头文件只依赖 C++17 标准库和 `arena_policy.h`。授权信息见 [LICENSE.txt](anonymous-v2/LICENSE.txt)。候选未达到与原版逐步出招 100% 一致的验收条件，未在 Arena 注册，也不随基线包分发。旧榜单成绩仅对应原版。

实现参考 [Human.exe](https://github.com/EklipZgit/generals-bot) 的出生点推断、分段开局、区域最小费用流、集兵、扩张和多人局收益计算。开局搜索分摊在等待回合内。扩张选择采用分组背包上界和分支搜索。迷雾追踪、攻防选路、候选生成和搜索截断与原版有差异。
