# Generals Arena

统一比赛管理：固定循环赛、持续联赛和训练评估共用策略准入、比赛执行、结果、回放和评分基础。
持续联赛登记策略后生成增量对局，分别计算 1v1 Bradley–Terry 和 FFA Plackett–Luce 联合评分；浏览器提供分池榜单、对局历史、回放和人类排位。
Arena 接收通用策略包；神经网络的特征、动作映射及推理由包内代码负责。
公开榜单使用全部已完成赛果联合估分。逐局 GoR／Codeforces 分数保留给在线匹配，重复配对降权仅作用于匹配分。1v1 训练评估使用 GoR 胜率模型的整批拟合，支持固定校准参考。不同评分池的分数不可直接混用。

当前游戏规则为 2026-10-28 核查的官网 **31.4.5 普通 1v1 / FFA**，由 env 提供。所有模式共用行动优先级、增长、迷雾、离场和 FFA 结算；证据与边界验证见[实施记录](../doc/official_rules_alignment.md)。旧规则联赛、策略包和回放需要对应归档源码，不能沿用原分数追加新规则比赛。

C++ 启发式使用 [统一接入接口](RESEARCH.md)：`generals-arena commit 源码 --name 别名`
自动编译并完成 1000 局正式评测；`generals-arena run --player ... --player ...` 自由测试。
Arena 管理源码版本、决策预算、超时保护、评分和录像。可直接使用
[60 分钟研究提示词](AUTORESEARCH_PROMPT.txt)，其中最多三次正式评测是该研究任务的约束。

## 决策预算与超时保护

两项配置独立生效：决策预算控制动作是否有效，硬超时控制何时中断未返回的调用。

| 策略 | 默认决策预算 | 默认硬超时 |
| --- | --- | --- |
| 内置 baseline | 10ms | off |
| C++ / 其他启发式（含 WAIT） | 10ms | 100ms |
| RL 策略包 | 50ms | 100ms |

例如预算 10ms、硬超时 100ms：调用在 25ms 返回时判该席位投降；持续未返回时由 100ms 定时器中断。
`off` 关闭逐次系统定时器，返回后仍检查预算，worker 保留防卡死兜底。
计时采用墙钟，原生策略的计时不包含定时器设置与清理；批推理按活动席位摊销，两个限制都按活动席位数扩展。
硬超时启用时必须不小于决策预算。人类输入不受这两项限制。

```bash
# 注册时指定；不传参数使用默认值
generals_arena commit /path/to/policy.cpp --name my-policy --decision-budget 10 --decision-timeout 100
# 修改已注册策略，作用于之后派发的对局
generals_arena configure my-policy --decision-budget 20 --decision-timeout off
# 私有对战中按 --player 的完整选择器覆盖设置
generals_arena run --player @my-policy --player baseline/random --decision-timeout @my-policy=off
```

`@名称` 继承已注册策略的设置，`run` 覆盖不修改正式登记。
预算与硬超时随对局结果保存，修改设置保留策略身份、评分和历史记录。

## 快速开始

在仓库根目录运行（已有 `.venv` 时先 `source .venv/bin/activate`）：

需要 Linux/macOS、C++17 编译器和 OpenMP。macOS 使用 clang 与已安装的 libomp，
非标准位置可设置 `GENERALS_LIBOMP_PREFIX`；编译器可用 `CXX` 指定。首次运行自动编译并缓存。

```bash
python -m pip install -e ./env -e ./baselines -e ./arena
generals-arena league init outputs/arena/main --config arena/configs/league.json
generals-arena serve outputs/arena/main --port 8086 --no-worker
```

打开 **http://localhost:8086**（默认端口也是 8086）。上面的命令创建新联赛；初始尚无比赛记录，下面介绍如何登记策略。
`outputs/arena/native_1000` 是历史 1000 局联赛；旧比赛需使用对应归档源码查看或继续运行。
榜单可切换独立的 1v1/FFA 评分池；通过“对局记录”按人数筛选、
查看回放；通过“人类参赛”创建本地玩家并开始排位，人数可随机或指定。前端直接由 Python 服务提供，无需 Node、npm 或构建。
不能直接打开 `web/index.html`，它需要同源 API。

`--no-worker` 让正式网页与独立的研究评测共用联赛；榜单、录像和人类对局仍正常工作。
不带该参数的 `serve` 会处理队列，所以可以在另一个终端继续 `league add ... --queue-only`。
不加 `--queue-only` 时，`add` 登记后会直接运行待评测队列。完整的 1000 局可能耗时较长，
可先用 `--games 10` 检查接入；实际结果取决于策略、地图和时限，少量测试局不能代表稳定实力。

新联赛只需初始化一次，目标目录必须不存在。在上面创建的联赛中继续登记和评测：

```bash
generals-arena league add outputs/arena/main --entrant arena/configs/aggressive.json --queue-only
generals-arena league add outputs/arena/main --entrant arena/configs/expansion.json --queue-only
generals-arena league add outputs/arena/main --entrant arena/configs/defensive.json --queue-only

# 仅运行剩余任务；本次最多完成 20 个新对局，然后正常退出
generals-arena league run outputs/arena/main --limit 20
# 继续剩余对局（无需重新登记）
generals-arena league run outputs/arena/main
# 修正失败的策略运行问题后重试
generals-arena league run outputs/arena/main --retry

generals-arena league leaderboard outputs/arena/main
generals-arena league leaderboard outputs/arena/main --json
generals-arena league rebuild outputs/arena/main
```

同一版本重复登记是幂等操作，不会重复增加 1000 局；不同版本须使用新名字。
`--games` 是**该新选手任务的总局数**。2 人局更新 `1v1` 池，3–8 人局更新 `ffa` 池，两个池的分数和统计独立。
需要专测某人数时，初始化配置中只保留一个 `player_counts`，如 `[4]`。
AI 可以重复入场，即使只登记一个 baseline 也能生成八人局。每个席位拥有独立控制器和随机种子。
同一算法出现多次时，对局数只加 1，出场数按实例数增加。

## 策略退役、缓存与线上接入

```bash
generals-arena league retire outputs/arena/main @旧策略 --reason '由新版本替代'
generals-arena league leaderboard outputs/arena/main --all
generals-arena league restore outputs/arena/main @旧策略
```

退役隐藏榜单条目并排除未来配对，保留历史评分、对局、策略工件和回放；
不会重算其余选手的评分。评分参考不能退役，涉及未完成任务或已安排比赛的选手需先完成这些任务。
FFA 榜单报告含退役策略在内的完整评分池均值。隐藏策略后，可见条目的均值可能不同。

批量、单局、人类对战和故障恢复共用 C++ 对局执行器。Python 管理赛程、进程、工件、
动作日志和对局元数据；Web 管理输入队列、展示和录像播放。原生层调用 backend 构建观测，
执行策略、环境推进、投降、反馈、终局统计和动作记录。没有独立的 Python 规则引擎；
旧 `CoreEngine` 名称仅兼容调用原生 CPU backend，`backend="reference"` 已移除。

baseline、WAIT、C++ SDK 都通过相同的原生席位入口执行、计时、校验动作并接受 10ms 限额，
在同一种比赛子进程中运行。新对局均写入各席位的决策耗时，历史无计时的比赛不会补造数据。
纯 Python/NN 策略通过通用策略适配器接收 backend 构建的观测，批推理耗时标为每个活动 lane
的摊销时间，默认预算为 50ms；对局循环仍在 C++，保留 NN 批推理能力。

恢复由 Python 调度进程重启，向原生层提交已确认的动作前缀和投降事件。C++ 重建环境及
存活策略记忆，恢复成功不重复计入决策耗时。人类输入也作为命令进入同一执行器。
新录像（schema 5）仅保存初始完整状态、规则版本、每 tick 各席位的编码动作、投降事件、
最终状态摘要和日志校验。对局热路径不生成画面帧或逐 tick 状态摘要；序列化一次，低级别压缩。
Web 首次打开时请求原生 backend 重建播放帧并校验最终状态，然后缓存压缩响应；浏览器只播放帧。
仍兼容 schema 3 动作日志和 schema 4 帧录像。显式 `verified_replay` 可导出每 tick 状态／动作回执，
旧日志保留逐 tick 摘要校验，新日志通过动作日志校验和最终状态摘要验证重建。

Arena 现在要求原生 CPU 对局 backend，移除了 Python 逐 tick 协调 GPU 环境的分支。
NN 策略仍可在 CUDA 上推理；env 包的 CUDA/MPS VecEnv 训练接口保持独立。
绑定期间独占策略实例、随机数和缓冲区，公开入口保留一次性的边界校验。
原生 ABI 3 使用只读状态快照接口，录像不再依赖 CPU backend 的内部结构；设备类型、host-buffer
能力和可选同步回调显式声明。当前 Arena 需要 host 可访问的同步视图，不会把设备指针当作 CPU 指针。
原生执行器统一持有决策 watchdog，信号处理器在执行入口安装，初始化／析构也保留原有保护。
原生策略的各席位保留独立的借用观测缓冲区，CPU backend 在规则变更时记录变化格，增量维护
九宫格视野覆盖计数及脱敏后的棋盘。兵力增长、归属变化、视野消失和将军发现都会更新相关字段；
变化密集、终局、离场或输出缓冲区切换时完整刷新。Python 不参与增量状态维护。
完整公开快照接口仍独立构建快照；只重放动作而不调用策略时不启用增量观测跟踪。
`python arena/benchmarks/native_loop.py --output outputs/native-loop.json` 对比同一原生执行器中的
直接策略绑定与公开策略桥接；`--replays` 逐字节验证录像。该口径与 env step benchmark 不同，
也不再是原来 Python 对局循环的性能对比。
临时编译工件被系统清理后会在下次加载时恢复；无策略责任归属的基础设施失败可用 `--retry` 重试，
失败尝试和原始种子仍保留。网页回放使用容量上限 32 MiB 的 gzip 缓存，同一回放的并发加载共用验证结果。

官方线上接入使用同一策略包选择入口，见[接入说明](../env/src/generals/backends/online/README.md)。
线上传输仅增加可选 `env[online]` 依赖，不改变离线比赛和训练流程。

## 随机地图

默认人数为 `[2,3,4,5,6,7,8]`，可配置 2–8 中的任意人数。宽、高分别按官方二次随机分布采样，使用 env 的出生距离、城市公平性与可达性约束：

| 人数 | 每条边的默认范围 |
| --- | --- |
| 2 | 18–23 |
| 4 | 20–26 |
| 8 | 25–33 |

山脉、城市参数均默认为官方滑块的 0.5，不是棋盘占比；标准中立城市兵力为 40–50。不强行连接全部空地。显式 `min_side/max_side` 可选择自定义尺寸分布；省略时保留官方分布。地图范围可用下文的 `league resize` 修订并记录，但更换引擎与评分规则仍需新建联赛。

## 增量赛程

每个新算法有独立持久化任务，默认预算 1000 局。每一组对局都包含该算法，不重新跑旧算法的全组合：

- 新自动评测以 **50% 的对局为 1v1**，其余 50% 在启用的 3–8 人之间均分。
  人数的换位组抽样权重为 `目标对局占比 / P`，避免把“半数换位组”误当作“半数对局”。
  单次有限预算会有波动。自动 1v1 优先匹配不同策略；显式 `run` 仍支持两个相同策略自我对战。
- 按相近 Elo、较少交手、均匀探索三项混合采样，1v1 权重为 80% / 15% / 5%，FFA 为 60% / 25% / 15%。优先选本局占位次数最少的算法，候选不足时才重复占位。
- WAIT 与其他策略一样参与配对和计分。1v1 联合评分和匹配分分别以各自的 WAIT 为零点。
- 每组共用一张图，循环轮换 P 个座位；每个实例的策略随机种子随实例轮换，不会因同名算法覆盖种子。
  最后一组按剩余预算截断，保证总局数准确，可能无法完成最后一轮完整换位。
- 并行评测使用有界滚动队列，根据最新已结算分数与交手记录补充比赛，待执行比赛也计入覆盖统计。换位组一起生成并保存，空闲 worker 持续领取单局任务。
  赛程在执行前持久化；重启优先执行已有赛程，新比赛使用当时的评分安排。

匹配分的前 6 场包含其他算法的有效对局用于快速定级，全同算法对局不推进定级；该标签不是统计置信区间。
新生成对局不启用开局 AFK 淘汰：持续 WAIT 不会因未达到扩张条件而自动出局。历史回放沿用记录中的 AFK 设置；全局闲置上限和总回合上限仍有效。
策略返回的动作超过配置的决策预算时，该席位立即投降死亡，记入淘汰时间并正常计算名次和 Elo，不中断评测或取消后续参赛资格。
按环境弃权规则停止行动，领土保留 50 tick 并继续增长、可被夺取，到期后才转中立；将军转城市。损伤领先者／最后存活者的击杀归属同样由 env 结算，Arena 不额外模拟投降规则。
原生策略硬超时退出比赛进程后，Arena 从动作日志重建存活策略状态并继续比赛；事件与计时保存在回放中。
初始化、析构、崩溃和非法返回值仍作为策略错误处理。

## 独立评分池

网页、`league leaderboard` 和新提交的 `commit` 共用正式排名规则 `map-joint-bt-pl-v1`。池由实际座位数决定。

| 池 | 人数 | 正式排名 | 在线匹配 |
| --- | --- | --- | --- |
| `1v1` | 2 | Bradley–Terry，WAIT 为零点 | EGF/GoR，展示时减去 WAIT 原始分数 |
| `ffa` | 3–8 | Plackett–Luce，拟合池均值 1000 | Codeforces，初始分 1000，逐局零和结算 |

`ranking_policy` 标识正式排名版本。榜单 JSON 的 `elo` 和 `rating` 均为联合评分，`rank` 是正式名次，等分并列。没有可比战绩的选手保留在末尾，分数和名次为 `null`。1v1 人类参与估分但不占算法名次。历史对局中的 `rating_changes` 记录逐局匹配分变化，榜单的 `online_elo` 和 `raw_elo` 分别是展示和原始匹配分。

### 在线匹配分

联赛继续用 `gor-relative-codeforces-official-31.4.5-v10` 结算每局以安排后续对手。

GoR 的原始分数初始化为 0，更新范围为 `[-900,3299]`。概率与更新系数始终使用原始 GoR，
展示时才减去 WAIT。FFA 初始化为 1000。两个评分池各自维护比赛数、定级状态和版本差值。

新建的 `commit` 任务给所有参赛策略更新匹配分。每个评分池单独累计候选策略与各对手已安排的地图数。
当本组覆盖所有可用对手时使用全权重。还有其他可用对手时，若本组对手此前最多已遇到 `n` 张地图，本组权重乘以 `(1 + n/25)^(-2)`。
同一地图的换位局共用这个系数，同一算法重复占位只统计一次。FFA 整局共用系数并保持零和。
权重写入赛程，重试与重建评分沿用已保存的权重和结算规则。

1v1 使用环境胜者；外部时限截断且没有胜者时为平局。FFA 直接使用环境官方名次：有击杀者优先，然后按存活／淘汰顺序，再按存活玩家的兵力、领土和席位排序。同 tick 淘汰有顺序，不能仅按淘汰 tick 并列。
同策略重复席位先合并其跨策略名次比较，同策略内部不计比较；整组循环换位按 `rating_group_size` 分摊更新权重。
每局使用结算时的分数计算更新，按协调器收到结果的顺序原子保存评分和比赛记录。并行度与完成顺序可以影响后续匹配和匹配分。固定同一批赛果时，正式联合评分与完成顺序无关。
没有固定的“500 分差等于 90%”口径：GoR 概率还取决于原始分数位置，FFA 使用 Codeforces 的 400 分逻辑尺度。

```bash
# 不给 --mode 时显示所有已启用评分池
generals-arena league leaderboard outputs/arena/main
generals-arena league leaderboard outputs/arena/main --mode 1v1 --json
generals-arena league leaderboard outputs/arena/main --mode ffa
# 停止服务和评测后，用当前评分规则重新结算此新格式联赛
generals-arena league rebuild outputs/arena/main
```

网页可以切换两个评分池；排名、版本变化、夺冠率、存活和击杀指标均只读取该池的比赛。
夺冠率为同策略任一席位夺冠的局数除以参赛局数；存活指数为（席位数 − 官方最终名次）÷（席位数 − 1），并列取平均名次，同策略席位先取平均，击杀指数使用环境记录的击杀归属，包含官方离场结算。
同策略重复席位先在局内取平均，展示指标不参与评分。胜率矩阵按实际对局统计，同一张图的换位各算一局。选手 ID 迁移导致旧 ID 消失或累计局数回退时，网页服务自动按历史记录重建统计。

`league rebuild` 只重算当前 schema 7 中的匹配分并刷新发布报告。使用联合评分无需运行该命令。

## 正式联合评分

默认命令会同时输出联合评分和地图区间。加 `--batch` 可从只读快照取得精简格式，省略在线匹配分等附加信息。

```bash
generals-arena league leaderboard outputs/arena/main --batch --resamples 500
generals-arena league leaderboard outputs/arena/main --batch --mode 1v1 --all --json
python arena/benchmarks/compare_ratings.py outputs/arena/main
```

正式评分在同一个 SQLite 快照中联合拟合已完成比赛。它只用地图、参赛者与官方名次，不依赖结算顺序、在线初始分、历史单边计分或重复交手衰减系数。退役策略仍参与拟合，`--all` 控制是否展示。

- 1v1 使用 Bradley–Terry 模型，平局各计半胜，以当前联赛参照策略（通常为 WAIT）为零点。只有通过交手关系能连到参照策略的选手才出分。
- FFA 使用 Plackett–Luce 模型，依次从剩余选手中选择下一名。每局的 `P−1` 次选择均分权重。只对最大连通组出分，组内均值为 1000。遇到并列或同策略多席时，按不同策略两两比较，各对均分权重，同策略多个席位取跨策略比较的平均结果。纯自我对局无权重。
- 同一初始地图和同一阵容共有 `k` 局、每局 `P` 席时，每局权重为 `1 / max(P, k)`。例如七人局只完成四次换位就计 4/7 张图。JSON 的 `maps` 是不同地图数，`exposure` 是累计权重，`unranked` 列出无跨策略对局或无法比较的选手。
- 所有选手的对数实力都用相同的正态先验（均值 0、标准差 2），让全胜或全负选手也有有限估计。两个池都用 400 分对应 10 倍两两胜算的刻度，分数不能直接与在线 GoR 比较。

`--resamples` 默认为 500，传 0 可跳过区间估计。启用时使用固定种子 42，每轮为每张地图抽一个指数分布权重，归一化至均值 1，再联合拟合。同图的所有阵容及换位共用权重。展示第 2.5 至 97.5 百分位数，`gap_to_first_interval` 是固定榜首减该选手的分差区间。区间跨零表示更换地图权重可能改变两者顺序。

少于 6 张图或所有跨策略比较全胜、全负的选手标为暂定，不展示相关区间。全胜或全负时 JSON 标记 `one_sided`，此时任何地图重采样都无法产生相反结果，具体分数对先验尤其敏感。

`compare_ratings.py` 按地图分五折，用训练折的原顺序回放在线结算，同时拟合联合评分。在留出图上比较两两名次的对数损失与 Brier 分数，两项均越低越好。两套模型用相同的测试样本与权重，无法比较的选手对计入 `skipped_pairs`。这些检查只覆盖已有赛程，不能消除对手选择偏差，也不能保证对全新策略的预测精度。

## 人类参赛

当前提供**单个人类对多个算法**，人数、地图分布、局部视野、动作边界和 Elo 规则与算法联赛一致；
人类对局隐藏底部控制栏，保留棋盘、右侧统计与缩放按钮；状态和错误显示在右侧面板。
暂不提供多个人类之间的房间或在线匹配。对手由服务器有放回选择，出生座位随机；人类只占一个席位。默认每局均匀随机抽取人数，也可以指定人数。

- 点击己方格子选中，WASD / 方向键或点击相邻格排队移动；光标立即前进，可连续规划尚未占领的路径。
- 再次点击选中格或 Z 切换下一步的半兵模式；Shift + 方向键使用半兵，执行后恢复全兵。
- Q 清空队列、E 撤销最后一步、空格取消选择，G / H 选择主城。棋盘显示排队箭头，半兵箭头为黄色。
- 服务器保存最多 256 步的输入队列，每 tick 跳过无效项后执行至多一步。请求带递增 ID，重试不会重复入队；网络回包不会把光标拉回。
  输入不再因显示 tick 稍旧而被拒绝。沿途遭到阻挡或失去起点时，相应动作按游戏规则失效。
- 操作依据 [generals.io 的移动队列与快捷键](https://generals.io/versions)，不改动底层战斗规则。
- 服务器以固定时钟推进（默认每 0.5 秒一次）；刷新、请求次数、关闭页面均不能暂停或加速计分。
  断线期间继续执行已收到的队列，耗尽后 WAIT；重新打开页面可返回当前对局。
- 对局结束后，按实际人数计入 1v1 或 FFA 榜单，并保留可回放记录。
- 右侧“弃权”按钮调用同一环境离场规则，记录弃权事件并可重放；C++ 对手的隔离比赛进程也使用同一路径。
- 联赛中所有人类账号均可直接选择，无需身份凭证；支持新增多个账号，浏览器只记住上次选择。
  换浏览器后仍可选择已有账号，并返回该账号正在进行的对局。API 通过 `X-Arena-Player` 传入所选人类的 `entrant_id`。
- 服务退出 / 崩溃导致的未完成真人局标记为中断、不计分，历史中可见。

这是本机实验服务，默认且仅监听 `127.0.0.1` / `localhost`，不作为公网多人游戏服务部署。
游戏进行中 API 只返回该人类的允许观测，不发送地图种子、敌方主城位置或完整棋盘；
迷雾中的山与城市仅以同一种 `fog_obstacles` 布尔标记显示为山，不能区分类型，归属、兵力和敌方主城继续隐藏；进入视野后恢复真实地形。
算法、RL 与浏览器共享上述原始观测边界；自然终局开放全图。完整回放只在比赛结束后可读取。自定义算法是管理员从 CLI 装载的可信本地 Python 代码，不是隔离的代码沙箱。C++ SDK ABI 已更新为 2，新增混淆障碍、击杀／AFK／离场字段，源码包需重新编译。

## 接入算法版本

推荐的 C++ 入口：

```bash
generals-arena commit ./heristic/my_agent/policy.cpp --name "my-model-comet-v1"
generals-arena run --player baseline/aggressive --player ./heristic/my_agent/policy.cpp \
  --size auto --games 100 --seed 42 --output ./results/test01
generals-arena status
```

`--name` 直接作为榜单显示别名；多文件策略传入目录。无需创建会话或手动注册。
同一版本重复提交恢复原任务或返回已有成绩，不会重复计分；新版本使用新别名。
自由测试不会进入正式榜单，数据也由 Arena 保存，`--output` 仅导出副本。
完整的尺寸选项、历史版本对战和工件位置见 [接入文档](RESEARCH.md)。

自定义 Python 控制器仍可使用管理接口：

创建一个 entrant JSON，然后执行 `generals-arena league add outputs/arena/main --entrant 文件.json --games 1000`：

```json
{
  "name": "search-v2",
  "kind": "custom",
  "factory": "my_agents.search:create_controller",
  "version": "git-commit-or-release-id",
  "kwargs": {"simulations": 100},
  "artifacts": {"checkpoint": "./models/search-v2.bin"}
}
```

工厂实现 `create_controller(*, player_id, seed, **kwargs) -> Controller`，控制器提供
`reset(player_id,seed)`、`act(observation) -> Action`、`on_result(move_result)`。
每局重置内部状态，依据 `observation.width/height` 处理可变棋盘；需要支持所有已启用人数。
可选 `validate_rules(map_config,visibility)` 在每局开赛前检查实际规则。
`artifacts` 路径相对于 entrant JSON，哈希后以同名关键字传入工厂。

名称、版本、参数、baseline 的 Python/C++ 源码和工件哈希参与选手身份。自定义算法的代码版本由实现者明确声明，
运行过程中须保持登记版本；不要在同一名字下替换实现。
RL 先自动导出完整策略目录，再 `commit 目录`。Arena 只读取通用 manifest，不解析网络或 PPO 配置；
详见 [策略包](RESEARCH.md#策略包)。权重手动共享，不纳入 Git。

## 保存与恢复

`outputs/arena/main/league.sqlite3` 保存不可变规则、版本信息、任务、已排赛程、所有已完成结果、
压缩动作录像和排名。结果、录像、任务进度与分数在同一个 SQLite 事务提交，避免只更新一半。
原始录像包含初始完整状态、每 tick 的编码动作、外部事件和最终状态摘要；首次播放由原生 backend 重建并校验，
浏览器接收压缩后的差量帧，可以暂停、拖动时间轴、改变速度。棋盘支持滚轮缩放和拖动平移。
高倍速播放逐 tick 绘制，25× 对应默认时钟的每秒 50 tick；显示器或浏览器跟不上时降低实际速度，不跳帧追赶。
渲染只重绘变化格，统计面板复用节点并按兵力降序排列（同兵力按领地、席位排序）。
人类对局通过长轮询接收新的状态或队列确认，服务器缓存每 tick 的观测，避免重复生成视野和重复重绘。

`commit`、`run` 和 `league run` 未指定 `--workers` 时默认使用 `auto`，也可通过 `--workers N` 显式指定 1–32 个 worker。
`commit`、`run` 和 `league run` 支持 `--workers auto`：取 `max(1, min(32, CPU配额, floor(可用CPU数 × 0.6)))`，优先使用进程可用 CPU 数，旧 Python 回退到系统逻辑核数。该保守估计给服务与策略决策留出余量；不同 CPU 和策略的最佳并行度仍需实测。
并行 worker 在独立进程中执行整局比赛，进程可跨局复用；单 worker 的纯 Python／baseline 对局可直接在当前进程运行。局内 C++ 策略和 env CPU 后端保持单线程串行，协调器只传输整局任务与结果。
比赛完成后立即结算并补充任务；一个 job 的尾部比赛仍在运行时，可以开始下一个 job。每局只结算一次，失败后保留未完成赛程供重试。
需要同时查看界面时运行 `generals-arena serve outputs/arena/main --no-worker`，由独立 CLI 处理评测。
使用 WAL 支持榜单读取、批量任务与真人结果并发。系统文件锁确保只有一个批量 worker 和一个网页服务；
锁在进程退出后自动释放。失败或未完成的算法局保留赛程；重试失败局会生成新的 attempt ID，并保留失败记录与回放，地图和策略种子不变，已完成局不会重算。
恢复排名不需要加载策略或 checkpoint，但回放需要匹配的环境规则。备份时停止服务后复制整个目录，
或使用 SQLite backup API；服务运行时不要只拷贝主数据库而漏掉 WAL。

地图范围可通过一次明确的配置修订调整，无需清空账号、分数或历史：

```bash
# 先结束当前真人对局并停止 serve / worker，再修改后续地图范围。
generals-arena league resize outputs/arena/main --min-side 15 --max-side 20 --side-cap 35
generals-arena serve outputs/arena/main --no-worker
```

该操作记录旧 manifest 到 `rules_history`，旧对局继续保留原 `rules_id` 和地图，新对局使用新版本。
地图配置升级允许更新人类迷雾视图，但拒绝引擎、评分、模拟或调度代码发生变化时复用同一榜单。
存在进行中 / 待执行对局，或仍有服务持锁时，修订操作会拒绝执行。

实现按四个职责目录组织，根目录只保留 CLI、模块入口和公共工具：

```text
generals_arena/
├── policies/       # entries：准入与加载；artifacts/code：工件与源码；native：C++ 策略宿主；builtin：WAIT
├── matches/        # runner、game、batch、worker：执行；replay：回放；results：终局；config：MatchConfig
├── competitions/   # tournament/evaluation/private：模式；schedules/matchmaking：赛程；jobs/store：持久任务
│                   # rating/rating_session/uncertainty：评分；leaderboard：统计；submission：策略发布
└── web/            # server：HTTP；live：真人时钟与命令队列；HTML/JS/CSS：浏览器界面
```

`competitions/tournament.py` 是固定循环赛入口，`competitions/evaluation.py` 是训练用固定面板入口，持续联赛使用增量匹配与持久任务。
各模式共用 `matches.MatchRunner` 执行、终局格式和 GoR/Codeforces 评分。单局与批量执行保留各自必要的性能和生命周期边界。
策略工件层不依赖赛事数据库；比赛 worker 不依赖赛事存储；文件锁统一接收目录。评分重建完成后由发布工作流刷新报告。
WAIT 在各模式中使用同一个可信内置策略和身份，通过公共原生策略入口执行，支持标量与批量接口。
旧模块、导入路径和类名已删除，没有转发壳或旧别名。Python 调用方使用 `competitions.*`、`policies.*` 等正式路径。
单局使用 `generals.make_engine()`，批执行使用 `generals.VecEnv`，均调用现有 env CPU/CUDA 内核，Arena 不另写游戏规则。
`baselines/` 的四种策略在 `policy.cpp` 中执行记忆、候选评分、BFS、路径跟踪和随机动作评估，
Python 只负责绑定和控制器生命周期，保留 RNG 顺序及动作轨迹。前端复用 `../bzy-nya.github.io/gen` 的全屏布局、地形 SVG 图标、
玩家颜色、浮动统计面板和底部控制设计；`board.js` 适配服务器观测，不复制客户端游戏规则或 AI。

模拟复用引擎每 tick 已计算的全局统计，通过 env 的 `observe(..., stats=...)` 构造观测；视野构造集中在 env，使用两次轴向扩张。
每个玩家的棋盘仍是独立的只读副本，敌方城市数仍隐藏；与环境的原始观测逐字段比较保持一致。
单局使用一个 OpenMP 线程，C++ 策略在同一对局进程内串行调用。
Arena 的单局和批执行均复用 env CPU 内核，策略推理可选 CPU/CUDA；特征、模型与推理实现属于策略包，录像启用时记录全部 tick 的动作。

新联赛使用 schema 7，录像使用 schema 5 并记录规则 ID；独立保存各池的分数，不维护旧击杀回填缓存。同一规则协议下，已有联赛和选手直接使用当前 Arena/env，运行时源码变化不会阻止启动或续跑。旧 C++ 提交会按需自动编译当前适配层，保留策略源码、参数、既有任务和成绩。

```bash
python -m pytest arena/tests -q
python -m pytest baselines/tests -q
node --test arena/tests/web/*.test.mjs
python arena/benchmarks/execution_pipeline.py --output outputs/arena/performance/pipeline.json
python arena/benchmarks/verify_league.py outputs/arena/main --workers 1
```

主要 CLI 为 `commit / run / status`，模式入口为 `tournament / evaluate / league`，网页为 `serve`。
`run` 显式指定各席位，复用持久化比赛基础，但写入独立私有结果，不更新正式榜单。
固定对手的 CPU/CUDA 批评估使用 `generals_arena.competitions.evaluation`，发布策略使用 `commit`。

| 入口 | 当前执行方式 | GPU 与批推理 |
| --- | --- | --- |
| `commit / run / league` | 所有策略使用常驻 worker；并行队列滚动领取单局任务，完成即回传并写入 SQLite 和录像 | 环境是 CPU；策略包可配置 CUDA 推理；`commit/run` 提供 `--device`，`league add` 在 entrant JSON 中设置 |
| `tournament / evaluate` | 按相同地图配置与策略实例组合分组，调用共享 `MatchRunner` | 原生 CPU 对局；支持 `reset_batch/act_batch` 的策略按组批推理 |

独立 C++ 策略包（`kind="cpp"`）在 CPU 隔离进程内批执行，宿主原生循环逐 lane 调用现有 SDK；
无需改写策略源码，不增加策略线程，每个席位的每次决策仍有独立的 10ms 限制。环境推进统一在 CPU，策略推理设备单独指定。
硬超时通过共享动作记录恢复对应对局并判该席位投降；同批未发布的其他对局按原种子重试，按赛程序结算。
四个内置 baseline 和普通策略共用 `reset_batch/act_batch/on_result_batch` 接口，2–8 人均批执行，
接收 env 的公开观测。`kind="baseline"` 与 `baseline/名称` 保留为注册快捷方式，不决定批执行方式。
仅提供标量接口的 Python Controller 使用通用逐 lane 适配；神经网络包已有批接口时直接使用。
`--batch-size 0` 表示一次执行一个完整的兼容赛程组，不是显存探测或自动调优。NN 包与普通 Python Controller 记录批调用摊销耗时；NN 包默认预算 50ms，其他策略默认 10ms。批调用的预算与硬超时乘以活动席位数。

worker 缓存有容量上限的策略控制器和初始地图；每场通过 `reset_batch` 重置策略记忆和随机流。
部署模型在同一进程、相同权重与设备下共享冻结 actor，history/knowledge/RNG 保持实例独立。
原生 C++ 策略在每个 worker 中按策略包版本共享动态库和只读参数，资源缓存最多保留 32 项，独立于地图与实例槽位的控制器缓存。已加载资源持有动态库句柄，临时解包目录被清理后仍可继续使用。
原生 SDK 策略仍在每场结束时析构用户实例，仅复用已验证代码和参数。自定义控制器可实现
`release_batch()` 释放本场资源；无反馈需求的批控制器可声明 `needs_feedback=False`。
初始地图按配置与种子缓存，传给 worker 后复用；对局状态始终单独分配。赛程一次分桶，避免反复扫描。
worker 将初始地图校验并打包一次，缓存只读数组；创建对局时合并到独立存储，省去再次校验和一次
多余复制。文件身份校验在边界保留，SHA-256 按设备、inode、大小、mtime 和 ctime 缓存；
相同大小且恢复 mtime 的修改、原子替换或删除仍会失效，内容未变时只检查文件元数据。
每轮补充队列读取一次 entrant 表，单局请求只携带参赛者。调度期间复用 SQLite 连接，评分只查询
本局参赛者；每局结果、录像、评分和任务进度仍单独原子提交，评分按结果到达顺序更新，故障恢复保留已完成结果。

共享动作日志在父子 worker 两端保留文件和 mmap，每批重置提交位置与统计，仅容量不足时扩大映射。
未提交区的旧动作不可见；失败恢复先提取已提交前缀，重启 worker 后继续复用日志，关闭 worker 时删除文件。
原生执行指纹缓存递归 include 依赖图和摘要；仍检查文件版本、符号链接以及优先级更高的缺失头文件，
新增同名本地头文件或修改依赖会使缓存失效。

联赛首次打开时，在单个事务中回填交手计数、终局元数据和参赛者索引。随后由 SQLite 触发器随
结果增量维护，旧连接写入、状态修复、删除和事务回滚也同步更新。重复席位不会重复增加一场的
交手计数，失败或中止的比赛只进入历史查询。排程读取目标 entrant 的交手计数，历史查询先筛选
小型索引表，再读取当前页的结果，避免扫描带录像的大表和逐场解析 JSON。对手权重的归一化求和
移到列表外，浮点运算顺序和随机流保持一致。数据库迁移不修改已有比赛、评分或执行身份约束。

2026-11-03 本机对照：25×25、每组 32 局、160 tick 上限、CPU 单线程、关闭录像，取 3 次完整执行耗时中位数。
baseline 1v1 为 0.186→0.189 秒，4 人局为 0.983→0.321 秒；轻量 C++ 策略对 expansion 的
1v1 为 1.244→0.310 秒，4 人局为 1.790→0.461 秒。128 局的逐局最终状态摘要全部一致。
原始测量保存于 `outputs/benchmarks/unified-policy-batch.json`；此结果覆盖上述策略和批大小。

2026-11-04 对照 `70c232a`：`arena/benchmarks/execution_pipeline.py` 使用实际 baseline 对局，
排除编译，取预热后 5 次中位数。25×25、4 人、32 局、256 tick、开启录像的完整执行
从 1.386 秒降至 0.323 秒（4.29×），压缩录像从 853,114 降至 104,764 字节；关闭录像为
0.414→0.317 秒（1.31×）。16 局、2 worker、128 tick 的持久调度含启动、IPC 和 SQLite
提交从 1.443 降至 0.236 秒（6.12×）。逐 tick 动作、回放帧、比赛结果和最终评分均一致。
原始报告为 `outputs/arena/performance/pipeline-before-70c232a.json` 与 `pipeline-after.json`。
这是 Arena 端到端口径，不是 `env/src/generals/benchmarks` 的纯环境 step/s。

同日对照 `96618cd`，沿用上述脚本、阵容、预热和 5 次中位数口径：增量观测使 32 局开启录像的
观测构建从 54.32 降至 3.84 ms（14.15×）；变化跟踪使 step 从 1.32 增至 2.96 ms，
完整执行仍从 314.91 降至 270.43 ms（1.16×）。关闭录像为 309.80→263.37 ms（1.18×），
单局开启录像为 8.85→8.56 ms（1.03×）。含启动的 16 局持久调度为 231.02→240.17 ms，
本次小样本未体现调度加速。逐 tick 动作、回放帧、比赛结果和评分全部一致。
原始报告为 `outputs/arena/performance/incremental-before-96618cd.json` 与 `incremental-after.json`。

元数据与常驻执行的基准测试：

```bash
python arena/benchmarks/metadata_pipeline.py --league outputs/arena/main \
  --entrant gpt-6-razor-v7 --output outputs/arena/performance/metadata.json
```

脚本通过 SQLite backup 创建临时副本；使用 `--compare before.json` 校验前后语义摘要。

### 并行评测调度

多 worker 共用滚动待执行队列，最多投放 worker 数两倍的单局任务。结果到达即结算，空闲位置持续补充；一个 job 的尾部对局不会阻挡下一个 job。正常停止、异常恢复保留已经落盘的对局。

所有本用户启动的 Arena CPU 批评测共用进程间 CPU 配额，默认上限为可用 CPU 数减 2，至少为 1。每次重计算领取一个配额，结束或进程退出时释放，等待配额不计入策略的决策时间。CPU 环境仍使用一个 OpenMP 线程。实时人类对局不进入批评测等待队列，预留的 CPU 用于服务和交互。策略的 CUDA 推理不由此配额分配显存。

自适应匹配使用最新已结算评分，待执行赛程计入匹配覆盖与任务预算。并行度和完成顺序可以影响赛程与评分；比赛规则、策略决策预算与 rating 公式保持原样。策略文件在 worker 加载资源时校验，协调器检查赛程结构和模型能力声明。

2026-11-03，本机同一批真实 128 局、8 workers、完整回放和官方结束条件，包含一局 50,002 ticks 的长局：30.15 → 23.09 秒，约 **1.31×**。每局动作回放、结果和 rating 更新的摘要全部一致。这是该工作负载的一次对照，不代表所有阵容都有相同加速。

可复用 `arena/benchmarks/scheduling.py` 对已记录工作负载做临时联赛测试，测试不会写入正式榜单：

```bash
python arena/benchmarks/scheduling.py outputs/benchmarks/arena-scheduling/fixture.json \
  --workers 8 --output /tmp/scheduling.json \
  --compare outputs/benchmarks/arena-scheduling/before.json
```


## 历史结果

原 `outputs/arena/native_1000` 的比赛与评测结论属于当时的归档代码和评分规则，见 [历史数据说明](TRIAL-NATIVE.md)。
它不作为当前双池评分的基准。新实现不修改旧库、旧回放或旧报告；继续开发请创建新的联赛目录。

## 固定循环赛模式

循环赛枚举所有 P 个不同策略的组合，每组使用相同地图面板，并循环轮换座位。它与持续联赛、训练评估共用
`MatchRunner`、终局结果及可验证回放，不维护独立引擎。重复相同策略的多个实例可用已有 `run --player` 显式安排。

`roster.json` 使用普通策略配置列表，可混合 baseline、自定义控制器、C++ bundle、导出的 NN 策略包：

```json
[
  {"name": "random", "kind": "baseline", "policy": "random"},
  {"name": "aggressive", "kind": "baseline", "policy": "aggressive"}
]
```

`rules.json` 示例：

```json
{"map": {"players": 2}, "max_ticks": 2000}
```

```bash
generals-arena tournament --entrants roster.json --config rules.json \
  --maps-per-group 20 --seed 42 --record-replays --output outputs/arena/rr
# 对支持 CUDA 推理的包与 baseline，可附加 --backend cpu --device cuda:0
# batch-size=0 表示同一兼容策略组全量并行
```

结果写入 `report.json`，含完整赛程结果、阵容相对 Elo/CI、评分证据和执行计时；录像位于 `replays/`。
普通循环赛和持续联赛的在线匹配分逐局应用 GoR/Codeforces 更新，持续联赛正式排名另用联合评分。2 人固定赛程加入真实 WAIT 对局；FFA 不加入固定锚点。
校准循环赛可用 `--calibrate-profile PATH` 将全部结果联合拟合并保存参考分数，后续训练评估固定这些分数。
固定模式当前每次完成整份预算，训练任务恢复和公开联赛的增量恢复由各自持久队列负责。

## 训练用批量评估

`generals_arena.competitions.evaluation.make_profile` 固定地图配置、人数、对手声明、种子、换位和预算；
`profile_id()` 解析并绑定对手工件版本、赛程、执行源码、校准数据与评分规则。
`evaluate(bundle, profile, backend="cpu", device=..., batch_size=...)` 运行批量比赛。
所有策略通过统一批执行入口接收 backend 原生构建的局部数组观测；C++ 与 baseline 的逐 lane 决策循环在原生层执行，
只实现标量接口的 Controller 由通用适配器逐 lane 调用。Arena 不构造神经网络特征。`record_replays=True` 输出可重建、验证最终状态的 Arena 动作日志。

1v1 评估使用 `gor-batch-fit-v1`：保留 GoR 胜率函数，将整批结果联合拟合，消除逐局计分的顺序依赖。每个已观测策略对平滑一局虚拟平局，换座比赛各计半份权重。校准 profile 固定所有参考的原始分数；未校准 profile 固定 WAIT 为 0 后拟合当前面板。FFA 周期评估仍使用 Codeforces 均分 1000 的规则。
`evaluate([...], profile, ...)` 或 CLI `--candidates JSON` 执行共同候选复评：候选挑战参考，同时候选相互循环赛，一次联合评分。当前共同复评要求 1v1。无需重复参考之间的校准对局。
报告保留完整胜率矩阵和 `report.win_matrix.csv`（行策略对列策略的胜／平／负），未经比赛的单元格为空。CI 为固定参考条件下的 Fisher 近似，未包含参考校准误差或策略克制影响；选 best 仍需固定 device/backend/batch。
评估不修改公开联赛数据库，其分数与公开联赛分数不可直接混用。

评估默认不保存逐 tick 录像，需要时显式使用 `--record-replays`。`--device` 统一设置候选及所有 package 对手的推理设备。
profile 中 bundle 路径相对配置文件解析，支持 `${GENERALS_POLICY_DIR}`（默认 `~/.cache/generals/policies`）。配置和哈希可提交 Git，完整策略包通过文件共享。profile 创建示例见 [RL 文档](../rl/README.md#模型导出与-arena-评估)。

```bash
generals-arena evaluate --bundle outputs/policy_bundle --profile profile.json \
  --backend cpu --device cuda:0 --batch-size 128 --output outputs/arena/evaluation

# roster.json 为普通策略声明列表；1v1 自动补 WAIT。
generals-arena tournament --entrants roster.json --config rules.json \
  --maps-per-group 200 --calibrate-profile calibrated.json --evaluation-maps 100 \
  --backend cpu --device cuda:0 --batch-size 0 --output outputs/arena/calibration

# finalists.json 为导出包路径或策略声明列表。
generals-arena evaluate --candidates finalists.json --profile calibrated.json \
  --backend cpu --device cuda:0 --batch-size 0 --output outputs/arena/finalists
```

训练评测 profile 可用 `decision_limit_ms` 配置原生策略的单步决策预算；普通 Arena 默认 10ms，RL 自动评测默认 50ms。评测 profile 默认 2048 ticks，Arena 联赛默认 3000 ticks。随机地图默认关闭开局 AFK 淘汰。
