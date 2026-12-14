// Included in Player. A route is an executable column, not a sum of all
// forces within a radius. One transfer or one march consumes one turn.
static constexpr int windowSize = 30;
static_assert(windowSize <= B);
struct ColumnRun {
    std::array<int, windowSize + 1> cell{};
    int length = 0, edge = -INF;
    Move step(int i) const { return i < length ? Move{cell[i], cell[i + 1]} : Move{}; }
};
struct Supply {
    std::array<int, windowSize + 1> extra{};
    std::vector<Move> moves;
    int slack = windowSize;
};
struct Battle {
    ColumnRun route;
    Supply support;
    // A friendly merge into the general resolves before a hostile hit.
    int balance() const { return route.length ? support.extra[route.length] - route.edge : INF; }
};

// For each possible starting cell compute the cheapest shortest approach,
// including friendly pickups. Then account for production at the instant
// each square is reached. The path is simple by construction.
ColumnRun breach(const World &world, int king, int attacker, const Grid<int> &dist) {
    auto &board = world.board;
    int end = 1;
    queue[0] = king;
    marchCost[king] = board[king].force;
    ColumnRun best;
    float high = -1e9f;
    for (int i = 0; i < end; ++i) {
        int c = queue[i], d = dist[c];
        if (d >= windowSize)
            continue;
        for (int u : adj[c]) {
            if (!open(u) || dist[u] != d + 1)
                continue;
            // Expand u once, when visiting its first predecessor.
            int via = -1;
            for (int v : adj[u])
                if (open(v) && dist[v] == d) {
                    via = v;
                    break;
                }
            if (via != c)
                continue;
            for (int v : adj[u])
                if (open(v) && dist[v] == d && marchCost[v] < marchCost[via])
                    via = v;
            queue[end++] = u;
            stepTo[u] = via;
            marchCost[u] = std::max(1, marchCost[via] + 1 +
                                           (board[u].side == attacker ? -board[u].force : board[u].force));
            if (board[u].side != attacker || board[u].force < 3)
                continue;
            // Do not let a synthetic stack outrank a confirmed attacker.
            if (attacker != me && tile[u].seen != t &&
                (u != hiddenStack || t - lastContactTick > 2 || rival.advance <= .35f))
                continue;
            int force = board[u].force, pos = u;
            ColumnRun line;
            line.cell[0] = u;
            for (int j = 1; j <= d + 1 && force > 1; ++j) {
                pos = stepTo[pos];
                auto g = board[pos];
                if (g.side >= 0)
                    g.force += growth(pos, j - 1);
                force += (g.side == attacker ? g.force : -g.force) - 1;
                line.cell[j] = pos;
                if (pos == king) {
                    // Short threats matter first. Prefer a real breach to
                    // a nearer column that only contests territory.
                    float value = 2.f * std::min(force, 0) + std::min(35, std::max(0, force)) * .3f -
                                  1.4f * j + (force > 0 ? 50.f : 0.f);
                    if (value > high) {
                        high = value;
                        line.length = j;
                        line.edge = force;
                        best = line;
                    }
                }
                if (force > 0)
                    force += growth(pos, j) - growth(pos, j - 1);
            }
        }
    }
    return best;
}

// Tree knapsack for orders available before contact. Soldiers along the
// attack path have already been spent resisting the march. Their tiles
// cannot double as a supply route through a moving column.
int supplyTree(const Grid<Square> &board, int king, int budget, const ColumnRun *attack) {
    int p = board[king].side;
    std::fill_n(layer.begin(), n, INF);
    if (attack)
        for (int i = 0; i < attack->length; ++i)
            layer[attack->cell[i]] = -1;
    int count = 1;
    layer[king] = 0;
    queue[0] = king;
    for (int i = 0; i < count; ++i) {
        int c = queue[i];
        auto &row = dp[c];
        row.cap = 0;
        row.value[0] = c == king ? 0 : std::max(0, board[c].force - 1);
        row.depth = layer[c];
        row.hasHome[0] = c == home;
        for (int v : adj[c]) {
            if (v < 0 || board[v].side != p || row.depth >= budget || count >= 224)
                continue;
            if (layer[v] == INF) {
                dp[v].parent = c;
                queue[count++] = v;
                layer[v] = row.depth + 1;
            } else if (layer[v] == row.depth + 1 && board[c].force > board[dp[v].parent].force)
                dp[v].parent = c;
        }
    }
    mergeBranches(count, budget);
    return count;
}

Supply mobilize(const World &world, int king, const ColumnRun &attack) {
    Supply supply;
    if (!attack.length)
        return supply;
    int count = supplyTree(world.board, king, windowSize, &attack);
    for (int i = 1; i <= windowSize; ++i)
        supply.extra[i] = std::max(supply.extra[i - 1], dp[king].value[std::min(i, dp[king].cap)]);
    int budget = attack.length;
    if (attack.edge <= 0)
        return supply;
    int need = std::min(attack.edge, supply.extra[budget]);
    int cost = 0;
    while (cost < budget && supply.extra[cost] < need)
        ++cost;
    supply.slack = attack.edge > supply.extra[budget] ? -1 : budget - cost;
    unpack(king, count, cost, supply.moves);
    return supply;
}

static bool sameOrder(Move a, Move b) {
    return a.a == b.a && a.b == b.b && a.half == b.half;
}
static std::vector<Move> pathOrders(const ColumnRun &line) {
    std::vector<Move> path;
    for (int i = 0; i < line.length; ++i)
        path.push_back(line.step(i));
    return path;
}

// One path per interception point. Attack the source before it can move,
// or arrive at the meeting square during the same step. A side column may
// choose to merge on the approach, but cannot go through our general.
std::vector<Move> intercept(const ColumnRun &attack) {
    std::vector<Move> best;
    float high = 0;
    for (int i = 0; i < std::min(attack.length, 13); ++i) {
        int goal = attack.cell[i];
        // Reversed BFS, stopped after the deadline for hitting this cell.
        int cap = std::min(10, i + 1);
        std::fill_n(arrival.begin(), n, INF);
        arrival[goal] = 0;
        queue[0] = goal;
        int count = 1;
        for (int j = 0; j < count; ++j) {
            int v = queue[j], d = arrival[v];
            if (d >= cap)
                continue;
            for (int u : adj[v]) {
                if (!open(u) || u == home || arrival[u] < INF)
                    continue;
                arrival[u] = d + 1;
                queue[count++] = u;
                marchDist[u] = v;
                if (!own(u) || pop(u) <= 1 || threat[u] >= pop(u))
                    continue;
                int force = pop(u), c = u;
                while (c != goal && force > 1) {
                    c = marchDist[c];
                    force += -1 + (c == goal ? 0 : own(c) ? pop(c) : -defense[c]);
                }
                if (c != goal || force <= 0)
                    continue;
                float gain = std::min(force, std::max(5, attack.edge + 6)) / (1.0f + d + .18f * i);
                if (gain <= high || (last.b == u && marchDist[u] == last.a && i > 1))
                    continue;
                high = gain;
                best.clear();
                for (int x = u; x != goal; x = marchDist[x])
                    best.push_back({x, marchDist[x]});
            }
        }
    }
    return best;
}

Program committed(Move m) const {
    for (auto *line :
         {&expedition.moves, &purchase.moves, &episode.orders, &orders, &release.route, &banking}) {
        if (!line->empty() && sameOrder(m, line->front())) {
            bool hold = line == &banking || line == &purchase.moves;
            return {*line, hold ? Intent::Hold : Intent::Drive, line->back().b};
        }
    }
    return {{m},
            (m.b == home || (choice.value >= 5000 && choice.value < 24000)) ? Intent::Hold : Intent::Drive,
            m.b};
}

// Compare complete programmes against the same replies. In each world
// the two columns can march, rally, or respond to the other's threat;
// a predicted attacker cannot use those orders to defend simultaneously.
Move command(Move original) {
    if (players != 2 || n > 800 || t < 65 || !own(home) || focus < 0 || focus == home || !valid(original))
        return original;
    if (hostile(original.b) && tile[original.b].kind == 2 && pop(original.a) > pop(original.b) + 1)
        return original;
    bool departure = original.a == home && pop(home) >= 12;
    bool oncoming = danger >= 0 && base[danger] <= 16;
    bool remembered = hiddenStack >= 0 && base[hiddenStack] <= 14 && hiddenPower >= 14;
    bool clash = !kings.empty() && striker >= 0 && fromGoal[striker] <= 12 && pop(striker) > 9;
    if (!departure && !oncoming && !remembered && !clash)
        return original;
    imagine();
    // A sighting lost to fog is more informative than a hypothetical
    // stack on the centre line. Spend only the unobserved, mobile budget.
    World &press = worlds[0];
    int opp = 1 - me;
    if (remembered && tile[hiddenStack].seen != t && hiddenStack != focus) {
        int left = std::max(0, hiddenPower - std::max(1, press.board[hiddenStack].force));
        // With the opposing general in view the world builder did not
        // assign the unseen reserve to a home cell. Use that budget first.
        int free = pressure;
        for (int c = 0; c < n; ++c)
            if (press.board[c].side == opp)
                free -= std::max(0, press.board[c].force - 1);
        int allocated = std::clamp(free, 0, left);
        left -= allocated;
        for (int c = 0; c < n && left > 0; ++c) {
            if (c == hiddenStack || tile[c].seen == t || press.board[c].side != opp)
                continue;
            int give = std::min(left, std::max(0, press.board[c].force - 1));
            press.board[c].force -= give;
            allocated += give;
            left -= give;
        }
        if (allocated) {
            press.board[hiddenStack] = {opp, std::max(1, press.board[hiddenStack].force) + allocated};
            press.teams[opp].add(hiddenStack);
        }
    }

    Battle red, blue;
    red.route = breach(press, home, opp, base);
    bool concrete = red.route.length && tile[red.route.cell[0]].seen == t;
    bool traced = remembered && t - lastContactTick <= 2 && red.route.length &&
                  red.route.cell[0] == hiddenStack && rival.advance > .35f;
    bool approaching = red.route.length && red.route.length <= 19 && (concrete || traced);
    int sent = departure ? (original.half ? pop(home) / 2 : pop(home) - 1) : 0;
    bool alarm = approaching && red.route.edge + sent > 0;
    if (!kings.empty() && tile[focus].kind == 2 && hostile(focus) && fromGoal[focus] == 0)
        blue.route = breach(worlds[2], focus, me, fromGoal);
    bool race = blue.route.length && blue.route.length <= 16 && blue.route.edge > 0;
    if ((!alarm && !race) || (!alarm && choice.value >= 24000))
        return original;
    if (alarm)
        red.support = mobilize(press, home, red.route);
    if (race)
        blue.support = mobilize(worlds[2], focus, blue.route);

    std::vector<Program> menu{committed(original)};
    auto propose = [&](std::vector<Move> path, Intent purpose) {
        if (path.empty() || !valid(path[0]))
            return;
        for (auto &p : menu)
            if (sameOrder(p.moves[0], path[0]) && p.moves.size() >= path.size())
                return;
        int leader = path.back().b;
        menu.push_back({std::move(path), purpose, leader});
    };
    if (race && (blue.balance() < 0 || alarm))
        propose(pathOrders(blue.route), Intent::Drive);
    if (alarm) {
        propose(red.support.moves, Intent::Hold);
        // A spare turn can preserve a capture already chosen by the
        // field planner, provided its source is not part of the rally.
        if (red.support.slack > 0 && !red.support.moves.empty() && !departure && !own(original.b) &&
            std::none_of(red.support.moves.begin(), red.support.moves.end(), [&](Move move) {
                return move.a == original.a || move.b == original.a;
            })) {
            auto delayed = red.support.moves;
            delayed.insert(delayed.begin(), original);
            propose(std::move(delayed), Intent::Hold);
        }
        propose(intercept(red.route), Intent::Hold);
        if (departure && !original.half)
            propose({{home, original.b, true}}, Intent::Hold);
        if (red.balance() < 0) {
            int count = gather(home, red.route.length);
            std::vector<Move> coverPath;
            int cost = dp[home].cap;
            while (cost && dp[home].value[cost - 1] >= dp[home].value[cost])
                --cost;
            unpack(home, count, cost, coverPath);
            propose(coverPath, Intent::Hold);
        }
    }
    if (menu.size() == 1)
        return original;
    auto attack = pathOrders(red.route);
    int turns = std::clamp(std::max(alarm ? red.route.length : 0, race ? blue.route.length : 0) + 3, 8,
                           forecastSteps);
    float best = -1e9f;
    Move answer = original;
    for (auto &plan : menu) {
        float average = 0, worst = 1e9f;
        for (auto &world : worlds) {
            const std::vector<Move> *responsePlan = nullptr;
            if (world.reply == Intent::Drive && approaching)
                responsePlan = &attack;
            if (world.reply == Intent::Hold && race)
                responsePlan = &blue.support.moves;
            auto out = simulate(world, plan, turns, responsePlan);
            float value = out.value - std::min(24.f, .75f * out.debt);
            average += world.weight * value;
            worst = std::min(worst, value);
        }
        float risk = alarm && concrete ? .52f : .23f;
        float value = (1 - risk) * average + risk * worst;
        if (sameOrder(plan.moves[0], original))
            value += 8.f;
        if (value > best) {
            best = value;
            answer = plan.moves.front();
        }
    }
    if (!sameOrder(answer, original)) {
        orders.clear();
        prep = 0;
        episode = {};
        release = {};
        purchase = {};
    }
    return answer;
}

// Compare supply trees by what they can put across the contested border,
// not by the size of the reserve at the end of the assembly. The general
// moves last. After the first contact we hand movement back to the field
// search, which can react to defenders the schedule did not observe.
struct Expedition {
    int cycle = -1, due = -1;
    std::vector<Move> moves;
} expedition;

Expedition stageColumn() {
    Expedition wave;
    wave.cycle = t / 50;
    int left = 50 - t % 50;
    if (focus < 0 || !own(home) || left < 18 || fromGoal[home] >= INF)
        return wave;
    routesTo(focus);
    std::vector<int> gates;
    for (int s : ours)
        if (route[s] > 0 && route[s] < INF && !own(link[s]) && threat[s] < pop(s) && base[s] <= 18)
            gates.push_back(s);
    auto rank = [&](int c) {
        return .5f * base[c] + route[c] + .35f * std::min(enemy[c], 12) - .4f * std::min(40, pop(c));
    };
    std::sort(gates.begin(), gates.end(), [&](int a, int b) { return rank(a) < rank(b); });
    if (gates.size() > 12)
        gates.resize(12);
    float high = -1e9f;
    for (int s : gates) {
        int distance = route[s], contact = std::min(distance, enemy[s]);
        int until = std::min(30, left - std::min(distance, 12) - 3);
        if (until < 0)
            continue;
        int count = gather(s, until);
        auto &row = dp[s];
        float reveal = coverageOnRoute(s, focus, link[s]);
        int cost = 0, steps = 0;
        for (int v = link[s]; v >= 0 && steps < distance; v = link[v]) {
            ++steps;
            cost += own(v) ? 0 : 1 + defense[v];
            if (v == focus)
                break;
        }
        for (int k = 0; k <= row.cap; ++k) {
            int power = 1 + row.value[k];
            if (row.hasHome[k])
                power += growth(home, k - layer[home]);
            if (power < 14 || power <= contact + 5)
                continue;
            int eta = k + distance;
            // Border orders between now and first contact consume mobile
            // units. The rest can rally or defend, sharing a single clock.
            float free = std::max(0.f, pressure + .5f * eta - rival.expansion * (k + contact));
            float required = std::min(75.f, 5.f + free * (.26f + .3f * rival.concentration));
            float excess = power - cost;
            float payoff = std::min(1.f, std::max(0.f, excess / required));
            float grade = 24 * payoff + 9 * reveal + .36f * std::min(power, 70) - .78f * eta -
                          .85f * std::max(0, eta - left + 5) - .44f * contact + .24f * prizes[link[s]];
            if (grade <= high)
                continue;
            std::vector<Move> line;
            unpack(s, count, k, line);
            if (int(line.size()) != k || (!line.empty() && !valid(line.front())))
                continue;
            high = grade;
            wave.due = t + k;
            wave.moves = std::move(line);
        }
    }
    return wave;
}

Move sortie(Move normal) {
    if (players != 2 || n > 800 || t < 50 || focus < 0 || t < reserveAfter)
        return normal;
    if (frontRunner.deficit > 0 || choice.value >= 8000 || !kings.empty() || !purchase.moves.empty() ||
        (danger >= 0 && base[danger] <= 12) || expectRush()) {
        expedition.moves.clear();
        return normal;
    }
    // A pause after the first few captures is evidence of a rally.
    // Wait for that evidence before shortening the opening expansion.
    bool regrouping = t >= 56 && (pace.preparing || (t >= 58 && pace.growth <= 6));
    if (t < 100 && !regrouping && expedition.moves.empty())
        return normal;
    if (expedition.cycle != t / 50 && t % 50 < 12 && !standoff())
        expedition = stageColumn();
    auto &line = expedition.moves;
    if (line.empty() || expedition.cycle != t / 50)
        return normal;
    auto m = line.front();
    if (!valid(m) || !own(m.b) || threat[m.a] >= pop(m.a) || threat[m.b] >= pop(m.b) ||
        t + int(line.size()) != expedition.due ||
        (m.a == home && frontRunner.deficit + pop(home) - 1 > 0 && frontRunner.origin >= 0)) {
        line.clear();
        return normal;
    }
    orders.clear();
    release = {};
    prep = 0;
    return m;
}
