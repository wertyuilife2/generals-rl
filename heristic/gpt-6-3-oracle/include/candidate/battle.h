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

ColumnRun marchColumn(const World &world, int u, int king, int attacker, int steps) const {
    int force = world.board[u].force;
    ColumnRun line;
    line.cell[0] = u;
    for (int j = 1; j <= steps && force > 1; ++j) {
        u = stepTo[u];
        auto g = world.board[u];
        if (g.side >= 0)
            g.force += growth(u, j - 1);
        force += (g.side == attacker ? g.force : -g.force) - 1;
        line.cell[j] = u;
        if (u == king) {
            line.length = j;
            line.edge = force;
            break;
        }
        if (force > 0)
            force += growth(u, j) - growth(u, j - 1);
    }
    return line;
}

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
            ColumnRun line = marchColumn(world, u, king, attacker, d + 1);
            if (!line.length)
                continue;
            // Prefer a real breach to a nearer threat to territory.
            float value = 2.f * std::min(line.edge, 0) + std::min(35, std::max(0, line.edge)) * .3f -
                          1.4f * line.length + (line.edge > 0 ? 50.f : 0.f);
            if (value > high) {
                high = value;
                best = line;
            }
        }
    }
    return best;
}

// The cheapest path need not be the one the enemy will take. Before
// reusing the BFS scratch space, branch at each fork and trace the best
// remaining suffix. Prefer a credible early fork with few common squares.
ColumnRun alternativeBreach(const World &world, const ColumnRun &direct, int leaving) {
    ColumnRun best;
    float high = -1e9f;
    for (int i = 0; i < direct.length - 1; ++i) {
        int u = direct.cell[i], next = direct.cell[i + 1];
        for (int v : adj[u]) {
            if (!open(v) || v == next || base[v] + 1 != base[u])
                continue;
            stepTo[u] = v;
            auto line = marchColumn(world, direct.cell[0], home, 1 - me, direct.length);
            stepTo[u] = next;
            if (!line.length || line.edge + leaving <= 0)
                continue;
            int bypass = 0;
            for (int j = i + 1; j < line.length; ++j)
                bypass += line.cell[j] != direct.cell[j];
            float score = std::min(30, line.edge + leaving) + 1.2f * bypass - 1.6f * i;
            if (i == 0 && tile[u].seen == t)
                score += 5 * plausibility({u, v});
            if (score > high) {
                high = score;
                best = line;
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

// Update the hypothetical mobile reserve using the most recent trace.
void placeReserve(bool remembered) {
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
}

// Compare supply trees by what they can put across the contested border,
// not by the size of the reserve at the end of the assembly. The general
// moves last. Keep the march which justified the cost of the assembly.
struct Expedition {
    int cycle = -1, due = -1, next = -1, goal = -1, pauses = 0;
    std::vector<Move> moves;
} expedition;

#include "route.h"
#include "relay.h"

Expedition stageColumn() {
    Expedition wave;
    wave.cycle = t / 50;
    int left = 50 - t % 50;
    if (focus < 0 || !own(home) || left < 18 || fromGoal[home] >= INF)
        return wave;
    int goal = objective.target >= 0 ? objective.target : focus;
    routesTo(goal);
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
        int until = std::min(40, left - std::min(distance, 15) + 1);
        if (until < 0)
            continue;
        int count = gather(s, until);
        auto &row = dp[s];
        float reveal = coverageOnRoute(s, goal, link[s]);
        int cost = 0, steps = 0;
        for (int v = link[s]; v >= 0 && steps < distance; v = link[v]) {
            ++steps;
            cost += own(v) ? 0 : 1 + defense[v];
            if (v == goal)
                break;
        }
        for (int k = 0; k <= row.cap; ++k) {
            int power = 1 + row.value[k];
            if (row.hasHome[k])
                power += growth(home, k - layer[home]);
            if (power < 14 || power <= contact + 5)
                continue;
            float grade = launchValue(power, 0, 0, cost, k, distance, contact, left, reveal);
            if (grade <= high)
                continue;
            std::vector<Move> line;
            unpack(s, count, k, line);
            if (int(line.size()) != k || (!line.empty() && !valid(line.front())))
                continue;
            high = grade;
            wave.due = t + k;
            wave.next = t;
            wave.goal = goal;
            wave.moves = std::move(line);
            for (int u = s; u != goal && int(wave.moves.size()) < 50; u = link[u])
                wave.moves.push_back({u, link[u]});
        }
    }
    relayOptions(gates, goal, left, high, wave);
    return wave;
}

int nextAttempt = -1;
Move sortie(Move normal) {
    if (players != 2 || n > 800 || t < 50 || focus < 0 || t < reserveAfter)
        return normal;
    if (frontRunner.deficit > 0 || choice.value >= 8000 || !purchase.moves.empty() ||
        (danger >= 0 && base[danger] <= 12) || expectRush()) {
        if (!purchase.moves.empty() || choice.value >= 24000)
            expedition.moves.clear();
        return normal;
    }
    // On the first pulse start assembling immediately. Later, if the
    // main line was interrupted, try a new tree while time remains.
    // Avoid pulling a viable attacking column off the enemy frontier.
    bool fresh = expedition.cycle != t / 50 && t % 50 < 12;
    bool restart = expedition.moves.empty() && t >= 100 && t % 50 <= 24 && t >= nextAttempt &&
                   (striker < 0 || striker == home || enemy[striker] > 2 || pop(striker) < 15);
    if (fresh || restart) {
        nextAttempt = t + 8;
        expedition = stageColumn();
    }
    auto &line = expedition.moves;
    if (line.empty() || expedition.cycle != t / 50)
        return normal;
    auto m = line.front();
    bool march = t >= expedition.due;
    int arriving = valid(m) ? pop(m.a) - 1 + (own(m.b) ? pop(m.b) : -defense[m.b]) : 0;
    if (!valid(m) || (!march && !own(m.b)) || threat[m.a] >= pop(m.a) || arriving <= threat[m.b] ||
        expedition.next != t ||
        (march && (own(expedition.goal) || (tile[expedition.goal].seen >= 0 && !hostile(expedition.goal)) ||
                   (objective.target >= 0 && md(objective.target, expedition.goal) > 5))) ||
        (m.a == home && frontRunner.deficit + pop(home) - 1 > 0 && frontRunner.origin >= 0)) {
        line.clear();
        return normal;
    }
    orders.clear();
    release = {};
    prep = 0;
    return m;
}

bool suspendMarch(Move applied) {
    auto &plan = expedition;
    if (plan.next != t || plan.pauses >= 4 || plan.cycle != (t + 1) / 50 || t >= plan.due ||
        plan.due + 4 >= t + (50 - t % 50) || !valid(plan.moves.front()) || !purchase.moves.empty())
        return false;
    // An unrelated skirmish need not destroy a partly built supply tree.
    // None of the donors may have paid for both plans.
    for (int i = 0; i < plan.due - t && i < int(plan.moves.size()); ++i) {
        Move m = plan.moves[i];
        if (applied.a == m.a || applied.a == m.b || (!own(m.b) && applied.b == m.b))
            return false;
    }
    ++plan.pauses;
    ++plan.next;
    ++plan.due;
    return true;
}
