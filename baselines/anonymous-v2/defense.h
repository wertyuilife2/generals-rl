#pragma once
#include "plans.h"
#include "tracking.h"

namespace human {
// Evaluate an incoming stack on the shortest-path DAG, not just a single
// geometric path. Intermediate defenders delay capture by their full force.
// Accumulate the surplus of friendly pickups on the attacking side.
struct Threat {
    int from = -1, target = -1, steps = unreachable, required = 1;
    Ids path;
    explicit operator bool() const { return from >= 0; }
};

class Defense {
    const Board &b;
    const Tracker &tracker;
    Gather gather;
    Ids power, parent;
    Threat worst, approach;
    Ids rendezvous, head, predecessor;

    Threat incoming(int from, int target, const Ids &distance) {
        int steps = distance[from], attacker = b.cells[from].owner;
        if (steps <= 0 || steps > 24 || steps >= unreachable)
            return {};
        int tail = 1;
        b.queue[0] = from;
        std::fill(power.begin(), power.end(), -1);
        power[from] = b.cells[from].army;
        for (int i = 0; i < tail; i++) {
            int c = b.queue[i];
            if (c == target)
                break;
            int sent = power[c] - 1;
            if (sent <= 0)
                continue;
            for (int d : b.cells[c].neighbors) {
                const Cell &t = b.cells[d];
                if (t.obstacle || distance[d] != distance[c] - 1)
                    continue;
                int value = sent;
                if (d != target) {
                    int garrison = b.projected(d, steps - distance[c]);
                    value += t.owner == attacker ? garrison : -garrison;
                }
                if (value <= 0 || value <= power[d])
                    continue;
                if (power[d] < 0)
                    b.queue[tail++] = d;
                power[d] = value;
                parent[d] = c;
            }
        }
        int growth = b.projected(target, steps - 1) - b.cells[target].army;
        int required = power[target] - growth;
        if (power[target] < 1)
            return {};
        Threat threat{from, target, steps, required, {}};
        for (int c = target; c != from; c = parent[c])
            threat.path.push_back(c);
        std::reverse(threat.path.begin(), threat.path.end());
        return threat;
    }
    void assess(int target, const Ids &distances, Work &stop) {
        for (int c : b.hostiles) {
            auto &cell = b.cells[c];
            if (cell.army <= 1 || distances[c] > 24 || b.tick - cell.seen > 3)
                continue;
            if (!stop.spend())
                return;
            auto t = incoming(c, target, distances);
            if (!t)
                continue;
            if (target == b.home) {
                if (cell.visible && cell.army >= 8 && t.steps <= 12 &&
                    (!approach || t.required > approach.required))
                    approach = t;
                // Several armies already inside the entrance can join or
                // arrive one command apart. Retain the second wave too.
                int second = 0;
                for (int v : b.cells[b.home].neighbors)
                    if (b.enemy(v) && v != c && std::find(t.path.begin(), t.path.end(), v) == t.path.end())
                        second += std::max(0, b.cells[v].army - 1);
                t.required += second;
                reserve = std::max(reserve, t.required);
            }
            if (t.required <= b.cells[target].army)
                continue;
            if (!worst || std::tuple{target != b.home, t.steps, -t.required} <
                              std::tuple{worst.target != b.home, worst.steps, -worst.required})
                worst = std::move(t);
        }
    }
    // Only donate from outside the threatened path. Units already on it
    // are included in required, so moving them again would double count.
    Move reinforce(Work &stop) {
        Ids exclude(b.n, 0);
        const auto &t = worst;
        for (int c : t.path)
            exclude[c] = 1;
        int shortfall = t.required - b.cells[t.target].army;
        int best = 0;
        Move partial;
        for (int i = t.steps - 1; i >= 0 && stop.spend(); --i) {
            int c = t.path[i];
            if (!b.mine(c))
                continue;
            int guard = t.target == b.home ? 1 : reserve;
            if (!gather.build(c, i + 1, guard, stop, &exclude))
                break;
            for (int k = 1; k <= gather.capacity(); ++k) {
                int gain = gather.force(k) - b.cells[c].army;
                if (gain <= best)
                    continue;
                auto p = gather.materialize(k);
                if (!b.legal(p.first()))
                    continue;
                if (gain >= shortfall && k <= i)
                    return p.first();
                best = gain;
                partial = p.first();
            }
        }
        return partial;
    }
    Move intercept(Work &stop) const {
        int best = 0;
        Move result;
        for (int i = 0; i < worst.steps && stop.spend(); ++i) {
            int tile = i ? worst.path[i - 1] : worst.from;
            if (b.mine(tile))
                continue;
            for (int c : b.cells[tile].neighbors) {
                if (!b.mine(c) || c == worst.target || b.cells[c].army <= 1)
                    continue;
                if (std::find(worst.path.begin(), worst.path.end(), c) != worst.path.end())
                    continue;
                Move m{c, tile};
                if (c == b.home && reserve > 1) {
                    m.half = true;
                    if (b.cells[c].army - b.sent(m) < reserve)
                        continue;
                }
                int strength = b.sent(m) - b.cells[tile].army;
                if (i == 0 && strength > 0)
                    return m;
                int impact = i ? strength : b.sent(m);
                if (impact > best) {
                    best = impact;
                    result = m;
                }
            }
        }
        return result;
    }
    // Interception is a simultaneous arrival problem. Search backwards
    // from each predicted meeting square. Keep the strongest stack on
    // each shortest approach, allowing a crossing of neutral terrain.
    // A unit on the projected enemy route was already counted as a
    // blocker. Moving it again cannot improve the defense.
    Move rendezvousMove(const Threat &t, Work &stop) {
        if (!t || t.steps < 2)
            return {};
        Ids blocked(b.n, 0);
        for (int tile : t.path)
            blocked[tile] = 1;
        head.resize(b.n);
        predecessor.resize(b.n);
        double high = 0.;
        Move pick;
        int incomingForce = b.cells[t.from].army;
        for (int i = 0; i < t.steps - 1 && stop.spend(); i++) {
            int point = t.path[i];
            int guard = b.projected(point, i);
            incomingForce += b.cells[point].owner == b.cells[t.from].owner ? guard - 1 : -guard - 1;
            if (incomingForce <= 0)
                break;
            int horizon = i + 1;
            int tail = 1;
            b.queue[0] = point;
            rendezvous.assign(b.n, -1);
            rendezvous[point] = 0;
            head[point] = 0;
            for (int j = 0; j < tail; j++) {
                int d = b.queue[j];
                int k = rendezvous[d] + 1;
                if (k > horizon)
                    break;
                int gain = head[d];
                if (d != point)
                    gain += b.mine(d) ? b.cells[d].army - 1 : -b.cells[d].army - 1;
                for (int c : b.cells[d].neighbors) {
                    const auto &cell = b.cells[c];
                    if (blocked[c] || c == t.from || cell.obstacle || b.enemy(c))
                        continue;
                    if (rendezvous[c] >= 0 && (rendezvous[c] != k || head[c] >= gain))
                        continue;
                    if (rendezvous[c] < 0)
                        b.queue[tail++] = c;
                    rendezvous[c] = k;
                    head[c] = gain;
                    predecessor[c] = d;
                    if (!b.mine(c) || cell.army <= 1)
                        continue;
                    int amount = cell.army - 1 + gain;
                    if (amount <= 0 || (!b.mine(d) && cell.army - 1 <= b.cells[d].army))
                        continue;
                    // Reconstruct to reject a path that would run out of
                    // troops before reaching a later donor.
                    int force = cell.army;
                    for (int v = c; v != point;) {
                        v = predecessor[v];
                        --force;
                        if (v != point)
                            force += b.mine(v) ? b.cells[v].army : -b.cells[v].army;
                        if (force <= 0)
                            break;
                    }
                    if (force <= 0)
                        continue;
                    bool wins = amount > incomingForce;
                    if (!wins && (!worst || amount < t.required - b.cells[t.target].army))
                        continue;
                    // Prefer earlier collisions with a spare turn. Interior
                    // squares are more reliable than an exact-time flank.
                    double score = (wins ? 100 : 0) + std::min(amount, incomingForce) - k - i * .5 +
                                   (k < horizon ? 2 : 0) + (b.mine(point) ? 1 : 0);
                    if (score > high) {
                        high = score;
                        pick = {c, d};
                    }
                }
            }
        }
        return pick;
    }

  public:
    int reserve = 1;
    // Estimate a mobile reserve before an unseen attack emerges. Restrict
    // the estimate to what the opponent could concentrate in this cycle.
    // A defender on a disconnected flank cannot be counted at the general.
    int strategicReserve() const {
        if (b.tick < 100 || tracker.target < 0)
            return reserve;
        const auto &us = b.scores[b.me];
        const auto &them = b.scores[tracker.target];
        bool leading = us.revenue() >= them.revenue() && us.army >= them.army;
        if (!leading && us.revenue() + 10 < them.revenue())
            return reserve;
        int peak = 0;
        for (int c : b.hostiles)
            if (b.cells[c].visible && b.homeDist[c] <= 20)
                peak = std::max(peak, b.cells[c].army - 1 - 2 * b.homeDist[c]);
        int distance = std::min(tracker.contact[b.home], tracker.goalDist[b.home]);
        distance = std::min(distance, 20);
        int pool = std::max(0, them.standing() - tracker.opponents[tracker.target].visibleStanding);
        int turn = b.tick % cycle;
        int hidden = std::min(pool, turn * (1 + them.tiles / 75) + 12) - distance * 2;
        if (!leading)
            hidden /= 2;
        int available = 0;
        for (int v : b.cells[b.home].neighbors)
            if (b.mine(v))
                available += std::max(0, b.cells[v].army - 1);
        int guard = std::max(peak, hidden) - available;
        return std::max(reserve, std::min(guard, b.cells[b.home].army));
    }
    // At an economic advantage, keep a reserve close enough to meet
    // the first unseen wave. A second wave can use the next land tick.
    Move buildReserve(Work stop) {
        if (b.tick < 100 || tracker.target < 0 || worst)
            return {};
        int p = tracker.target;
        const auto &them = b.scores[p];
        const auto &us = b.scores[b.me];
        if (b.live == 2) {
            if (us.revenue() < them.revenue() + 25 || !tracker.enemyVision[b.home])
                return {};
        } else if (us.revenue() <= them.revenue())
            return {};
        int window = std::clamp(tracker.contact[b.home], 3, 18);
        int need = std::max(0, them.standing() - tracker.opponents[p].visibleStanding);
        int visible = 0;
        for (int d : b.hostiles)
            if (b.cells[d].visible && b.cells[d].owner == p)
                visible = std::max(visible, b.cells[d].army - 1 - b.homeDist[d]);
        need = std::max(visible, need - 2 * window);
        need = std::max(need, reserve);
        if (b.cells[b.home].army >= need)
            return {};
        if (!gather.build(b.home, window, 1, stop))
            return {};
        int best = 0;
        for (int k = 1; k <= gather.capacity(); ++k)
            if (gather.force(k) > gather.force(best)) {
                best = k;
                if (gather.force(k) >= need)
                    break;
            }
        return best ? gather.materialize(best).first() : Move{};
    }
    Defense(const Board &map, const Tracker &t) : b(map), tracker(t), gather(map) {}
    const Threat &threat() const { return worst; }
    void update(Work stop) {
        reserve = 1;
        worst = {};
        approach = {};
        if (b.hostiles.empty())
            return;
        power.resize(b.n);
        parent.resize(b.n);
        assess(b.home, b.homeDist, stop);
        if (worst)
            return;
        for (int c : b.producers) {
            if (c == b.home || tracker.contact[c] > 8)
                continue;
            if (!stop.spend())
                return;
            assess(c, b.distances(c, 10), stop);
        }
    }
    Move respond(Work stop) {
        if (!worst) {
            if (!approach || approach.required <= 1 || approach.steps > 8)
                return {};
            return rendezvousMove(approach, stop);
        }
        auto attack = intercept(stop);
        if (attack && attack.to == worst.from && b.sent(attack) > b.cells[attack.to].army)
            return attack;
        if (worst.target == b.home) {
            auto meet = rendezvousMove(worst, stop);
            if (meet)
                return meet;
        }
        auto move = reinforce(stop);
        return move ? move : attack;
    }
    Move clearVision() const {
        Move best;
        double high = 0.;
        for (int d : b.hostiles) {
            auto &t = b.cells[d];
            if (!t.visible || b.ownDist[d] != 1 || b.homeDist[d] > 5)
                continue;
            for (int c : t.neighbors) {
                if (!b.mine(c) || b.cells[c].army <= 1)
                    continue;
                Move move{c, d};
                if (c == b.home && reserve > 1) {
                    // Clearing the stack removes its own reserve demand.
                    // Keep the remaining entrances covered independently.
                    int cover = 1;
                    for (int v : b.cells[b.home].neighbors)
                        if (v != d && b.enemy(v))
                            cover = std::max(cover, b.cells[v].army - 1);
                    if (cover > 1) {
                        move.half = true;
                        if (b.cells[c].army - b.sent(move) < cover)
                            continue;
                    }
                }
                int left = b.cells[c].army - b.sent(move);
                if (c == b.home && left < reserve && tracker.threat[b.home] > t.army - 1)
                    continue;
                if (b.sent(move) <= t.army)
                    continue;
                double value = (t.army + 1.) / (1 + b.homeDist[d]) + (b.homeDist[d] <= 2 ? 5 : 0);
                if (value > high) {
                    best = move;
                    high = value;
                }
            }
        }
        return best;
    }
};
} // namespace human
