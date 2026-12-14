#pragma once
#include "defense.h"
#include <queue>

namespace human {

// FfaKillGatherMath values a transfer after the individual halves have
// been rounded. The free pool can defend immediately, whereas at most
// one ordinary source can contribute per elapsed command.
struct KillForecast {
    const Score &enemy;
    Ids ordinary;
    int transfer, known = 0;
    KillForecast(const Score &s, const Opponent &contact) : enemy(s), transfer(s.revenue()) {
        for (int army : contact.ordinary) {
            transfer += army / 2 - 1;
            ordinary.push_back(std::max(0, army - 1));
        }
        std::sort(ordinary.rbegin(), ordinary.rend());
        if (int(ordinary.size()) > s.tiles - s.producers())
            ordinary.resize(std::max(0, s.tiles - s.producers()));
        std::partial_sum(ordinary.begin(), ordinary.end(), ordinary.begin());
        if (!ordinary.empty())
            known = std::min(std::max(0, s.standing()), ordinary.back());
    }
    int defenders(int start, int duration) const {
        int end = start + duration;
        int available =
            ordinary.empty() || duration == 0 ? 0 : ordinary[std::min(duration, int(ordinary.size())) - 1];
        return std::max(0, enemy.standing()) - known + std::min(known, available) + 1 +
               enemy.producers() * income(start, end) + enemy.tiles * (end / cycle - start / cycle);
    }
    bool certified(int start, int duration, int launch, int cost) const {
        return duration > 0 && duration <= 2 * cycle && launch - cost > defenders(start, duration);
    }
};

struct Route {
    Ids tiles;
    int enemy = 0, neutral = 0, friendly = 0, unseen = 0;
    int length() const { return std::max(0, int(tiles.size()) - 1); }
};

// Run a reverse search once per destination, sharing the resulting
// suffixes among every candidate source. During a stealth commitment a
// step through hostile vision costs more than a short hidden detour.
class Routes {
    const Board &b;
    const Tracker &tracker;
    Ids dist, next;
    using Item = std::pair<int, int>;
    std::vector<Item> queue;
    int goal = -1;

  public:
    Routes(const Board &map, const Tracker &t) : b(map), tracker(t) {}
    void build(int target, bool stealth, Work &end) {
        goal = target;
        dist.assign(b.n, std::numeric_limits<int>::max());
        next.assign(b.n, -1);
        queue.clear();
        if (goal < 0)
            return;
        dist[goal] = 0;
        queue.emplace_back(0, goal);
        int pops = 0;
        while (!queue.empty()) {
            if ((++pops & 127) == 0 && !end.spend())
                break;
            std::pop_heap(queue.begin(), queue.end(), std::greater<Item>{});
            auto [value, c] = queue.back();
            queue.pop_back();
            if (value != dist[c])
                continue;
            int edge = 100;
            if (c != goal) {
                if (b.mine(c))
                    edge -= std::min(45, 5 * std::max(0, b.cells[c].army - 1));
                else if (b.enemy(c))
                    edge += std::min(1100, 10 * b.cells[c].army) - 15;
                else
                    edge += std::min(1100, 10 * b.cells[c].army);
                if (stealth && tracker.enemyVision[c])
                    edge += 160;
            }
            for (int d : b.cells[c].neighbors) {
                if (b.cells[d].obstacle || !tracker.canAttack(d) || dist[d] <= value + edge)
                    continue;
                dist[d] = value + edge;
                next[d] = c;
                queue.emplace_back(dist[d], d);
                std::push_heap(queue.begin(), queue.end(), std::greater<Item>{});
            }
        }
    }
    Route from(int source) const {
        Route r;
        if (goal < 0 || next[source] < 0)
            return r;
        for (int c = source; c >= 0; c = next[c]) {
            r.tiles.push_back(c);
            if (b.mine(c))
                ++r.friendly;
            else if (b.enemy(c))
                ++r.enemy;
            else
                ++r.neutral;
            if (b.cells[c].seen < 0)
                ++r.unseen;
            if (c == goal)
                break;
        }
        return r;
    }
};

class Attack {
    const Board &b;
    const Tracker &tracker;
    Routes search;
    Gather gather;
    Ids exclude;
    int reserve = 1;
    struct Candidate {
        Move move;
        int turns = unreachable;
        double score = -1.e9;
        bool certain = false;
    };
    void consider(Candidate &best, int target, const Route &path, const KillForecast &defense, Plan plan) {
        int steps = plan.duration();
        int remaining = plan.force;
        int duration = steps + path.length();
        if (duration > 100)
            return;
        int routeCost = 0;
        const int player = b.cells[target].owner;
        int uncommitted =
            std::max(0, b.scores[player].standing() - tracker.opponents[player].visibleStanding);
        for (int i = 1; i <= path.length(); i++) {
            int c = path.tiles[i], from = path.tiles[i - 1];
            Move move{from, c};
            int army = b.projected(c, steps + i - 1);
            ++routeCost;
            if (from == b.home && reserve > 1) {
                move.half = true;
                if (remaining - remaining / 2 < reserve)
                    return;
                routeCost += remaining - remaining / 2 - 1;
                remaining /= 2;
            } else
                --remaining;
            if (remaining <= 0)
                return;
            if (b.mine(c))
                remaining += army;
            else {
                remaining -= army;
                if (c != target) {
                    if (b.enemy(c) && b.cells[c].owner != player)
                        return;
                    routeCost += b.enemy(c) || b.cells[c].seen < 0 ? 1 : army;
                }
            }
            if (remaining <= 0)
                return;
            if (i == 1 && steps == 0)
                plan.moves.push_back(move);
        }
        bool certain = duration == 1 || defense.certified(b.tick, duration, plan.force, routeCost);
        int reachable = uncommitted;
        for (int d : b.hostiles)
            if (d != target && b.cells[d].owner == player && b.cells[d].visible &&
                b.manhattan(d, target) <= duration &&
                std::find(path.tiles.begin(), path.tiles.end(), d) == path.tiles.end())
                reachable += std::max(0, b.cells[d].army - 1);
        bool favorable = remaining > reachable;
        if (!certain && !favorable && (b.live > 2 || duration > 4))
            return;
        if (!certain && b.live > 2 && tracker.target != player)
            return;
        double value = (certain ? 10000. : 0.) + (favorable ? 1000. : 0.) +
                       double(defense.transfer) / duration - duration;
        if (duration == 1)
            value += 100000.;
        if (value > best.score && b.legal(plan.first()))
            best = {plan.first(), duration, value, certain};
    }
    void evaluate(int enemy, Candidate &best, Work &stop) {
        int target = b.generals[enemy];
        KillForecast defense(b.scores[enemy], tracker.opponents[enemy]);
        search.build(target, false, stop);
        Ids roots;
        for (int c : b.owned) {
            if (b.manhattan(c, target) > 45)
                continue;
            bool border = false;
            for (int v : b.cells[c].neighbors)
                if (!b.mine(v) && !b.cells[v].obstacle)
                    border = true;
            if (border)
                roots.push_back(c);
            if (b.cells[c].army > 1) {
                auto path = search.from(c);
                if (!path.length())
                    continue;
                Plan solo;
                solo.force = b.cells[c].army;
                consider(best, target, path, defense, solo);
            }
            if (!stop.spend())
                return;
        }
        if (best.turns == 1 || roots.empty())
            return;
        auto rating = [&](int c) { return b.manhattan(c, target) - std::min(10, b.cells[c].army / 2); };
        int limit = std::min(10, int(roots.size()));
        std::partial_sort(roots.begin(), roots.begin() + limit, roots.end(),
                          [&](int a, int d) { return rating(a) < rating(d); });
        for (int i = 0; i < limit; ++i) {
            auto path = search.from(roots[i]);
            if (!path.length() || path.length() >= best.turns)
                continue;
            exclude.assign(b.n, 0);
            for (int c : path.tiles)
                exclude[c] = 1;
            int budget = std::min(32, best.turns - path.length());
            if (!gather.build(roots[i], budget, reserve, stop, &exclude))
                return;
            for (int k = 1; k <= gather.capacity(); ++k) {
                if (gather.force(k) <= path.length())
                    continue;
                if (!stop.spend())
                    return;
                consider(best, target, path, defense, gather.materialize(k));
            }
        }
    }

  public:
    Attack(const Board &map, const Tracker &t) : b(map), tracker(t), search(map, t), gather(map) {}
    Move kill(const Defense &guard, Work end) {
        Candidate best;
        reserve = guard.reserve;
        for (int p = 0; p < b.players; p++) {
            int target = b.generals[p];
            if (p == b.me || !b.scores[p].alive || target < 0)
                continue;
            for (int c : b.cells[target].neighbors)
                if (b.mine(c) && b.cells[c].army - 1 > b.cells[target].army)
                    return {c, target};
        }
        for (int p = 0; p < b.players && end.spend(); p++) {
            if (p == b.me || !b.scores[p].alive || b.generals[p] < 0)
                continue;
            evaluate(p, best, end);
        }
        if (guard.threat() && best.turns >= guard.threat().steps &&
            (guard.threat().target == b.home || !best.certain))
            return {};
        return best.move;
    }
};
} // namespace human
