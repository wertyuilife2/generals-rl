#pragma once
#include "defense.h"
#include <functional>

namespace human {

// BotStealthAllIn charges three extra turns for each turn of warning.
// Two labels per square distinguish approach in fog from movement after
// first sight. The latter remains exposed even if it leaves vision again.
class Hunt {
    const Board &b;
    const Tracker &tracker;
    struct Label {
        int cost = unreachable, force = 0, steps = 0, parent = -1;
    };
    using Item = std::tuple<int, int, int>;
    std::vector<Label> labels;
    std::vector<Item> queue;
    Ids path;
    int victim = -1, expected = -1, last = -1;
    bool revealed(int c, int goal) const {
        return std::abs(c % b.w - goal % b.w) <= 1 && std::abs(c / b.w - goal / b.w) <= 1;
    }
    int defenseAt(int c, int steps) const {
        int p = tracker.target;
        int fog = std::max(1, b.scores[p].standing() - tracker.opponents[p].visibleStanding);
        int strength = fog;
        for (int v : b.hostiles) {
            auto &t = b.cells[v];
            if (t.visible && t.owner == p && t.army >= 3 && b.manhattan(v, c) <= steps)
                strength += t.army - 1;
        }
        return strength;
    }
    bool usable(int c, int reserve) const {
        return b.mine(c) && b.cells[c].army > 1 && (c != b.home || reserve <= 1);
    }
    Move advance(int reserve) {
        if (path.size() < 2 || victim != tracker.target || last != b.tick - 1)
            return {};
        if (b.generals[victim] >= 0 && expected != b.generals[victim])
            return {};
        if (b.cells[expected].visible && !b.cells[expected].general)
            return {};
        int current = path.back();
        if (!usable(current, reserve))
            return {};
        int force = b.cells[current].army;
        for (int k = int(path.size()) - 2; k >= 0; k--) {
            int c = path[k];
            if (b.cells[c].obstacle || !tracker.canAttack(c))
                return {};
            force += b.mine(c) ? b.cells[c].army - 1 : -b.cells[c].army - 1;
            if (force <= 0)
                return {};
        }
        int next = path[path.size() - 2];
        if (!b.mine(next) && tracker.threat[next] >= b.cells[current].army - 1 - b.cells[next].army)
            return {};
        path.pop_back();
        last = b.tick;
        return {current, next};
    }
    void route(int start, bool forced, int maxTurns, Work &stop, double &best) {
        labels.assign(2 * b.n, {});
        queue.clear();
        queue.emplace_back(0, -b.cells[start].army, start);
        labels[start] = {0, b.cells[start].army, 0, -1};
        int visits = 0;
        while (!queue.empty()) {
            if ((++visits & 63) == 0 && !stop.spend())
                return;
            std::pop_heap(queue.begin(), queue.end(), std::greater<Item>{});
            auto [cost, negArmy, id] = queue.back();
            queue.pop_back();
            const auto label = labels[id];
            if (cost != label.cost || negArmy != -label.force)
                continue;
            int c = id % b.n;
            for (int i = 0; i < int(tracker.hypotheses.size()); i++) {
                int goal = tracker.hypotheses[i];
                if (!revealed(c, goal) || b.cells[goal].seen >= 0 || !label.steps)
                    continue;
                double required = 1.2 * defenseAt(goal, label.steps) + 2;
                if (label.force < required && (!forced || label.force <= label.steps / 2 + 2))
                    continue;
                double rating = (label.force >= required ? 100 : 0) - cost - i * 2 + .1 * label.force;
                if (rating <= best)
                    continue;
                best = rating;
                path.clear();
                for (int v = id; v >= 0; v = labels[v].parent)
                    path.push_back(v % b.n);
                expected = goal;
            }
            if (label.steps >= maxTurns || label.force <= 1)
                continue;
            for (int d : b.cells[c].neighbors) {
                const auto &t = b.cells[d];
                if (t.obstacle || !tracker.canAttack(d) || d == b.home)
                    continue;
                bool exposed = id >= b.n || tracker.enemyVision[d];
                int dest = d + (exposed ? b.n : 0);
                int price = cost + 1 + (id >= b.n ? 3 : 0);
                if (labels[dest].cost < price)
                    continue;
                int force = label.force - 1 + (b.mine(d) ? t.army : -t.army);
                if (force <= 0 || (!b.mine(d) && force <= tracker.threat[d]))
                    continue;
                if (labels[dest].cost == price && labels[dest].force >= force)
                    continue;
                // The visibility transition could otherwise reuse a donor
                // already collected on the hidden prefix.
                if (exposed && labels[d].cost < unreachable) {
                    bool repeat = false;
                    for (int v = id; v >= 0; v = labels[v].parent)
                        if (v % b.n == d) {
                            repeat = true;
                            break;
                        }
                    if (repeat)
                        continue;
                }
                labels[dest] = {price, force, label.steps + 1, id};
                queue.emplace_back(price, -force, dest);
                std::push_heap(queue.begin(), queue.end(), std::greater<Item>{});
            }
        }
    }

  public:
    Hunt(const Board &map, const Tracker &t) : b(map), tracker(t) {}
    Move next(int reserve, bool forced, int maxTurns, Work stop) {
        if (tracker.target < 0 || tracker.hypotheses.empty() || b.generals[tracker.target] >= 0)
            return {};
        if (auto move = advance(reserve))
            return move;
        path.clear();
        Ids sources;
        for (int c : b.mobile)
            if (usable(c, reserve) && b.cells[c].army >= 5)
                sources.push_back(c);
        int count = std::min(4, int(sources.size()));
        std::partial_sort(sources.begin(), sources.begin() + count, sources.end(),
                          [&](int a, int d) { return b.cells[a].army > b.cells[d].army; });
        double best = -1.e9;
        for (int i = 0; i < count && stop.spend(); i++)
            route(sources[i], forced, maxTurns, stop, best);
        if (path.size() < 2)
            return {};
        victim = tracker.target;
        last = b.tick - 1;
        return advance(reserve);
    }
};
} // namespace human
