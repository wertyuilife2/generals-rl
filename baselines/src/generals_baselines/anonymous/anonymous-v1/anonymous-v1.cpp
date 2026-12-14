// Native port of Florian Langeder's Flobot (e4b1092), Apache-2.0.
// The heap follows code42day-binary-heap's comparison and tie order (MIT).
#include "arena_policy.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

namespace flobot {
using List = std::vector<int>;
using Step = std::pair<int, int>;
struct Cell {
    int terrain = -3;
    std::int64_t army = 0;
    bool city = false, discovered = false;
    std::array<int, 4> neighbors{};
};
class Player {
    int width = 0, height = 0, size = 0, seat = 0;
    int home = -1, king = -1, last = -1, queued = 0, collectTurns = 20;
    bool infiltrating = false;
    std::vector<Cell> cells;
    std::deque<Step> orders;
    List mobile, enemies, area;

    bool valid(int c) const { return c >= 0 && c < size; }
    bool walk(int c) const {
        return valid(c) && !cells[c].city && cells[c].terrain != -2 && cells[c].terrain != -4;
    }
    bool hostile(int c) const {
        return valid(c) && cells[c].terrain >= 0 && cells[c].terrain != seat;
    }
    std::array<int, 4> offsets() const { return {-width, 1, width, -1}; }
    bool bordersFog(int c) const {
        // The original fog test indexes the raw neighbor even at a row edge.
        for (int d : offsets())
            if (!valid(c + d) || !cells[c + d].discovered)
                return true;
        return false;
    }
    std::int64_t remaining(int a, int b) const {
        return a > 0 && b > 0 && valid(a) && valid(b) ? cells[a].army - 1 - cells[b].army : 0;
    }
    void order(int a, int b) {
        if (b < 0)
            return;
        last = b;
        ++queued;
        orders.emplace_back(a, b);
    }
    void observe(const ArenaObservation &o) {
        if (cells.empty()) {
            width = o.width;
            height = o.height;
            size = width * height;
            seat = o.player;
            cells.resize(size);
            for (int c = 0; c < size; ++c)
                cells[c].neighbors = {c >= width ? c - width : -1,
                                      c % width + 1 < width ? c + 1 : -1,
                                      c + width < size ? c + width : -1, c % width ? c - 1 : -1};
        }
        mobile.clear();
        enemies.clear();
        std::array<int, 8> generals;
        generals.fill(-1);
        for (int c = 0; c < size; ++c) {
            auto &v = cells[c];
            v.city = o.visible[c] && o.structure[c] == 1;
            v.army = o.visible[c] ? o.army[c] : 0;
            v.terrain = o.visible[c] ? (o.terrain[c] == 1 ? -2 : std::max<int>(-1, o.owner[c]))
                                     : (o.fog_obstacles[c] ? -4 : -3);
            if (v.terrain >= 0) {
                v.discovered = true;
                if (v.terrain == seat) {
                    if (v.army > 1)
                        mobile.push_back(c);
                } else
                    enemies.push_back(c);
                if (o.structure[c] == 2)
                    generals[v.terrain] = c;
            }
        }
        generals[seat] = o.general_pos;
        for (int c : generals)
            if (c >= 0) {
                if (home < 0)
                    home = c;
                else if (c != home)
                    king = c;
            }
    }
    List path(int start, const List &ends) const {
        if (!valid(start) || ends.empty())
            return {};
        std::vector<char> target(size), closed(size);
        for (int c : ends)
            if (valid(c))
                target[c] = 1;
        std::vector<std::int64_t> g(size, std::numeric_limits<std::int64_t>::max());
        List parent(size, -1), heap{0, start};
        g[start] = 0;
        auto smaller = [&](int a, int b) {
            return g[a] == g[b] ? cells[a].army > cells[b].army : g[a] < g[b];
        };
        auto down = [&](int i) {
            while (2 * i < int(heap.size())) {
                int j = 2 * i;
                if (j + 1 < int(heap.size()) && smaller(heap[j + 1], heap[j]))
                    ++j;
                if (!smaller(heap[j], heap[i]))
                    break;
                std::swap(heap[i], heap[j]);
                i = j;
            }
        };
        while (heap.size() > 1) {
            int a = heap[1];
            heap[1] = heap.back();
            heap.pop_back();
            down(1);
            if (target[a]) {
                List result;
                for (int c = a; c >= 0; c = parent[c])
                    result.push_back(c);
                std::reverse(result.begin(), result.end());
                return result;
            }
            closed[a] = 1;
            for (int b : cells[a].neighbors) {
                if (!walk(b) || closed[b])
                    continue;
                auto cost = g[a] + 1 +
                            (hostile(b)               ? cells[b].army
                             : cells[b].terrain == -1 ? 1
                                                      : 0);
                if (cost >= g[b])
                    continue;
                bool fresh = parent[b] < 0;
                parent[b] = a;
                g[b] = cost;
                if (fresh) {
                    heap.push_back(b);
                    for (int i = int(heap.size()) - 1; i > 1 && smaller(heap[i], heap[i / 2]);
                         i /= 2)
                        std::swap(heap[i], heap[i / 2]);
                } else {
                    for (int i = int(heap.size()) / 2; i > 0; --i)
                        down(i);
                }
            }
        }
        return {};
    }
    void firstWave() {
        List distance(size, -1), parent(size, -1), queue{home};
        distance[home] = 0;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            int a = queue[i];
            if (distance[a] == 13)
                break;
            for (int b : cells[a].neighbors)
                if (walk(b) && distance[b] < 0) {
                    distance[b] = distance[a] + 1;
                    parent[b] = a;
                    queue.push_back(b);
                }
        }
        int depth = distance[queue.back()], target = -1, best = -1;
        for (auto it = queue.rbegin(); it != queue.rend() && distance[*it] == depth; ++it) {
            int x = *it % width, y = *it / width;
            int weight = std::min(x, width - 1 - x) * std::min(y, height - 1 - y);
            if (weight > best) {
                target = *it;
                best = weight;
            }
        }
        List route;
        for (int a = target; a != home && a >= 0; a = parent[a])
            route.push_back(a);
        int from = home;
        for (auto it = route.rbegin(); it != route.rend(); ++it) {
            order(from, *it);
            from = *it;
        }
        // constructDijkstraPath appends one raw index after its move objects.
        // The JS bot counts that command; the adapter then discards it.
        if (!route.empty()) {
            ++queued;
            last = -1;
        }
    }
    void discover() {
        // The recursive JS search revisits the identical board at every depth.
        // A visible opponent gives undefined, activating JS's default weight of zero.
        List score(size), next(size);
        List dest(size);
        for (int t = 0; t < 6; ++t) {
            for (int c = 0; c < size; ++c) {
                int best = -1;
                int to = c;
                for (int b : cells[c].neighbors)
                    if (walk(b)) {
                        int val = (cells[b].terrain < 0 ? 1 : 0) + score[b];
                        if (val >= best) {
                            best = val;
                            to = b;
                        }
                    }
                if (score[c] >= best) {
                    best = score[c];
                    to = c;
                }
                next[c] = best;
                dest[c] = to;
            }
            score.swap(next);
        }
        int from = -1;
        int best = -1;
        for (int a : mobile)
            if (score[a] >= best) {
                best = score[a];
                from = a;
            }
        if (from >= 0)
            order(from, dest[from]);
    }
    void collect() {
        std::vector<char> on(size);
        for (int i : area)
            on[i] = 1;
        int a = -1;
        for (int c : mobile)
            if (!on[c] && (a < 0 || cells[c].army > cells[a].army))
                a = c;
        if (a >= 0) {
            auto route = path(a, area);
            if (route.size() > 1)
                order(a, route[1]);
        }
    }
    void spread() {
        struct Options {
            int from;
            List targets;
        };
        std::vector<Options> pending;
        for (int c : mobile) {
            Options opt{c, {}};
            for (int b : cells[c].neighbors)
                if (valid(b) && cells[b].terrain == -1 && !cells[b].city)
                    opt.targets.push_back(b);
            if (!opt.targets.empty())
                pending.push_back(std::move(opt));
        }
        while (!pending.empty()) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const Options &a, const Options &b) {
                                 return a.targets.size() < b.targets.size();
                             });
            auto opt = std::move(pending.front());
            pending.erase(pending.begin());
            if (opt.targets.empty())
                continue;
            int b = opt.targets.front();
            order(opt.from, b);
            for (auto &other : pending)
                other.targets.erase(std::remove(other.targets.begin(), other.targets.end(), b),
                                    other.targets.end());
        }
    }
    void infiltrate() {
        int a = last, b = -1;
        if (!valid(a) || cells[a].terrain != seat) {
            infiltrating = false;
            return;
        }
        for (int d : offsets()) {
            int c = a + d;
            if (hostile(c) && bordersFog(c) && (b < 0 || cells[c].army < cells[b].army))
                b = c;
        }
        if (b < 0) {
            List ends;
            for (int c : enemies)
                if (bordersFog(c))
                    ends.push_back(c);
            auto route = path(a, ends);
            if (route.size() > 1)
                b = route[1];
        }
        auto left = remaining(a, b);
        if (b < 0 || left <= 1)
            infiltrating = false;
        if (b >= 0 && left >= 1)
            order(a, b);
    }
    bool finishAttack() {
        int highest = -1, count = 0;
        std::int64_t sum = 0;
        for (int c : cells[king].neighbors)
            if (valid(c) && cells[c].terrain == seat) {
                // Upstream tests bot.turn (undefined), so nextTurnArmyGain is one.
                if (cells[c].army - 1 > cells[king].army + 1) {
                    order(c, king);
                    infiltrating = false;
                    return true;
                }
                if (cells[c].army > 1) {
                    ++count;
                    sum += cells[c].army - 1;
                    if (highest < 0 || cells[c].army > cells[highest].army)
                        highest = c;
                }
            }
        if (count > 1 && sum > cells[king].army) {
            order(highest, king);
            return true;
        }
        return false;
    }
    void rush() {
        if (finishAttack())
            return;
        if (infiltrating) {
            auto route = path(last, {king});
            if (route.size() <= 2 || remaining(route[0], route[1]) <= 1)
                infiltrating = false;
            if (route.size() > 2)
                order(route[0], route[1]);
        } else if (collectTurns > 0) {
            area = path(home, {king});
            if (!area.empty())
                area.pop_back();
            collect();
            --collectTurns;
        } else {
            bool launch = collectTurns == 0;
            int a = launch ? home : last;
            auto route = path(a, {king});
            if (route.size() > 2)
                order(a, route[1]);
            else
                collectTurns = 20;
            if (launch)
                collectTurns = -1;
        }
    }
    void strategy(int tick) {
        if (king >= 0) {
            rush();
            return;
        }
        if (infiltrating) {
            infiltrate();
            return;
        }
        if (tick % 50 == 0 && (tick <= 200 || enemies.empty())) {
            spread();
            return;
        }
        if (tick < 50) {
            if (tick == 24)
                firstWave();
            else if (tick > 24 && queued == 0)
                discover();
            return;
        }
        if (!enemies.empty() && area.size() > 1 && (tick + 9 + int(area.size())) % 50 == 0) {
            infiltrating = area.size() == 2;
            int a = area.front();
            area.erase(area.begin());
            order(a, area.front());
        } else {
            int target = -1;
            for (int c : enemies)
                if (bordersFog(c) && (target < 0 || cells[c].army <= cells[target].army))
                    target = c;
            area = target < 0 ? List{home} : path(home, {target});
            if (!queued)
                collect();
        }
    }

  public:
    std::int64_t act(const ArenaObservation &o) {
        observe(o);
        if (home < 0)
            return 0;
        queued = std::max(0, queued - 1);
        strategy(int(o.tick));
        while (!orders.empty()) {
            auto [a, b] = orders.front();
            orders.pop_front();
            if (!valid(a) || !valid(b) || cells[a].terrain != seat || cells[a].army < 2 ||
                cells[b].terrain == -2)
                continue;
            for (int d = 0; d < 4; ++d)
                if (cells[a].neighbors[d] == b)
                    return arena_move(a, d);
        }
        return 0;
    }
};
} // namespace flobot
extern "C" void *arena_create(int, std::uint64_t, const char *) { return new flobot::Player; }
extern "C" std::int64_t arena_act(void *p, const ArenaObservation *o) {
    return static_cast<flobot::Player *>(p)->act(*o);
}
extern "C" void arena_destroy(void *p) { delete static_cast<flobot::Player *>(p); }
