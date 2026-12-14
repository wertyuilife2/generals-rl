// The launch-segment search and plan evaluator follow EarlyExpandUtils and
// the previous anonymous_expansion native implementation. See LICENSE.txt.
#pragma once
#include "spawn.h"
namespace human {
using Prio = std::array<double, 10>;
using Value = std::array<double, 5>;
struct Node {
    int tile, parent, depth;
    Prio priority;
};
class LaunchSearch {
    const Board &board;
    const std::vector<Cell> &cells;
    std::vector<Node> nodes;
    Ids heap;

  public:
    // Tile hashes are their nonnegative board indices. Fractional FFA
    // rewards must be accumulated in the reference set's slot order.
    // A first-cycle plan contains at most one new cell per command plus
    // the general. Its set therefore only grows from 8 to 32 to 128 slots.
    static void tileSetOrder(Ids &plan) {
        std::array<int,128> slots;
        int size=8,used=0;
        std::fill_n(slots.begin(),size,-1);
        auto insert=[&](int c) {
            unsigned mask=size-1;
            unsigned perturb=unsigned(c), index=perturb&mask;
            while(true) {
                unsigned end=index+9<=mask?index+9:index;
                for(unsigned pos=index;pos<=end;++pos) {
                    if(slots[pos]<0) {
                        slots[pos]=c;
                        return;
                    }
                }
                perturb>>=5;
                index=(index*5+1+perturb)&mask;
            }
        };
        if(plan.size()>cycle+1)return;
        for(int c:plan) {
            insert(c);
            if(++used*5<(size-1)*3)continue;
            std::array<int,32> prior;
            std::copy_n(slots.begin(),size,prior.begin());
            size*=4;
            std::fill_n(slots.begin(),size,-1);
            for(int i=0;i<size/4;++i)
                if(prior[i]>=0)insert(prior[i]);
        }
        plan.clear();
        for(int i=0;i<size;++i)
            if(slots[i]>=0)plan.push_back(slots[i]);
    }

    explicit LaunchSearch(const Board &map) : board(map), cells(map.cells) {}
    // With debugging disabled, upstream's capture simulation returns the
    // count of distinct visited tiles plus a bonus for captured enemy tiles.
    // Army changes within that simulation only feed diagnostic messages.
    std::tuple<double, int, double, double> evaluate(int turn, int launch, const std::vector<Ids> &paths,
                                                     const Ids &plan, const Ids &owned,
                                                     const Ids &captureStart, const Ids &dist,
                                                     const std::vector<double> &weight) const {
        std::vector<unsigned char> mask(cells.size(), 0);
        enum { Owned = 1, Visible = 2, Planned = 4, Reached = 8, Captured = 16 };
        for (int i : owned) {
            mask.at(i) |= Owned | Visible;
            for (int j : cells[i].adjacent)
                mask[j] |= Visible;
        }
        Ids queue;
        for (int i : plan) {
            mask.at(i) |= Visible | Planned;
            if (!cells[i].wall) {
                mask[i] |= Reached;
                queue.push_back(i);
            }
        }
        double sumWeight = 0, sumDist = 0, visibility = 0;
        for (int i : plan) {
            sumWeight += weight[i];
            sumDist += dist[i];
            for (int j : cells[i].adjacent)
                if (!(mask[j] & Visible)) {
                    mask[j] |= Visible;
                    if (!cells[j].obstacle)
                        visibility += std::max(0., 8. - weight[j]);
                }
        }
        int available = 0;
        size_t head = 0;
        for (int depth = 0; depth <= 3; ++depth) {
            size_t end = queue.size();
            while (head < end) {
                int i = queue[head++];
                if (!(mask[i] & (Planned | Owned)) && cells[i].openNeutral() && cells[i].army == 0)
                    ++available;
                if (depth < 3)
                    for (int j : cells[i].neighbors)
                        if (!cells[j].obstacle && !(mask[j] & Reached)) {
                            mask[j] |= Reached;
                            queue.push_back(j);
                        }
            }
        }
        int captured = 0, enemy = 0;
        if (!paths.empty()) {
            for (int i : captureStart) {
                mask.at(i) |= Captured;
                ++captured;
            }
            size_t first = 0;
            if (launch != -1) {
                while (first + 1 < paths.size() && paths[first].empty())
                    ++first;
                turn = std::max(turn, launch);
            }
            for (size_t p = first; p < paths.size() && turn <= 50; ++p) {
                const auto &route = paths[p];
                if (route.empty()) {
                    ++turn;
                    continue;
                }
                for (size_t step = 1; step < route.size() && turn <= 50; ++step, ++turn) {
                    int i = route[step];
                    if (!(mask.at(i) & Captured)) {
                        ++captured;
                        const auto &tile = cells[i];
                        if (tile.owner >= 0 && tile.owner != board.me)
                            ++enemy;
                        mask[i] |= Captured;
                    }
                }
            }
        }
        return {captured + 1.2 * enemy, available + static_cast<int>(visibility), -sumWeight, sumDist};
    }
    // Each forced-revisit count has its own heap and limit on inward
    // transitions. Combining heaps changes the order in which the first
    // 500 transitions are accepted, including ties on empty tiles.
    Ids segment(int start, int army, int turns, int waste, const Ids &dist,
                const std::vector<double> &weight, const Ids &owned, const Ids &skip,
                int maxNodes, int &visitedNodes, Work &stop) {
        visitedNodes = 0;
        if (army <= 1)
            return {};
        std::vector<char> seen(cells.size()), excluded(cells.size());
        for (int i : owned)
            seen.at(i) = true;
        for (int i : skip)
            excluded.at(i) = true;
        nodes.clear();
        nodes.push_back({start, -1, 0, {0, 0, -1000, 0, 0, 0, 0, 0, double(army), double(waste)}});
        heap.assign(1, 0);
        auto chain = [&](int node) {
            Ids result;
            for (; node >= 0; node = nodes[node].parent)
                result.push_back(node);
            std::reverse(result.begin(), result.end());
            return result;
        };
        // Python's tuple order stops at unequal tile objects even when their
        // armies compare equal. heapq also chooses the right child on a tie.
        auto less = [&](int a, int b) {
            const auto &x = nodes[a], &y = nodes[b];
            if (x.priority != y.priority)
                return x.priority < y.priority;
            if (x.depth != y.depth)
                return x.depth < y.depth;
            if (x.tile != y.tile)
                return cells[x.tile].army < cells[y.tile].army;
            if (x.parent < 0 || y.parent < 0)
                return false;
            int xp = nodes[x.parent].tile, yp = nodes[y.parent].tile;
            if (xp != yp)
                return cells[xp].army < cells[yp].army;
            auto left = chain(a), right = chain(b);
            for (size_t i = 0; i < left.size(); ++i) {
                const auto &l = nodes[left[i]], &r = nodes[right[i]];
                if (l.tile != r.tile)
                    return cells[l.tile].army < cells[r.tile].army;
                if (l.priority != r.priority)
                    return l.priority < r.priority;
            }
            return false;
        };
        auto rise = [&](int pos) {
            int item = heap[pos];
            while (pos > 0) {
                int parent = (pos - 1) / 2;
                if (!less(item, heap[parent]))
                    break;
                heap[pos] = heap[parent];
                pos = parent;
            }
            heap[pos] = item;
        };
        int loops = 0, iterations = 0, best = -1;
        Value bestValue{};
        while (!heap.empty()) {
            ++iterations;
            // Keep the check cadence of the original segment search.
            if (((iterations & 128) == 0 && iterations > maxNodes) || !stop.spend()) {
                visitedNodes = -1;
                break;
            }
            visitedNodes = iterations;
            int index = heap[0], tail = heap.back();
            heap.pop_back();
            if (!heap.empty()) {
                int pos = 0;
                for (int child = 1; child < int(heap.size()); child = 2 * pos + 1) {
                    if (child + 1 < int(heap.size()) && !less(heap[child], heap[child + 1]))
                        ++child;
                    heap[pos] = heap[child];
                    pos = child;
                }
                heap[pos] = tail;
                rise(pos);
            }
            const Node current = nodes[index];
            const Prio &p = current.priority;
            const int here = current.tile;
            if (p[5] != current.depth && p[3] != 0 && !seen[here] && !board.mine(here)) {
                Value value{-p[3], -std::abs(p[5] - p[9]), -p[6], p[1], -weight[here] - p[4] / 3.};
                if (best < 0 || value > bestValue) {
                    best = index;
                    bestValue = value;
                }
            }
            if (current.depth >= turns)
                continue;
            int parent = current.parent < 0 ? -1 : nodes[current.parent].tile;
            for (int next : cells[here].neighbors) {
                const Cell &c = cells[next];
                if (next == parent || c.obstacle || c.general)
                    continue;
                double caps = p[3], repeats = p[5], forced = p[9], left = p[8], near = p[6], adj = -p[4];
                if (seen[next])
                    ++repeats;
                else {
                    if (c.owner == -1)
                        --caps;
                    else if (c.owner != board.me) {
                        caps -= 2.05;
                        --repeats;
                        --forced;
                        left -= c.army;
                    } else {
                        left += c.army;
                        ++repeats;
                    }
                    --left;
                }
                double avoidance = std::abs(forced - repeats);
                double d = dist[next];
                if (d > 1 && d < 5) {
                    double adjust = 0;
                    auto eligible = [&](int t) {
                        const auto &a = cells[t];
                        return !a.obstacle && a.owner == -1 && !seen[t] && t != here && t != parent &&
                               (!a.general || t == start);
                    };
                    for (int t : c.neighbors)
                        if (eligible(t)) {
                            int count = 0;
                            for (int n : cells[t].neighbors)
                                if (n != next && eligible(n))
                                    ++count;
                            constexpr std::array<double, 4> rewards{-0.3, 0., 0.1, 0.2};
                            adjust += rewards.at(count);
                        }
                    adj += adjust;
                    avoidance -= adjust;
                }
                if (left > 4)
                    for (int t : c.neighbors)
                        if (!seen[t] && cells[t].openNeutral()) {
                            if (dist[t] >= d)
                                ++adj;
                            if (dist[t] > d)
                                ++adj;
                        }
                if (d < 4 && !seen[next]) {
                    ++near;
                    ++avoidance;
                }
                double maxDist = std::max(p[7], d);
                if (excluded[next] || repeats > forced)
                    continue;
                if (maxDist > d) {
                    ++loops;
                    if (maxDist > 5 || loops > 500)
                        continue;
                }
                bool cycle = false;
                for (int k = index; k >= 0; k = nodes[k].parent)
                    if (nodes[k].tile == next) {
                        cycle = true;
                        break;
                    }
                if (cycle || left <= 0)
                    continue;
                nodes.push_back(
                    {next,
                     index,
                     current.depth + 1,
                     {avoidance, d, weight[next], caps, -adj, repeats, near, maxDist, left, forced}});
                heap.push_back(int(nodes.size() - 1));
                rise(int(heap.size() - 1));
            }
        }
        Ids result;
        for (int k : chain(best))
            result.push_back(nodes[k].tile);
        return result;
    }
};
} // namespace human
