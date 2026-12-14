#pragma once
#include "board.h"

namespace human {
// ArmyTracker models retrying an unfair pair of starting positions. Distances
// and scores below use only the passability hints available on the first turn.
class SpawnMap {
    const Board &board;
    Ids candidates;
    std::vector<double> scores;
    std::vector<uint8_t> blocked;
    std::vector<int> touched, depth;
    std::array<double, 15> distanceValue{};
    std::array<double, 102> threshold{};
    std::array<int, 102> accepted{};
    int current = 0, pairs = 0, sample = 0;
    bool complete = false;
    int launch = -1;
    int emergence = -1, maxReach = 0;
    Ids reachable;
    double score(int source) {
        std::array<int, 15> count{};
        int tail = 1;
        touched[0] = source;
        depth[source] = 0;
        for (int i = 0; i < tail; ++i) {
            int c = touched[i], d = depth[c] + 1;
            if (d == 15)
                break;
            for (int v : board.cells[c].neighbors)
                if (depth[v] < 0 && !blocked[v]) {
                    depth[v] = d;
                    touched[tail++] = v;
                    ++count[d];
                }
        }
        for (int i = 0; i < tail; i++)
            depth[touched[i]] = -1;
        count[1] = std::min(count[1], 3);
        double value = 0;
        for (int i = 1; i < 15; i++)
            value += count[i] * distanceValue[i];
        return value;
    }
    static double ratio(double a, double b) { return std::min(a / std::max(b, 1.), b / std::max(a, 1.)); }
    void initialize() {
        int n = board.n;
        fairness.assign(n, 0.);
        blocked.resize(n);
        depth.assign(n, -1);
        touched.resize(n);
        double value = int(std::pow(1.18, 15));
        for (int d = 1; d < 15; ++d) {
            distanceValue[d] = value;
            value /= d < 7 ? 1.18 : 1.10;
            if (d < 5)
                value /= 1.6;
        }
        for (int i = 0; i < int(threshold.size()); ++i) {
            double v = .5 + .005 * i;
            threshold[i] = .98 - v * v * v * v;
        }
        for (int c = 0; c < n; c++)
            blocked[c] = board.cells[c].obstacle || board.cells[c].city;
        for (int c = 0; c < n; c++) {
            const auto &edges = board.cells[c].neighbors;
            if (!blocked[c] && std::any_of(edges.begin(), edges.end(), [&](int v) { return !blocked[v]; }))
                candidates.push_back(c);
        }
        scores.resize(n);
    }

  public:
    std::vector<double> fairness;
    explicit SpawnMap(const Board &b) : board(b) {}
    bool ready() const { return complete; }
    void advance(Work stop) {
        if (complete)
            return;
        if (fairness.empty())
            initialize();
        if (board.players != 2 || candidates.empty() || board.tick > 10) {
            complete = true;
            return;
        }
        int count = int(candidates.size());
        for (; current < count; ++current) {
            if (current % 16 == 0 && !stop.spend(12))
                return;
            int c = candidates[current];
            scores[c] = score(c);
        }
        // Count the first passing attempt once per pair instead of scanning
        // the whole matrix for every relaxation threshold. Small maps use
        // symmetry. For large ones keep the upstream flat-index sampling.
        int total = count * count, limit = std::min(total, 1000000);
        for (; sample < limit; ++sample) {
            if (((sample & 2047) == 0 || sample % count == 0) && !stop.spend())
                return;
            int index = limit == total ? sample : int(int64_t(sample) * (total - 1) / (limit - 1));
            int a = index / count, b = index % count;
            if (limit == total && b >= a) {
                sample += (count - b) - 1;
                continue;
            }
            int c = candidates[a], v = candidates[b];
            if (board.manhattan(c, v) < 15)
                continue;
            double r = ratio(scores[c], scores[v]);
            int step = 0;
            if (r < threshold[0]) {
                step = std::clamp(int(200. * (std::sqrt(std::sqrt(.98 - r)) - .5)), 0, 100);
                while (r < threshold[step])
                    ++step;
                while (step && threshold[step - 1] <= r)
                    --step;
            }
            ++pairs;
            ++accepted[step];
        }
        int attempt = 0, passed = 0;
        double reach = 1.;
        while (threshold[attempt] > 0 && reach >= .0001) {
            passed += accepted[attempt++];
            if (pairs)
                reach *= 1. - double(passed) / pairs;
        }
        double minimum = threshold[std::max(20, attempt)];
        for (int c : candidates) {
            double r = ratio(scores[c], scores[board.home]);
            fairness[c] = std::min(1., (r - minimum) / (threshold[0] - minimum));
        }
        complete = true;
    }
    // An army first seen on turn T could have moved at most T-launch
    // squares, leaving one owned square behind per move. Re-run the flood
    // as neutral squares appear. Those squares break a hypothetical trail.
    void observeOpening() {
        if (board.players != 2 || board.tick <= 0 || board.tick >= cycle)
            return;
        const auto &enemy = board.scores[1-board.me];
        if (launch < 0 && enemy.tiles > 1)
            launch=board.tick-1;
        if (launch < 0)
            return;
        if (emergence < 0 && !board.hostiles.empty()) {
            emergence=board.hostiles.front();
            maxReach=std::min(enemy.tiles-1,board.tick-launch);
            if (launch>17 && board.tick<=launch+launch/2)
                maxReach=std::min(maxReach,launch/2);
        }
        if (emergence < 0 || maxReach <= 0)
            return;
        Ids dist(board.n, unreachable);
        board.queue[0]=emergence;
        dist[emergence]=0;
        int count=1;
        for(int i=0;i<count;++i) {
            int c=board.queue[i];
            if(dist[c]>=maxReach)break;
            for(int d:board.cells[c].neighbors) {
                auto &t=board.cells[d];
                if(dist[d]!=unreachable || t.obstacle || (t.seen>=0 && !t.seenEnemy))
                    continue;
                dist[d]=dist[c]+1;
                board.queue[count++]=d;
            }
        }
        for(int i=0;i<count;++i)
            if(eligible(board.queue[i])) {
                reachable=std::move(dist);
                break;
            }
    }
    bool eligible(int c) const {
        const auto &t = board.cells[c];
        return t.seen < 0 && !t.obstacle && !t.city && board.homeDist[c] < unreachable &&
               board.manhattan(board.home, c) >= (board.players == 2 ? 15 : 9) && fairness[c] >= -.1;
    }
    bool possible(int c) const {
        return eligible(c) && (reachable.empty() || reachable[c]!=unreachable);
    }
    std::vector<double> avoidance(const Ids &owners) const {
        std::vector<double> result(board.n,0.);
        for(int c=0;c<board.n;++c) {
            if(owners[c]>=0)
                result[c]-=.6;
            for(int d:board.cells[c].adjacent)
                if(board.cells[d].seen<0 && !board.cells[d].obstacle)
                    result[c]-=.1;
        }
        return result;
    }
    // BotTargeting._get_furthest_apart_3_enemy_general_locations
    Ids farthest() const {
        Ids targets, nearest = board.ownDist;
        for (int i = 0; i < 3; i++) {
            int best = -1;
            for (int c = 0; c < board.n; ++c)
                if (possible(c) && nearest[c] > 0 && (best < 0 || nearest[c] > nearest[best]))
                    best = c;
            if (best < 0)
                break;
            targets.push_back(best);
            auto d = board.distances(best);
            for (int c = 0; c < board.n; ++c)
                nearest[c] = std::min(nearest[c], d[c]);
        }
        return targets;
    }
    std::vector<std::vector<double>> priorities(const Ids &owners) const {
        std::vector<std::vector<double>> result;
        if(board.ffa())return {avoidance(owners)};
        if (board.players > 2) {
            // No target has been selected yet. The initial distance grid
            // is unreachable everywhere, with the FFA edge preference.
            std::vector<double> cost(board.n);
            for (int c = 0; c < board.n; c++) {
                double dx = std::max(0., std::abs(board.w * .5 - c % board.w) - .15 * board.w);
                double dy = std::max(0., std::abs(board.h * .5 - c / board.w) - .15 * board.h);
                cost[c] = unreachable - (dx + dy);
            }
            result.push_back(std::move(cost));
            return result;
        }
        Ids targets = farthest();
        if (targets.empty()) {
            int m = int(std::max_element(board.homeDist.begin(), board.homeDist.end(),
                                         [](int a, int b) {
                                             return (a < unreachable ? a : -1) < (b < unreachable ? b : -1);
                                         }) -
                        board.homeDist.begin());
            targets.push_back(m);
        }
        Ids aggregate;
        board.distances(targets, aggregate);
        result.emplace_back(aggregate.begin(), aggregate.end());
        std::vector<std::pair<int, Ids>> ranked;
        for (int target : targets) {
            auto d = board.distances(target);
            int nearby = 0;
            for (int i = 0; i < board.n; ++i)
                if (d[i] <= 7 && possible(i))
                    ++nearby;
            ranked.emplace_back(nearby, std::move(d));
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
        for (auto &r : ranked)
            result.emplace_back(r.second.begin(), r.second.end());
        for (auto &grid : result)
            for (int c = 0; c < board.n; c++)
                grid[c] -= board.homeDist[c];
        return result;
    }
};
} // namespace human
