#pragma once
// Observation-only baseline policies implementing the standard arena_policy.h ABI 2.
// No engine state, map seed, or privileged topology; deterministic C++ SplitMix64 PRNG.
#include "arena_policy.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifndef BASELINE_KIND
#define BASELINE_KIND 0
#endif

namespace generals_baseline {

using i64 = std::int64_t;
using wide = __int128;

constexpr int EMPTY = -1, UNKNOWN_OWNER = -3, UNKNOWN = 255, MOUNTAIN = 1, CITY = 1, GENERAL = 2;
enum Strategy { MERGE, EXPLORE, ATTACK, EXPAND, CAPTURE, GATHER, FORTIFY };

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed + 0x9e3779b97f4a7c15ULL) {}
    std::uint64_t next64() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint32_t next32() { return static_cast<std::uint32_t>(next64() >> 32); }
    double uniform() { return static_cast<double>(next64() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Config {
    int max_sources = 6;
    int max_attempts = 12;
    int lifetime = 20;
    int memory_ttl = 50;
    double temperature = 0.5;
    double weights[3] = {0.5, 0.8, 1.5};
};

inline Config config_for(int kind) {
    switch (kind) {
        case 1: return {6, 12, 25, 50, 0.6, {1.5, 1.2, 0.5}};  // expansion
        case 2: return {6, 12, 15, 50, 0.7, {1.5, 1.0, 0.3}};  // defensive
        case 3: return {6, 12, 20, 50, 0.5, {0.5, 0.8, 1.5}};  // random
        default: return {6, 12, 20, 50, 0.5, {0.5, 0.8, 1.5}}; // aggressive
    }
}

struct Candidate {
    int source, target, strategy;
    double score;
};

inline bool better(const Candidate &a, const Candidate &b) {
    return a.score > b.score || (a.score == b.score && a.target < b.target);
}

inline wide movable(wide army, bool half) {
    return std::max<wide>(0, half ? army / 2 : army - 1);
}

inline int choose(Rng &rng, const double *scores, int count, double temperature, double *probabilities) {
    if (count == 1) {
        rng.uniform();
        return 0;
    }
    double maximum = *std::max_element(scores, scores + count), sum = 0.0;
    const double inv_temp = 1.0 / std::max(temperature, 1e-6);
    for (int i = 0; i < count; ++i) {
        double weight = std::exp(std::max(-700.0, std::min(0.0, (scores[i] - maximum) * inv_temp)));
        probabilities[i] = weight;
        sum += weight;
    }
    double cumulative = 0.0;
    for (int i = 0; i < count; ++i) {
        probabilities[i] /= sum;
        cumulative += probabilities[i];
        probabilities[i] = cumulative;
    }
    double draw = rng.uniform();
    for (int i = 0; i < count; ++i) {
        if (draw < probabilities[i] / cumulative)
            return i;
    }
    return count - 1;
}

class Policy {
public:
    int kind, pid;
    Config cfg;
    Rng rng;
    int h = 0, w = 0, n = 0, strategy = MERGE;
    i64 path_tick = 0, pending = 0;

    std::vector<std::uint8_t> terrain, structure;
    std::vector<std::int16_t> owner;
    std::vector<int> path, route;
    std::vector<i64> army, seen;
    std::vector<std::array<int, 4>> graph;

    // Reusable per-seat scratch buffers.
    std::vector<int> owned, sources, attacks, cities, frontiers, cellX, cellY, searchParent, searchQueue;
    std::vector<std::uint32_t> searchStamp, unknownStamp;
    std::uint32_t searchStampId = 0, unknownStampId = 0;
    std::vector<i64> threats;
    std::vector<double> sourceScores, sourceProbabilities, friendlyValue;
    std::vector<std::uint8_t> explorable, unknownNeighbors, choiceUsed;
    std::vector<Candidate> choices;

    Policy(int k, int p, std::uint64_t seed) : kind(k), pid(p), cfg(config_for(k)), rng(seed) {}

    void apply_receipt(const ArenaObservation &o) {
        if (!pending || kind == 3) {
            pending = 0;
            return;
        }
        if (o.previous) {
            const auto &r = *o.previous;
            if (r.player == pid && r.action == pending) {
                if (r.valid && r.target_owned && path.size() >= 2 &&
                    path[0] == r.source && path[1] == r.target) {
                    path.erase(path.begin());
                    if (path.size() < 2) path.clear();
                } else {
                    path.clear();
                }
            }
        } else {
            if (path.size() >= 2 && o.owner[path[1]] == pid && o.owner[path[0]] == pid && o.army[path[0]] == 1) {
                path.erase(path.begin());
                if (path.size() < 2) path.clear();
            } else {
                path.clear();
            }
        }
        pending = 0;
    }

    template <bool CollectSources = false>
    void remember(const ArenaObservation &o) {
        if constexpr (CollectSources) sources.clear();
        if (h != o.height || w != o.width) {
            h = o.height;
            w = o.width;
            n = h * w;
            terrain.assign(n, UNKNOWN);
            structure.assign(n, UNKNOWN);
            owner.assign(n, UNKNOWN_OWNER);
            army.assign(n, -1);
            seen.assign(n, -1);
            path.clear();
            graph.resize(n);
            cellX.resize(n);
            cellY.resize(n);
            explorable.resize(n);
            frontiers.resize(n);
            threats.resize(n);
            friendlyValue.resize(n);
            searchParent.resize(n);
            searchStamp.assign(n, 0);
            searchStampId = 0;
            searchQueue.reserve(n);
            unknownNeighbors.resize(n);
            unknownStamp.assign(n, 0);
            unknownStampId = 0;
            for (int c = 0; c < n; ++c) {
                cellX[c] = c % w;
                cellY[c] = c / w;
                graph[c] = {c >= w ? c - w : -1, cellX[c] < w - 1 ? c + 1 : -1,
                            c < n - w ? c + w : -1, cellX[c] ? c - 1 : -1};
            }
        }
        for (int c = 0; c < n; ++c) {
            if constexpr (CollectSources) {
                if (o.owner[c] == pid && o.army[c] > 1) sources.push_back(c);
            }
            if (o.visible[c]) {
                terrain[c] = o.terrain[c];
                structure[c] = o.structure[c];
                owner[c] = o.owner[c];
                army[c] = o.army[c];
                seen[c] = o.tick;
            } else if (owner[c] != UNKNOWN_OWNER || army[c] != -1) {
                if ((o.tick - seen[c] > cfg.memory_ttl && structure[c] != GENERAL) || owner[c] == pid)
                    owner[c] = UNKNOWN_OWNER;
                army[c] = -1;
                if (owner[c] >= 0 && owner[c] < o.players && !o.alive[owner[c]]) {
                    owner[c] = UNKNOWN_OWNER;
                    if (structure[c] == GENERAL) structure[c] = CITY;
                }
            }
        }
    }

    bool half(int s, int source, int target, const ArenaObservation &o) const {
        if (kind == 1) return s == EXPAND && o.owner[target] == EMPTY && o.army[source] > 6;
        if (kind == 2) return (s == EXPAND && o.owner[target] == EMPTY) || (s == FORTIFY && o.army[source] > 10);
        return false;
    }

    i64 safe(int source, int target, int s, const ArenaObservation &o) const {
        int direction = -1;
        for (int d = 0; d < 4; ++d) {
            if (graph[source][d] == target) direction = d;
        }
        if (direction < 0 || o.owner[source] != pid || o.army[source] < 2 || o.terrain[target] == MOUNTAIN)
            return 0;
        bool mode = half(s, source, target, o);
        if (o.owner[target] != pid && o.owner[target] != EMPTY && o.owner[target] != UNKNOWN_OWNER &&
            movable(o.army[source], mode) <= o.army[target])
            return 0;
        return arena_move(source, direction, mode);
    }

    i64 follow(const ArenaObservation &o) {
        if (path.size() < 2 || o.tick - path_tick >= cfg.lifetime) {
            path.clear();
            return 0;
        }
        int target = path.back(), destination = owner[target];
        bool invalid =
            (strategy == ATTACK && (destination < 0 || destination == pid)) ||
            (strategy == CAPTURE && (destination == pid || structure[target] != CITY)) ||
            ((strategy == EXPLORE || strategy == EXPAND) && destination != EMPTY && destination != UNKNOWN_OWNER) ||
            ((strategy == MERGE || strategy == GATHER || strategy == FORTIFY) && destination != pid);
        if (invalid) {
            path.clear();
            return 0;
        }
        i64 action = safe(path[0], path[1], strategy, o);
        if (!action) path.clear();
        return action;
    }

    std::vector<Candidate> &candidates(const ArenaObservation &o) {
        owned.clear();
        sources.clear();
        attacks.clear();
        cities.clear();
        choices.clear();
        int expansionCount = 0;
        for (int c = 0; c < n; ++c) {
            if (o.owner[c] == pid) {
                owned.push_back(c);
                if (o.army[c] > 1) sources.push_back(c);
                frontiers[c] = 0;
                std::uint64_t threat = 0;
                for (int target : graph[c]) {
                    if (target >= 0 && terrain[target] != MOUNTAIN) {
                        frontiers[c] += (owner[target] != pid);
                        if (o.owner[target] >= 0 && o.owner[target] != pid)
                            threat += std::max<i64>(o.army[target], 0);
                    }
                }
                threats[c] = i64(threat);
                double value = 3.0 + std::min(double(o.army[c]), 100.0) * 0.06 + frontiers[c];
                value += std::min<i64>(threats[c], 100) * 0.15;
                value += (threats[c] != 0 && structure[c] == GENERAL) * 20.0;
                friendlyValue[c] = value;
            }
            if (owner[c] >= 0 && owner[c] != pid) attacks.push_back(c);
            if (structure[c] == CITY && owner[c] != pid) cities.push_back(c);
            explorable[c] = (owner[c] == EMPTY || owner[c] == UNKNOWN_OWNER) && terrain[c] != MOUNTAIN;
            expansionCount += explorable[c];
        }
        if (sources.empty()) return choices;
        if (++unknownStampId == 0) {
            unknownStamp.assign(n, 0);
            unknownStampId = 1;
        }
        auto source_score = [&](int c) { return double(o.army[c]) * (1.0 + 0.25 * (frontiers[c] != 0)); };
        int sourceCount = std::min<int>(sources.size(), cfg.max_sources);
        std::partial_sort(sources.begin(), sources.begin() + sourceCount, sources.end(), [&](int a, int b) {
            double x = source_score(a), y = source_score(b);
            return x > y || (x == y && a < b);
        });
        sources.resize(sourceCount);
        if (sources.size() > 1) {
            sourceScores.clear();
            for (int c : sources) sourceScores.push_back(std::log1p(double(o.army[c])));
            sourceProbabilities.resize(sourceScores.size());
            int index = choose(rng, sourceScores.data(), int(sourceScores.size()), cfg.temperature,
                               sourceProbabilities.data());
            int selected = sources[index];
            sources.erase(sources.begin() + index);
            sources.insert(sources.begin(), selected);
        }
        static constexpr std::array<std::array<int, 3>, 3> strategies = {
            {{MERGE, EXPLORE, ATTACK}, {EXPAND, CAPTURE, GATHER}, {FORTIFY, GATHER, EXPAND}}};
        choices.reserve(sources.size() * 12);
        for (int source : sources) {
            const int sy = cellY[source], sx = cellX[source];
            auto distance = [&](int target) { return std::abs(cellY[target] - sy) + std::abs(cellX[target] - sx); };
            for (int s : strategies[kind]) {
                std::array<Candidate, 4> group;
                int count = 0;
                auto add = [&](Candidate candidate) {
                    int at = count;
                    if (at == 4) {
                        if (!better(candidate, group[3])) return;
                        at = 3;
                    } else {
                        ++count;
                    }
                    while (at > 0 && better(candidate, group[at - 1])) {
                        group[at] = group[at - 1];
                        --at;
                    }
                    group[at] = candidate;
                };
                if (s == ATTACK || s == CAPTURE) {
                    for (int target : (s == ATTACK ? attacks : cities)) {
                        i64 defending = std::max<i64>(army[target], 0);
                        int d = distance(target);
                        if (o.army[source] - d <= defending) continue;
                        double value = structure[target] == GENERAL ? 50.0 : structure[target] == CITY ? 18.0 : 8.0;
                        value = value / (d + 1) + std::min(double(o.army[source] - defending), 100.0) * 0.01;
                        add({source, target, s, value});
                    }
                } else if (s == EXPLORE || s == EXPAND) {
                    std::array<int, 16> nearest, nearestDistance;
                    int limit = std::min(16, expansionCount), found = 0;
                    int horizontalReach = std::max(sx, w - 1 - sx);
                    for (int d = 0; found < limit; ++d) {
                        for (int y = std::max(0, sy - d); y <= std::min(h - 1, sy + d) && found < limit; ++y) {
                            int dx = d - std::abs(y - sy);
                            if (dx > horizontalReach) {
                                y = sy + d - horizontalReach - 1;
                                continue;
                            }
                            int left = sx - dx, right = sx + dx, row = y * w;
                            if (left >= 0 && explorable[row + left]) {
                                nearestDistance[found] = d;
                                nearest[found++] = row + left;
                            }
                            if (found < limit && dx > 0 && right < w && explorable[row + right]) {
                                nearestDistance[found] = d;
                                nearest[found++] = row + right;
                            }
                        }
                    }
                    for (int j = 0; j < limit; ++j) {
                        int target = nearest[j], d = nearestDistance[j];
                        if (d >= o.army[source]) continue;
                        int unknown;
                        if (unknownStamp[target] == unknownStampId) {
                            unknown = unknownNeighbors[target];
                        } else {
                            unknown = 0;
                            for (int neighbor : graph[target]) {
                                if (neighbor >= 0 && terrain[neighbor] == UNKNOWN) ++unknown;
                            }
                            unknownNeighbors[target] = std::uint8_t(unknown);
                            unknownStamp[target] = unknownStampId;
                        }
                        add({source, target, s, (5.0 + 0.4 * unknown) / (d + 1)});
                    }
                } else {
                    if (structure[source] == GENERAL && threats[source] > o.army[source] / 2) continue;
                    for (int target : owned) {
                        if (target == source) continue;
                        if (s == FORTIFY
                                ? threats[target] == 0
                                : !(o.army[target] > o.army[source] || (o.army[target] == o.army[source] && target < source)))
                            continue;
                        double value = friendlyValue[target] / (distance(target) + 1);
                        add({source, target, s, value});
                    }
                }
                choices.insert(choices.end(), group.begin(), group.begin() + count);
            }
        }
        return choices;
    }

    bool plan(const Candidate &candidate, const ArenaObservation &o) {
        const i64 limit = o.army[candidate.source] - 1;
        auto blocked = [&](int c) {
            return terrain[c] == MOUNTAIN ||
                   (owner[c] != pid && owner[c] != EMPTY && owner[c] != UNKNOWN_OWNER && army[c] >= limit);
        };
        if (blocked(candidate.source) || blocked(candidate.target)) return false;
        if (++searchStampId == 0) {
            searchStamp.assign(n, 0);
            searchStampId = 1;
        }
        const std::uint32_t stamp = searchStampId;
        auto &parent = searchParent;
        auto &queue = searchQueue;
        queue.clear();
        searchStamp[candidate.source] = stamp;
        parent[candidate.source] = candidate.source;
        queue.push_back(candidate.source);
        bool reached = (candidate.source == candidate.target);
        for (std::size_t head = 0; head < queue.size() && !reached; ++head) {
            int cell = queue[head];
            for (int next : graph[cell]) {
                if (next >= 0 && searchStamp[next] != stamp) {
                    searchStamp[next] = stamp;
                    if (blocked(next)) {
                        parent[next] = -2;
                        continue;
                    }
                    parent[next] = cell;
                    if (next == candidate.target) {
                        reached = true;
                        break;
                    }
                    queue.push_back(next);
                }
            }
        }
        if (!reached) return false;
        route.clear();
        route.push_back(candidate.target);
        while (route.back() != candidate.source) route.push_back(parent[route.back()]);
        std::reverse(route.begin(), route.end());
        if (route.size() < 2) return false;
        wide strength = o.army[candidate.source];
        for (std::size_t i = 1; i < route.size(); ++i) {
            int source = route[i - 1], target = route[i];
            strength = movable(strength, half(candidate.strategy, source, target, o));
            if (owner[target] == pid)
                strength += std::max<i64>(0, o.army[target]);
            else
                strength -= std::max<i64>(0, army[target]);
            if (strength <= 0) return false;
        }
        return true;
    }

    i64 random_action(const ArenaObservation &o) {
        const auto *const armies = o.army;
        const auto *const owners = o.owner;
        const auto *const structures = o.structure;
        const auto *const neighbors = graph.data();
        const auto *const terrains = terrain.data();
        const int player = pid;
        auto *const shuffled = sources.data();
        const int count = int(sources.size());
        std::uint32_t mask = count > 1 ? std::uint32_t(count - 1) : 0;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        for (int i = count - 1; i > 0; --i) {
            if (std::uint32_t(i) <= (mask >> 1)) mask >>= 1;
            std::uint32_t index;
            do {
                index = rng.next32() & mask;
            } while (index > std::uint32_t(i));
            std::swap(shuffled[i], shuffled[index]);
        }
        double best = -std::numeric_limits<double>::infinity();
        i64 action = 0;
        for (int i = 0; i < count; ++i) {
            const int source = shuffled[i];
            const i64 sourceArmy = armies[source], full = sourceArmy - 1, halfArmy = sourceArmy / 2;
            const auto adjacent = neighbors[source];
            for (int direction = 0; direction < 4; ++direction) {
                int target = adjacent[direction];
                if (target < 0 || terrains[target] == MOUNTAIN) continue;
                const int targetOwner = owners[target];
                const i64 targetArmy = armies[target];
                const bool hostile = targetOwner != player && targetOwner != EMPTY;
                const bool general = structures[target] == GENERAL;
                bool mode = sourceArmy > 6 && rng.uniform() < 0.3;
                i64 moved = mode ? halfArmy : full;
                double score = rng.uniform() * 5.0;
                score += targetOwner == EMPTY ? 2.0
                                              : hostile ? (moved > targetArmy ? 1.5 : -3.0)
                                                        : (targetArmy > sourceArmy ? 0.5 : 0.0);
                score += (hostile && general && moved > targetArmy) * 4.0;
                if (score > best) {
                    best = score;
                    action = arena_move(source, direction, mode);
                }
            }
        }
        return action;
    }

    i64 act(const ArenaObservation &o) {
        if (o.player != pid || !o.alive[pid]) {
            if (kind != 3) path.clear();
            pending = 0;
            return 0;
        }
        int aliveCount = 0;
        for (int i = 0; i < o.players; ++i) aliveCount += (o.alive[i] != 0);
        if (aliveCount <= 1) {
            if (kind != 3) path.clear();
            pending = 0;
            return 0;
        }
        if (kind == 3) {
            remember<true>(o);
            return random_action(o);
        }
        apply_receipt(o);
        remember(o);
        if ((pending = follow(o))) return pending;
        auto &cand = candidates(o);
        static constexpr std::array<std::array<int, 3>, 3> order = {
            {{MERGE, EXPLORE, ATTACK}, {EXPAND, CAPTURE, GATHER}, {FORTIFY, GATHER, EXPAND}}};
        int remaining[7]{};
        for (const auto &c : cand) ++remaining[c.strategy];
        choiceUsed.assign(cand.size(), 0);
        int attempts = std::min<int>(cfg.max_attempts, cand.size());
        for (int j = 0; j < attempts; ++j) {
            int strategies[3], count = 0;
            double weights[3], probabilities[3];
            for (int k = 0; k < 3; ++k) {
                if (remaining[order[kind][k]]) {
                    strategies[count] = order[kind][k];
                    weights[count++] = cfg.weights[k];
                }
            }
            if (!count) break;
            int s = strategies[choose(rng, weights, count, cfg.temperature, probabilities)], best = -1;
            for (int k = 0; k < int(cand.size()); ++k) {
                if (!choiceUsed[k] && cand[k].strategy == s && (best < 0 || cand[k].score > cand[best].score))
                    best = k;
            }
            Candidate chosen = cand[best];
            choiceUsed[best] = 1;
            --remaining[s];
            if (!plan(chosen, o)) continue;
            path.swap(route);
            strategy = s;
            path_tick = o.tick;
            if ((pending = follow(o))) return pending;
        }
        int best = -1;
        for (int source = 0; source < n; ++source) {
            if (o.owner[source] == pid && o.army[source] > 1) {
                for (int target : graph[source]) {
                    if (target >= 0 && terrain[target] != MOUNTAIN && o.owner[target] != pid) {
                        i64 action = safe(source, target, EXPAND, o);
                        if (!action) continue;
                        int value = o.structure[target] == GENERAL ? 20 : 1;
                        if (value > best) {
                            best = value;
                            pending = action;
                        }
                    }
                }
            }
        }
        return pending;
    }
};

}  // namespace generals_baseline

extern "C" void *arena_create(int player, std::uint64_t seed, const char *) {
    return new generals_baseline::Policy(BASELINE_KIND, player, seed);
}

extern "C" std::int64_t arena_act(void *instance, const ArenaObservation *observation) {
    return static_cast<generals_baseline::Policy *>(instance)->act(*observation);
}

extern "C" void arena_destroy(void *instance) {
    delete static_cast<generals_baseline::Policy *>(instance);
}
