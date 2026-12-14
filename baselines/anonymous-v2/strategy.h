#pragma once
#include "attack.h"
#include "expansion.h"
#include "gather_set.h"
#include "hunt.h"

namespace human {
struct Timing {
    int round = -1, split = 0, launch = 0, losingTurns = 0, opponent = -1;
    bool defendEconomy = false, allIn = false, winningGather = false;
    bool losing(const Board &b, const Score &us, const Score &them, const Expansion &expansion,
                const Route &route) {
        if (b.live != 2 || b.tick <= 50)
            return false;
        // BotCombatOps.check_should_be_all_in_losing. A small land deficit
        // at the beginning of a cycle is often just a later launch.
        int left = cycle - b.tick % cycle;
        int threshold = std::max(50, us.tiles / 5 + 15);
        double limit = 1.05 * us.tiles + 35 * us.producers() + 10;
        if (!losingTurns && left >= 30)
            limit = 1.08 * us.tiles + 35 * (us.producers() + 1) + std::min(13, left / 2);
        if (allIn)
            limit = 1.01 * us.tiles + 35 * us.producers() - 6;
        bool behind = them.standing() > us.standing() * 1.25 + 5;
        if (behind && b.tick > 250 &&
            them.tiles + 20 * them.cities > 1.3 * us.tiles + 5 + 20 * (us.producers() + 2))
            losingTurns = 200;
        else if (behind && b.tick > 150 &&
                 them.tiles + 15 * them.producers() > 1.4 * us.tiles + 5 + 15 * (us.producers() + 2))
            losingTurns += 3;
        else if (them.tiles + 35 * them.producers() > limit)
            ++losingTurns;
        else
            losingTurns = 0;
        // WinConditionAnalyzer's projected round loss additionally requires
        // both a ten-point income deficit and a viable route to a general.
        int growth = income(b.tick, b.tick + left);
        int land = us.tiles + expansion.captured, enemyLand = them.tiles - expansion.stolen;
        int next = us.army + growth * us.producers() + land;
        int other = them.army + growth * them.producers() + enemyLand;
        int econ = land + 25 * us.producers(), theirs = enemyLand + 25 * them.producers();
        if (econ < theirs * .9 && theirs - econ >= 10 && next < other * .9 && route.length() > 0 &&
            us.standing() > route.length())
            losingTurns = std::max(losingTurns, threshold + 1);
        return losingTurns > threshold;
    }
    void update(Board &b, const Tracker &t, const Expansion &expansion, const Route &route) {
        const auto &us = b.scores[b.me];
        if (opponent != t.target) {
            opponent = t.target;
            losingTurns = 0;
            allIn = false;
            winningGather = false;
        }
        defendEconomy = false;
        if (round != b.tick / cycle)
            winningGather = false;
        if (t.target >= 0) {
            auto &them = b.scores[t.target];
            defendEconomy = us.revenue() > 1.05 * them.revenue() && us.army < 1.10 * them.army;
            allIn = t.forced() || losing(b, us, them, expansion, route);
            if (us.tiles > 1.1 * them.tiles && us.army > 1.45 * them.army &&
                us.revenue() > 1.15 * them.revenue())
                winningGather = true;
        }
        if (round == b.tick / cycle)
            return;
        round = b.tick / cycle;
        launch = 16;
        split = 16;
        if (route.length()) {
            launch =
                cycle - route.length() - 1 + 3 + route.enemy / 2 + route.neutral / 2 - route.friendly / 2;
            int outside = std::max(0, expansion.spent - route.friendly);
            split = std::min(launch, std::clamp(cycle - outside, 15, 32));
        }
        split = std::min(split, us.tiles - route.friendly) + b.random.below(5) - 2;
        if (defendEconomy)
            split += 2;
        if (b.live > 2)
            split = t.target < 0 ? 38 : cycle - route.length() - 4;
        if (route.length() && b.tick > 85) {
            int fog = 0, enemy = 0, length = std::min(25, route.length());
            for (int i = 1; i <= length; i++) {
                fog += b.cells[route.tiles[i]].seen < 0;
                enemy += b.enemy(route.tiles[i]);
            }
            if ((enemy || route.length() < 20) && enemy < length / 3) {
                int overage = std::max(0, 2 * fog - length / 2 - enemy);
                launch -= overage;
                split -= overage;
            }
        }
        while (launch < 0) {
            launch += cycle;
            split += cycle;
        }
        split = std::clamp(split, 0, 24);
        launch = std::clamp(launch, split, 32);
        launch += launch % 2;
    }
};

// The gather tree terminates at the friendly section of the proposed
// route. Once launched, recheck every edge against the current observation
// and abandon a commitment when the head has been intercepted.
class Strategy {
    Board &b;
    const Tracker &tracker;
    Expansion expansion;
    SetGather setGather;
    Gather gather;
    Routes routes;
    Hunt hunt;
    Timing timing;
    Ids corridor, offRoute;
    std::vector<double> gatherTie;
    int head = -1, goal = -1, commitTick = -1;
    Move city(int reserve, Work stop) {
        if (b.tick < 85 || b.neutralCities.empty())
            return {};
        const Score &us = b.scores[b.me];
        double best = 0.;
        Move move;
        for (int d : b.neutralCities) {
            const auto &tile = b.cells[d];
            if (b.ownDist[d] != 1 || !tile.visible)
                continue;
            int cost = tile.army;
            if (cost >= us.standing() || tracker.threat[d] > us.standing() - cost)
                continue;
            if (tracker.target >= 0) {
                auto &them = b.scores[tracker.target];
                if (b.live == 2 && cost > 8) {
                    int slack = us.army - cost - them.army;
                    if (slack < 0 && (tracker.contact[d] < 8 || us.revenue() >= them.revenue()))
                        continue;
                    // Budget for the next hostile launch before spending
                    // an irreplaceable stack on a neutral garrison.
                    if (slack < cost / 2 && us.revenue() > them.revenue())
                        continue;
                    if (tracker.contact[d] < 5 && slack < cost)
                        continue;
                }
            }
            for (int c : tile.neighbors)
                if (b.mine(c)) {
                    if (c == b.home && reserve > 1)
                        continue;
                    int window = std::min(25, cycle - b.tick % cycle - 1);
                    if (!gather.build(c, window, reserve, stop))
                        return move;
                    for (int k = 0; k <= gather.capacity(); ++k) {
                        if (gather.force(k) <= cost + 1 + tracker.threat[d])
                            continue;
                        Plan p = gather.materialize(k);
                        double score = (25. - .25 * cost) / (k + 1) + .01 * std::min(15, tracker.contact[d]);
                        if (score > best) {
                            move = k ? p.first() : Move{c, d};
                            best = score;
                        }
                        break;
                    }
                }
        }
        return move;
    }
    Move collect(const Route &route, int reserve, int turns, Work stop) {
        if (turns < 1)
            return {};
        corridor.clear();
        corridor.push_back(b.home);
        for (int c : route.tiles) {
            if (c == b.home)
                continue;
            corridor.push_back(c);
        }
        expansion.gatherWeights(gatherTie);
        auto move=setGather.next(corridor,turns,timing.defendEconomy,expansion.pathDistance(),gatherTie,
                                 expansion.captureWeights(), stop);
        if(move)return move;
        auto end=std::find_if(corridor.begin(),corridor.end(),[&](int c){return !b.mine(c);});
        corridor.erase(end,corridor.end());
        b.distances(corridor, offRoute);
        return gather.forest(corridor, turns, reserve, offRoute, stop);
    }
    Move launch(int reserve, bool forced) {
        if (tracker.focus < 0)
            return {};
        Move best;
        double high = -std::numeric_limits<double>::infinity();
        for (int c : b.mobile) {
            auto r = routes.from(c);
            if (!r.length())
                continue;
            int d = r.tiles[1];
            Move move{c, d};
            if (c == b.home && reserve > 1) {
                move.half = true;
                if (b.cells[c].army - b.sent(move) < reserve)
                    continue;
            }
            if (!b.mine(d) && b.sent(move) <= b.cells[d].army)
                continue;
            if (b.mine(d) && b.cells[d].army <= 1 && b.sent(move) == 1 && !forced)
                continue;
            int strength = b.sent(move);
            int firstContact = 0;
            for (int i = 1; i <= r.length(); i++) {
                int v = r.tiles[i];
                if (!b.mine(v)) {
                    firstContact = i;
                    break;
                }
                strength += b.cells[v].army - 1;
            }
            if (firstContact == 0)
                continue;
            if (strength <= firstContact && !forced)
                continue;
            if (!forced && b.sent(move) <= tracker.threat[d] && !b.enemy(d))
                continue;
            double score = strength - 1.6 * firstContact - r.length() + r.enemy * .5 + tracker.vision[d] * .1;
            if (c == head && commitTick + 1 == b.tick && goal == tracker.focus)
                score += strength / 2. + 5.;
            if (b.enemy(d) && b.sent(move) > b.cells[d].army)
                score += 5;
            if (score > high) {
                high = score;
                best = move;
            }
        }
        if (best) {
            head = best.to;
            goal = tracker.focus;
            commitTick = b.tick;
        }
        return best;
    }

  public:
    Strategy(Board &map, const Tracker &t, const SpawnMap &spawns)
        : b(map), tracker(t), expansion(map, t, spawns),setGather(map,t), gather(map), routes(map, t), hunt(map, t) {}
    Move next(int reserve, Work stop) {
        const int offset = b.tick % cycle;
        auto expansionEnd = Work{512};
        bool second = !expansion.secondDone && b.players == 2 && b.tick >= 50 && b.tick <= 67;
        expansion.launchTiming=timing.launch;
        auto expand = expansion.next(reserve, cycle - offset, expansionEnd);
        routes.build(tracker.focus, timing.allIn, stop);
        auto route = routes.from(b.home);
        timing.update(b, tracker, expansion, route);
        if (second && expand)
            return expand;
        bool pressured = timing.allIn || tracker.forced();
        if (b.tick >= 90 && tracker.target >= 0 && (pressured || timing.winningGather)) {
            auto movement = hunt.next(reserve, pressured, cycle - offset + 10,
                                      Work{128});
            if (movement)
                return movement;
        }
        if (!pressured) {
            auto move = city(reserve, Work{128});
            if (move)
                return move;
        }
        if (b.tick >= 50 && offset < timing.split && !(pressured && commitTick + 1 == b.tick)) {
            if (b.ffa() && !pressured) {
                if (auto move = collect(route, reserve, timing.split-offset,stop))
                    return move;
            }
            if (expand && expand.from != b.home && b.enemy(expand.to) && b.cells[expand.to].army > 1 &&
                b.homeDist[expand.to] <= 5)
                return expand;
            if (expand && expand.from != b.home && !b.mine(expand.to) && !timing.defendEconomy &&
                (b.tick < 100 || offset < 5 || (b.cells[expand.from].army == 2 && offset >= 15)))
                return expand;
            Move move = collect(route, std::max(reserve, 2), timing.split - offset, stop);
            if (move)
                return move;
        }
        bool found = tracker.target >= 0 && b.generals[tracker.target] >= 0;
        if (pressured || (b.tick >= 100 && offset >= timing.launch && tracker.target >= 0 &&
                          (found || timing.winningGather || commitTick + 1 == b.tick || !expand))) {
            Move move = launch(reserve, pressured);
            if (move)
                return move;
        }
        if (expand)
            return expand;
        if (b.live > 2 && offset < timing.launch && tracker.target < 0 && cycle - offset > 14)
            return {};
        Move move = launch(reserve, false);
        if (move)
            return move;
        return collect(route, reserve, std::min(24, cycle - offset), stop);
    }
};
} // namespace human
