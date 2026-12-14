#pragma once
#include "placement.h"

namespace human {
enum class Endgame { inactive, economy, attack, turtle, retaliate };

struct Opponent {
    int nearest = unreachable, aggression = 0, visibleStanding = 0, firstContact = -1;
    int lastCapture = -100, committed = 0;
    Ids emergence, ordinary;
    bool seen() const { return firstContact >= 0; }
};

class Tracker {
    const Board &b;
    const SpawnMap &spawns;
    Placement placement;
    int predictedFor = -1, lastPrediction = -100;
    Ids priorCandidates;
    std::vector<double> density;
    int priorHome = -1;
    int locked = -1, retaliation = -1;
    int radius() const {
        if (b.n > 4000)
            return 1;
        if (b.n > 2000)
            return 2;
        if (b.n > 1500)
            return 3;
        if (b.n > 1100)
            return 4;
        if (b.n > 500)
            return 5;
        return b.n > 350 ? 7 : 9;
    }
    void initializePrior() {
        priorHome = b.home;
        density.assign(b.n, 0.);
        priorCandidates.clear();
        for (int c = 0; c < b.n; c++)
            if (spawns.possible(c))
                priorCandidates.push_back(c);
        // Count eligible starts within the same depth used by BotTargeting.
        // Touched marks avoid filling a board-sized distance map per root.
        Ids mark(b.n, -1), depth(b.n);
        int limit = radius();
        for (int c : priorCandidates) {
            double edgeX = std::max(0., std::abs(.5 * b.w - c % b.w) - .25 * b.w);
            double edgeY = std::max(0., std::abs(.5 * b.h - c / b.w) - .25 * b.h);
            double value = .5 * b.homeDist[c] - edgeX - edgeY + 20 * std::max(0., spawns.fairness[c]);
            int tail = 1;
            b.queue[0] = c;
            mark[c] = c;
            depth[c] = 0;
            for (int i = 0; i < tail; i++) {
                int v = b.queue[i];
                if (spawns.possible(v))
                    value += 1;
                if (depth[v] >= limit)
                    continue;
                for (int u : b.cells[v].neighbors)
                    if (mark[u] != c && !b.cells[u].obstacle) {
                        mark[u] = c;
                        depth[u] = depth[v] + 1;
                        b.queue[tail++] = u;
                    }
            }
            density[c] = value;
        }
    }
    void pickTarget(const ArenaObservation &obs) {
        Ids enemies;
        for (int p = 0; p < b.players; p++)
            if (p != b.me && b.scores[p].alive)
                enemies.push_back(p);
        mode = Endgame::inactive;
        target = -1;
        if (enemies.empty())
            return;
        if (enemies.size() == 1) {
            target = enemies.front();
            return;
        }
        if (locked >= 0 && !b.scores[locked].alive)
            locked = -1;
        if (retaliation >= 0 && !b.scores[retaliation].alive)
            retaliation = -1;
        auto weaker = [&](int p) {
            auto &s = b.scores[p];
            return std::tuple{s.revenue(), s.standing(), opponents[p].nearest, p};
        };
        std::sort(enemies.begin(), enemies.end(), [&](int a, int d) { return weaker(a) < weaker(d); });
        int aggressor = -1;
        for (int p : enemies)
            if (opponents[p].aggression > 120 &&
                (aggressor < 0 || opponents[p].aggression > opponents[aggressor].aggression))
                aggressor = p;
        if (enemies.size() == 2) {
            // BotFfaEndgame's three-player rules. Once retaliation starts
            // it lasts until that enemy or the three-player phase is gone.
            int weak = enemies.front(), strong = enemies.back(), us = b.scores[b.me].revenue();
            if (retaliation >= 0) {
                mode = Endgame::retaliate;
                target = retaliation;
            } else if (us > b.scores[weak].revenue() + b.scores[strong].revenue()) {
                mode = Endgame::economy;
            } else if (us > b.scores[strong].revenue()) {
                mode = Endgame::attack;
                target = locked >= 0 ? locked : aggressor;
                if (target < 0)
                    target = opponents[strong].nearest < opponents[weak].nearest ? strong : weak;
            } else if (us > b.scores[weak].revenue() || !obs.has_kill || !obs.has_kill[b.me]) {
                mode = Endgame::attack;
                target = weak;
            } else if (aggressor >= 0) {
                mode = Endgame::retaliate;
                target = retaliation = aggressor;
            } else
                mode = Endgame::turtle;
            locked = target;
            return;
        }
        if (aggressor >= 0)
            target = aggressor;
        else if (locked >= 0)
            target = locked;
        else
            for (int p : enemies) {
                if (!opponents[p].seen())
                    continue;
                if (opponents[p].nearest <= 2 && b.scores[b.me].standing() > b.scores[p].standing() + 10) {
                    target = p;
                    break;
                }
            }
        locked = target;
    }
    void updateEvidence() {
        for (int p = 0; p < b.players; ++p) {
            auto &e = opponents[p];
            e.nearest = unreachable;
            e.visibleStanding = 0;
            e.ordinary.clear();
            e.aggression = std::max(0, e.aggression - 1);
        }
        std::fill(threat.begin(), threat.end(), 0);
        std::fill(enemyVision.begin(), enemyVision.end(), 0);
        for (int c : b.hostiles) {
            auto &cell = b.cells[c];
            auto &e = opponents[cell.owner];
            if (e.firstContact < 0)
                e.firstContact = b.tick;
            e.nearest = std::min(e.nearest, b.ownDist[c]);
            if (!cell.producer())
                e.ordinary.push_back(cell.army);
            if (!cell.visible && b.tick - cell.seen > 3)
                continue;
            if (cell.visible)
                e.visibleStanding += std::max(0, cell.army - 1);
            if (cell.oldOwner == b.me) {
                e.aggression += b.homeDist[c] <= 5 ? 125 : 35;
                e.lastCapture = b.tick;
            }
            if (cell.visible && cell.oldOwner != cell.owner) {
                int parent = -1;
                for (int v : cell.neighbors) {
                    const auto &old = b.cells[v];
                    if (old.oldOwner == cell.owner && old.oldArmy > old.army + 1 &&
                        (parent < 0 || old.oldArmy > b.cells[parent].oldArmy))
                        parent = v;
                }
                if (parent < 0 && (e.emergence.empty() || b.manhattan(e.emergence.back(), c) > 2)) {
                    if (e.emergence.size() == 12)
                        e.emergence.erase(e.emergence.begin());
                    e.emergence.push_back(c);
                }
                if (parent >= 0 && b.homeDist[parent] > b.homeDist[c])
                    e.committed = b.tick;
            }
            for (int v : cell.neighbors)
                threat[v] = std::max(threat[v], cell.army - 1);
            for (int v : cell.adjacent)
                enemyVision[v] = 1;
        }
    }
    void locate() {
        if (target < 0 && b.live > 2) {
            focus = b.home;
            hypotheses.clear();
            return;
        }
        int known = target >= 0 ? b.generals[target] : -1;
        if (known < 0 && b.players > 2)
            known = placement.guess(target);
        if (known >= 0) {
            focus = known;
            hypotheses = {known};
            return;
        }
        if (predictedFor == target && focus >= 0 && b.cells[focus].seen < 0 && b.tick - lastPrediction < 8)
            return;
        predictedFor = target;
        lastPrediction = b.tick;
        if (priorHome != b.home)
            initializePrior();
        const Opponent *enemy = target < 0 ? nullptr : &opponents[target];
        std::vector<double> sums(b.n), penalties(b.n), local(b.n);
        int expected = focus >= 0 ? b.homeDist[focus] : 30;
        if (expected >= unreachable)
            expected = 30;
        if (enemy)
            for (int c : enemy->emergence) {
                auto d = b.distances(c);
                for (int v : priorCandidates) {
                    int distance = std::min(d[v], expected);
                    sums[v] += expected - distance;
                    double detour = std::max(0, distance + b.homeDist[c] - b.homeDist[v]);
                    penalties[v] += detour / std::max(1, b.homeDist[v]);
                    local[v] += 10. / (1 + distance);
                }
            }
        int best = -1;
        std::vector<std::pair<double, int>> ranked;
        double high = -std::numeric_limits<double>::infinity();
        auto consider = [&](int c, double value) {
            if (value > high) {
                high = value;
                best = c;
            }
        };
        for (int c : priorCandidates)
            if (spawns.possible(c)) {
                if (b.players == 2 && b.homeDist[c] <= 15 && enemy && !enemy->seen())
                    continue;
                double value = density[c];
                if (enemy && !enemy->emergence.empty()) {
                    value = 20 * std::max(0., spawns.fairness[c]) +
                            (std::sqrt(sums[c]) + local[c]) * std::max(.2, 1. - penalties[c]);
                    if (b.cells[c].oldOwner == target)
                        value += 1.;
                }
                ranked.emplace_back(-value, c);
                consider(c, value);
            }
        if (best < 0) {
            for (int c = 0; c < b.n; ++c) {
                auto &tile = b.cells[c];
                if (tile.seen >= 0 || tile.obstacle || b.homeDist[c] >= unreachable)
                    continue;
                consider(c, b.homeDist[c] - 2. * b.ownDist[c]);
            }
        }
        if (best < 0)
            for (int c : b.hostiles)
                if (b.cells[c].owner == target)
                    consider(c, -b.ownDist[c]);
        focus = best;
        hypotheses.clear();
        if (best < 0)
            return;
        hypotheses.push_back(best);
        std::sort(ranked.begin(), ranked.end());
        for (auto item : ranked) {
            int c = item.second;
            if (-item.first < high / 3. || hypotheses.size() >= 8)
                break;
            if (std::none_of(hypotheses.begin(), hypotheses.end(),
                             [&](int chosen) { return b.manhattan(chosen, c) <= 2; }))
                hypotheses.push_back(c);
        }
    }

    // Populate a temporary territory estimate from public tile totals.
    // Unknown tiles near vision are deferred until the interior is full.
    // A real observation on the next turn always replaces this estimate.
    void forecast() {
        projectedOwner.assign(b.n,-1);
        projectedArmy.assign(b.n,0);
        for(int c=0;c<b.n;c++) {
            projectedOwner[c]=b.cells[c].owner;
            projectedArmy[c]=b.cells[c].army;
        }
        // ArmyTracker starts building unseen territory on turn 26. Clear
        // all temporary predictions together before allocating new land.
        if(b.tick<26)return;
        for(int p=0;p<b.players;++p) {
            if(p==b.me || !b.scores[p].alive)continue;
            int root=p==target ? focus : placement.guess(p);
            if(root>=0 && root!=b.home)fill(p,root);
        }
    }

    void fill(int player,int root) {
        Ids mark(b.n,0),inside,fringe;
        int need=b.scores[player].tiles;
        int available=b.scores[player].standing();
        int tail=0;
        auto seed=[&](int c) {
            if(!mark[c]) {
                mark[c]=1;
                b.queue[tail++]=c;
            }
        };
        seed(root);
        for(int c:b.hostiles)
            if(b.cells[c].owner==player) {
                --need;
                available-=std::max(0,b.cells[c].army-1);
                seed(c);
            }
        if(need<=0)return;
        for(int head=0;head<tail && int(inside.size())<need;head++) {
            int c=b.queue[head];
            const auto &v=b.cells[c];
            if(projectedOwner[c]<0 && !v.visible && !v.obstacle && v.seen<b.tick-1) {
                bool edge=c!=root && b.ownDist[c]<=5;
                (edge?fringe:inside).push_back(c);
            }
            for(int d:v.neighbors) {
                const auto &next=b.cells[d];
                if(next.obstacle || mark[d] || (projectedOwner[d]>=0 && projectedOwner[d]!=player) ||
                   (next.visible && next.owner!=player))continue;
                if(b.players>2) {
                    int pos=projectedStart(d);
                    if(pos>=0 && pos!=player)continue;
                }
                seed(d);
            }
        }
        inside.insert(inside.end(),fringe.begin(),fringe.end());
        int n=std::min(need,int(inside.size()));
        for(int i=0;i<n;++i) {
            int c=inside[i];
            projectedOwner[c]=player;
            projectedArmy[c]=1+int(i<available);
        }
    }

    int projectedStart(int c) const {
        for(int p=0;p<b.players;++p)
            if(b.scores[p].alive && p!=b.me && placement.guess(p)==c)return p;
        return -1;
    }

  public:
    std::array<Opponent, maxPlayers> opponents{};
    int target = -1, focus = -1;
    Endgame mode = Endgame::inactive;
    Ids threat, enemyVision, goalDist, contact, vision, hypotheses, projectedOwner, projectedArmy;
    Tracker(Board &map, const SpawnMap &initial) : b(map), spawns(initial), placement(map) {}
    // Re-ranking an existing route uses the nearest of up to three
    // separated candidate generals on predicted land. The initial search
    // uses a different, geometric spread of possible spawn locations.
    Ids openingTargets() const {
        if(target<0)return {};
        if(b.generals[target]>=0)return {b.generals[target]};
        Ids result;
        Ids excluded(b.n,0),dist;
        for(int c:hypotheses) {
            if(projectedOwner[c]!=target || b.cells[c].seen>=0 || excluded[c])continue;
            result.push_back(c);
            if(result.size()==3)break;
            b.distances({c},dist,7);
            for(int i=0;i<b.n;++i)
                if(dist[i]<=7)excluded[i]=1;
        }
        return result;
    }
    bool canAttack(int c) const {
        return !b.enemy(c) || b.live <= 2 || b.cells[c].owner == target || b.cells[c].general ||
               b.homeDist[c] <= 3 || opponents[b.cells[c].owner].lastCapture >= b.tick - 5;
    }
    bool forced() const { return mode == Endgame::attack || mode == Endgame::retaliate; }
    void update(const ArenaObservation &obs) {
        threat.resize(b.n);
        enemyVision.resize(b.n);
        updateEvidence();
        pickTarget(obs);
        placement.update(target);
        int old = focus;
        locate();
        if (old != focus || goalDist.empty() || b.tick % 8 == 0)
            b.distances(focus >= 0 ? Ids{focus} : Ids{}, goalDist);
        b.distances(b.hostiles, contact);
        forecast();
        vision.assign(b.n, 0);
        for (int c = 0; c < b.n; c++)
            if (!b.cells[c].obstacle)
                for (int v : b.cells[c].adjacent)
                    if (b.cells[v].seen < 0 && !b.cells[v].obstacle)
                        ++vision[c];
    }
};
} // namespace human
