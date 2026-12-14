// Parallax v3. A native, observation-only policy derived from Parallax v1.
// During the second land-income cycle it solves army gathering and field
// captures against a common arrival deadline. Scout orders expire when their
// objective is known. The map and combat primitives originate in Meridian.
#include "arena_policy.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>

#include <functional>
#include <queue>
#include <vector>

namespace parallax {
constexpr int capacity = 4096, unreachable = 10000;
using Clock = std::chrono::steady_clock;
struct Tuning {
    static constexpr int openingSamples = 210;
    static constexpr float matchingWeight = 4.0f;
    static constexpr float scoutingForce = 1.65f;
    static constexpr float assaultForce = 1.55f;
    static constexpr float survivorWeight = 0.5f;
    static constexpr float interceptionWeight = 1.2f;
    static constexpr int attackTurn = 100;
    static constexpr float scoutPressureValue = 200.0f;
    static constexpr int openingEconomyEnd = 155;
    static constexpr float capitalPressureValue = 550.0f;
    static constexpr int gatherLimit = 32;
    static constexpr float commitmentPerMove = 0.14f;
    static constexpr float maxCommitment = 1.85f;
    static constexpr float expansionDuringAttack = 0.55f;
    static constexpr float urgentScoutValue = 110.0f;
    static constexpr float urgentCapitalValue = 155.0f;
    static constexpr int minimumScoutArmy = 6;
    static constexpr float scoutBidLimit = 23.0f;
    static constexpr float maxForceRatio = 1.3f;
    static constexpr float capitalValue = 80.0f;
    static constexpr float scoutValue = 26.0f;
    static constexpr int defenseHorizon = 11;
    static constexpr int homeReserveRadius = 6;
    static constexpr int scoutInterval = 3;
};
struct Cell {
    int owner = -3, army = 0, kind = 0, seen = -1, firstEnemy = -1;
    bool blocked = false;
};
struct Move {
    int from = -1, to = -1;
    bool half = false;
};
struct Offer {
    Move move;
    float value = 0;
    int objective = -1;
};
struct Target {
    int cell;
    float value;
};
class Player {
    const ArenaObservation *obs = nullptr;
    int seat, n = 0, w = 0, h = 0, home = -1, tick = 0, live = 0;
    bool homeExposed = false;
    int enemyFirstMoveTick = -1;
    std::array<int, capacity> compSize{};
    std::array<int, 8> oldArmy{}, economicTowers{}, lastChange{};
    int lastGoal = -1, lastFrom = -1, lastTo = -1, reserve = 0;
    std::array<int, capacity> cityPrice{};
    std::vector<int> pricedCities;
    std::array<float, capacity> twinEvidence{};
    bool newCityEvidence = true;
    int selectedEnemy = -1, strongestEnemy = 0;
    int attackWindowEnd = -1, deficitTurns = 0;
    bool pressAttack = false;
    std::array<Cell, capacity> cells{};
    std::array<std::array<int, 4>, capacity> edges;
    std::array<int, capacity> homeDist, contact, ownDist, kingDist, frontier, queue;
    std::array<int, capacity> distance, pathNext, pathNeed;
    std::array<int, capacity> mark;
    std::array<int, capacity> enemyPower, interest;
    std::array<float, capacity> cellReward;
    std::vector<int> owned, mobile, enemies, kings, structures, frontierSeeds;
    Offer best;
    Clock::time_point deadline;
    bool expired() const { return Clock::now() >= deadline; }
    bool mine(int c) const { return c >= 0 && cells[c].owner == seat; }
    bool hostile(int c) const { return c >= 0 && cells[c].owner >= 0 && !mine(c); }
    int md(int a, int b) const { return std::abs(a % w - b % w) + std::abs(a / w - b / w); }
    int available(int c) const { return std::max(0, cells[c].army - (c == home ? std::max(1, reserve) : 1)); }
    std::array<float, capacity> occupancy{};
    std::array<int, capacity> fogGuard{};
    // The public land total fixes how many enemy tiles are missing from memory.
    // Rank locations by their distance behind the observed front, then soften
    // that boundary to estimate garrisons and capture value in fog.
    void inferTerritory() {
        if (obs->players != 2 || tick < 70 || (tick % 4 != 0 && tick != 70))
            return;
        std::vector<int> seeds, possible;
        int knownEnemyLand = 0;
        for (int c = 0; c < n; ++c) {
            occupancy[c] = 0;
            fogGuard[c] = 0;
            if (hostile(c)) {
                seeds.push_back(c);
                ++knownEnemyLand;
            }
            if (!obs->visible[c] && !hostile(c) && open(c))
                possible.push_back(c);
        }
        if (seeds.empty() && focal < 0)
            return;
        int missing = std::clamp(int(obs->total_land[1 - seat]) - knownEnemyLand, 0, int(possible.size()));
        if (!missing)
            return;
        if (seeds.empty())
            seeds.push_back(focal);
        flood(seeds, distance, [&](int c) { return open(c) && !mine(c); });
        std::vector<float> weights;
        weights.reserve(possible.size());
        for (int c : possible) {
            float back = focal < 0 ? 0.f : .16f * std::min(24, focalDist[c]);
            float age = cells[c].seen < 0 ? 0.f : 10.f / (1.f + .12f * (tick - cells[c].seen));
            float adj = 0;
            for (int v : edges[c])
                if (hostile(v))
                    adj += .45f;
            float cost = std::min(48, distance[c]) + back + age - adj + .2f * std::max(0, 9 - homeDist[c]);
            weights.push_back(cost);
        }
        auto ranked = weights;
        std::nth_element(ranked.begin(), ranked.begin() + missing - 1, ranked.end());
        float border = ranked[missing - 1];
        for (int i = 0; i < int(possible.size()); ++i) {
            int c = possible[i];
            float d = border - weights[i];
            float probability = .5f + .5f * d / (1.5f + std::abs(d));
            if (missing == int(possible.size()))
                probability = 1.f;
            occupancy[c] = probability;
            float average = 1.f + std::min(2.5f, std::max(0.f, d) * .10f) * std::min(1.f, tick / 225.f);
            fogGuard[c] = int(.5f + probability * average);
        }
    }
    bool wall(int c) const { return c < 0 || cells[c].blocked; }
    int guard(int c) const {
        auto &v = cells[c];
        if (obs->players == 2 && !obs->visible[c] && !hostile(c) && !v.kind)
            return fogGuard[c];
        if (!hostile(c) || v.seen == tick)
            return v.army;
        int age = tick - v.seen;
        int income = v.kind ? std::min(age / 2, 45) : std::min(age / 50, 4);
        // An unobserved mobile stack can leave. Fixed production remains
        // relevant when deciding whether a distant expedition can succeed.
        return (v.army <= 4 || age < 3 ? v.army : std::max(2, v.army / (1 + age / 6))) + income;
    }
    int dir(Move m) const {
        for (int d = 0; d < 4; ++d)
            if (edges[m.from][d] == m.to)
                return d;
        return -1;
    }

    // Estimate when a persistent income deficit consumes our army lead.
    // Use that deadline to compare gathering time with the time left to attack.
    int crossingAt = -1, campaignSince = -1, unfavorable = 0;
    bool decisive = false;
    void chooseDeadline() {
        if (obs->players != 2 || tick < 135)
            return;
        int e = 1 - seat;
        int army = int(obs->total_army[seat] - obs->total_army[e]);
        int income = int(obs->total_land[seat] - obs->total_land[e]) +
                     25 * (int(obs->total_cities[seat]) - economicTowers[e]);
        int projected = army + 2 * income;
        int reqInc = (-14);
        int reqTurns = 16;
        bool losing =
            income <= reqInc && projected < -37 && (army < 12 || economicTowers[e] > obs->total_cities[seat]);
        unfavorable = losing ? std::min(35, unfavorable + 1) : std::max(0, unfavorable - 2);
        if (!decisive && unfavorable >= reqTurns && (tick > 195 || !kings.empty())) {
            decisive = true;
            campaignSince = tick;
            crossingAt = tick + (army > 0 ? std::clamp(50 * army / std::max(1, -income), 18, 75) : 40);
        }
        if (decisive && tick - campaignSince > 18 && (income > 12 && army >= -10))
            decisive = false;
        if (decisive && tick - campaignSince > 125 && income >= -8)
            decisive = false;
    }

    bool savingForCity = false;
    void bid(Move m, float value, int target) {
        if (!mine(m.from) || wall(m.to) || cells[m.from].army < 2)
            return;
        // An adversary can hit the source before it leaves (pursuit
        // dependency), even when the proposed destination is friendly.
        if (target != home && value < 9000 && enemyPower[m.from] >= cells[m.from].army - 1) {
            bool pinned = false;
            for (int e : edges[m.from])
                if (hostile(e) && cells[e].seen == tick && cells[e].army >= cells[m.from].army &&
                    (e != m.to || cells[e].army > cells[m.from].army))
                    pinned = true;
            if (pinned)
                value = value * .32f - .55f;
        }
        if (!m.half && target != home && m.from == home && reserve > 1 && value < 9000) {
            int half = cells[home].army / 2;
            if (half > 0 && (mine(m.to) || half > guard(m.to) + 2) && cells[home].army - half >= reserve)
                m.half = true;
        }
        if (m.from == home && reserve > 1) {
            int left = m.half ? (cells[home].army + 1) / 2 : 1;
            if (left < reserve && target != home && !(hostile(m.to) && cells[m.to].kind == 2))
                value -= 12 + std::min(100, reserve - left) * 1.5f;
        }
        if (savingForCity && cells[m.from].kind && cells[m.from].army < 54 && target != home && target >= 0 &&
            cells[target].kind == 0 && !(hostile(m.to) && cells[m.to].kind))
            value -= 3.4f;
        if (obs->players == 2 && tick >= 50 && tick < Tuning::openingEconomyEnd && reserve < 5 && target >= 0 &&
            target != home && !cells[target].kind) {
            {
                bool holdHome = (((tick % 50) < 22));
                if (cells[m.from].kind && holdHome && cells[m.from].army < 22 && !hostile(m.to) &&
                    contact[m.from] > 3)
                    value *= 0.08f;
                if (!mine(m.to) && !cells[m.to].kind && cells[m.from].army <= 3 && guard(m.to) == 0 &&
                    enemyPower[m.to] < 2 && tick % 50 < 22)
                    value = value * 1.55f + .45f;
            }
        }
        if (obs->players == 2 && !mine(m.to) && cells[m.to].kind == 1) {
            if (!hostile(m.to)) {
                value *= cityCommitment(m.to);
            } else if (enemyPower[m.to] < cells[m.from].army - guard(m.to) - 1)
                value *= 1.55f;
        }
        if (obs->players == 2 && m.from == reliefSource && m.to != reliefNext && value < 150.f &&
            target != home && !(hostile(m.to) && cells[m.to].kind == 2))
            value *= .28f;
        if (m.from == lastTo && m.to == lastFrom && mine(m.to))
            value -= 2.5f;
        if (target >= 0 && target == lastGoal)
            value *= 1.10f;
        if (value > best.value)
            best = {m, value, target};
    }
    void geometry() {
        w = obs->width;
        h = obs->height;
        n = w * h;
        for (int i = 0; i < n; ++i) {
            edges[i] = {i >= w ? i - w : -1, i % w + 1 < w ? i + 1 : -1, i + w < n ? i + w : -1,
                        i % w ? i - 1 : -1};
        }
    }
    template <class Pass> int flood(const std::vector<int> &seeds, std::array<int, capacity> &dist, Pass pass) {
        std::fill_n(dist.begin(), n, unreachable);
        int head = 0, tail = 0;
        for (int c : seeds)
            if (c >= 0 && dist[c]) {
                dist[c] = 0;
                queue[tail++] = c;
            }
        while (head < tail) {
            int c = queue[head++];
            for (int v : edges[c])
                if (v >= 0 && dist[v] == unreachable && pass(v)) {
                    dist[v] = dist[c] + 1;
                    queue[tail++] = v;
                }
        }
        return tail;
    }
    bool open(int c) const { return !wall(c) && (cells[c].kind != 1 || cells[c].owner >= 0); }
    void updateDuelPressure() {
        if (obs->players != 2 || tick < 90)
            return;
        const int enemy = 1 - seat;
        const int landGap = int(obs->total_land[enemy] - obs->total_land[seat]);
        const int armyGap = int(obs->total_army[enemy] - obs->total_army[seat]);
        const int cityGap = std::min(10, economicTowers[enemy]) - int(obs->total_cities[seat]);
        // One 50-tick cycle yields one troop per tile and another 25 per city.
        const int incomeGap = landGap + 25 * cityGap;
        if (armyGap + 2 * incomeGap > 30 && (incomeGap > 3 || armyGap > 70))
            deficitTurns = std::min(16, deficitTurns + 1);
        else
            deficitTurns = std::max(0, deficitTurns - 2);
        if (deficitTurns >= 6)
            pressAttack = true;
        else if (deficitTurns == 0)
            pressAttack = false;

        const int ourMobile = int(obs->total_army[seat] - obs->total_land[seat]);
        const int theirMobile = int(obs->total_army[enemy] - obs->total_land[enemy]);
        if (tick <= attackWindowEnd && ourMobile + 10 > .80f * theirMobile)
            pressAttack = true;
    }
    // The exclusive bound records uninterrupted neutral or friendly control.
    // An enemy observed earlier could not have marched through these tiles.
    std::array<int, capacity> enemyExcludedThrough{};
    std::array<int, capacity> earliestLandLimit{};
    int enemyLosses = 0;
    // A large observed departure and its matching arrival supply a bearing.
    // Compare the two geodesic distances for each possible general location.
    struct Heading {
        int source = -1, target = -1, when = 0;
        std::array<signed char, capacity> side{};
        float confidence = 0;
    };
    std::array<Heading, 18> headings{};
    int numHeadings = 0;
    void readHeading() {
        int maxH = 10;
        int maxT = 150;
        if (obs->players != 2 || tick < 16 || tick > maxT || !kings.empty() || numHeadings >= maxH)
            return;
        int a = -1, b = -1, weight = 3;
        for (int c : enemies) {
            if (cells[c].seen != tick - 1 || !obs->visible[c] || obs->owner[c] != 1 - seat)
                continue;
            int departed = cells[c].army - int(obs->army[c]);
            if ((obs->army[c] > 2))
                continue;
            if (departed <= weight || (obs->army[c] > 2 && departed < 4))
                continue;
            for (int z : edges[c]) {
                if (z < 0 || !obs->visible[z] || obs->owner[z] != 1 - seat || cells[z].kind == 2)
                    continue;
                int before = hostile(z) ? cells[z].army : -cells[z].army;
                int balance = int(obs->army[z]) - before;
                if (balance <= 2 || std::abs(balance - departed) > 2)
                    continue;
                bool repeated = false;
                for (int i = 0; i < numHeadings; ++i)
                    if (md(c, headings[i].source) <= 3 && tick - headings[i].when < 38)
                        repeated = true;
                if (!repeated) {
                    a = c;
                    b = z;
                    weight = departed;
                }
            }
        }
        if (a < 0)
            return;
        Heading &row = headings[numHeadings++];
        row.source = a;
        row.target = b;
        row.when = tick;
        row.confidence =
            std::clamp((weight + 2.f) / 12.f, .35f, 1.f) * (homeDist[a] >= homeDist[b] ? 1.f : .46f);
        std::array<int, capacity> from, to;
        auto pass = [&](int c) { return open(c); };
        flood({a}, from, pass);
        flood({b}, to, pass);
        for (int c = 0; c < n; ++c)
            row.side[c] = std::clamp(to[c] - from[c], -1, 1);
    }
    // Early enemy ownership near a candidate reinforces independent bearings.
    float originSupport(int c) const {
        float bearing = 0;
        for (int j = 0; j < numHeadings; ++j) {
            const Heading &row = headings[j];
            bearing += row.confidence * row.side[c] / (1.f + .045f * md(c, row.source));
        }
        int earlyEnemy = 0, empty = 0, examined = 0;
        for (int y = std::max(0, c / w - 4); y <= std::min(h - 1, c / w + 4); ++y)
            for (int x = std::max(0, c % w - 4); x <= std::min(w - 1, c % w + 4); ++x) {
                int z = y * w + x;
                if (md(c, z) > 5 || wall(z) || cells[z].seen < 0)
                    continue;
                ++examined;
                if (cells[z].firstEnemy >= 0 && cells[z].firstEnemy < 140)
                    ++earlyEnemy;
                else if ((cells[z].owner < 0 && cells[z].seen >= 55) || mine(z))
                    ++empty;
            }
        float cover = (earlyEnemy - .8f * empty) / (9.f + examined);
        return std::exp(std::clamp(0.5f * bearing + 1.4f * cover, -2.4f, 2.4f));
    }

    // Losing vision of a tile we owned reveals its capture in a duel. A
    // single possible attacker supplies an estimate of the surviving garrison.
    std::array<int, capacity> breachArmy{};
    void traceBreaches() {
        if (obs->players != 2 || home < 0 || !tick)
            return;
        std::fill_n(breachArmy.begin(), n, 0);
        for (int c : owned) {
            if (obs->visible[c])
                continue;
            int cost = cells[c].army;
            if (obs->previous && obs->previous->valid && obs->previous->source == c)
                cost -= int(obs->previous->moved);
            int high = 0, sources = 0;
            for (int e : edges[c]) {
                if (!hostile(e) || cells[e].seen != tick - 1 || cells[e].army <= cost + 1)
                    continue;
                if (obs->visible[e] && obs->owner[e] != seat && obs->army[e] >= cells[e].army)
                    continue;
                int force = cells[e].army - 1 - cost;
                high = std::max(force, high);
                ++sources;
            }
            breachArmy[c] = sources == 1 ? high : std::max(1, high / 2);
        }
    }

    void observe() {
        int oldHome = home;
        home = obs->general_pos;
        tick = int(obs->tick);
        trackVisibleAdvance();
        traceBreaches();
        readHeading();
        if (oldHome >= 0 && oldHome != home) {
            scheduledStart = scheduledTarget = lastProbeObjective = scoutForecastRoot = -1;
            lastSchedulingTick = scoutForecastTick = lastProbeTick = -100;
            if (obs->players == 2) {
                // A mutual capture exchanges capitals and halves transferred
                // garrisons. Our former capital is known even across the fog.
                int defending = cells[oldHome].army;
                if (obs->previous && obs->previous->valid && obs->previous->source == oldHome)
                    defending -= int(obs->previous->moved);
                int arrival = 1;
                for (int e : edges[oldHome])
                    if (hostile(e))
                        arrival = std::max(arrival, cells[e].army - 1 - defending);
                for (int c = 0; c < n; ++c)
                    if (!obs->visible[c]) {
                        if (mine(c)) {
                            int g = cells[c].army;
                            if (obs->previous && obs->previous->valid && obs->previous->source == c)
                                g -= int(obs->previous->moved);
                            cells[c].owner = 1 - seat;
                            cells[c].army = std::max(1, (g + 1) / 2);
                            cells[c].firstEnemy = tick;
                        } else if (hostile(c)) {
                            cells[c].owner = -3;
                            cells[c].army = 0;
                        }
                    }
                auto &king = cells[oldHome];
                king.owner = 1 - seat;
                king.kind = 2;
                king.seen = tick - 1;
                king.army = arrival;
                king.firstEnemy = tick;
            } else {
                for (int c = 0; c < n; ++c)
                    if (cells[c].kind == 2 && !obs->visible[c])
                        cells[c] = Cell{};
            }
            lastGoal = -1;
            useBook = false;
            active = {};
            focal = -1;
            homeExposed = false;
        }
        live = 0;
        strongestEnemy = 0;
        if (obs->players == 2 && tick > 60) {
            const int enemy = 1 - seat;
            const int theirLoss = oldArmy[enemy] - int(obs->total_army[enemy]);
            const int ourLoss = oldArmy[seat] - int(obs->total_army[seat]);
            // A large one-sided spend can expose a player who just bought a neutral city.
            if (theirLoss - ourLoss >= 32 && int(obs->total_land[enemy]) + 2 >= int(obs->total_land[seat]) / 2)
                attackWindowEnd = tick + 70;
        }
        for (int p = 0; p < obs->players; ++p) {
            int total = int(obs->total_army[p]);
            if (tick > 0 && tick % 2 == 0 && obs->alive[p]) {
                int produced = total - oldArmy[p] - (tick % 50 == 0 ? int(obs->total_land[p]) : 0) - 1;
                if (produced >= 0 && produced <= n) {
                    if (produced >= economicTowers[p] || tick - lastChange[p] > 18) {
                        economicTowers[p] = produced;
                        lastChange[p] = tick;
                    }
                }
            }
            oldArmy[p] = total;
        }
        for (int p = 0; p < obs->players; ++p)
            if (obs->alive[p]) {
                ++live;
                if (p != seat)
                    strongestEnemy = std::max(strongestEnemy, int(obs->total_army[p]));
            }
        owned.clear();
        mobile.clear();
        enemies.clear();
        kings.clear();
        structures.clear();
        frontierSeeds.clear();
        selectedEnemy = -1;
        int nearest = unreachable;
        if (obs->players == 2 && enemyFirstMoveTick < 0 && tick > 0 && obs->total_land[1 - seat] > 1)
            enemyFirstMoveTick = tick - 1;
        for (int c = 0; c < n; ++c) {
            auto &v = cells[c];
            if (obs->visible[c]) {
                if (obs->players == 2) {
                    const int next = obs->owner[c];
                    if (next == seat && hostile(c))
                        ++enemyLosses;
                    if (next < 0 || (next == seat && (tick == 0 || enemyExcludedThrough[c] == tick)))
                        enemyExcludedThrough[c] = tick + 1;
                    if (next == 1 - seat && v.firstEnemy < 0) {
                        int lim = int(obs->total_land[1 - seat]) + enemyLosses + 1;

                        if (enemyFirstMoveTick >= 0)
                            lim = std::min(lim, tick - enemyFirstMoveTick + 2);
                        if (tick <= 50)
                            lim = std::min(lim, tick / 2 + 2);

                        earliestLandLimit[c] = std::max(1, lim);
                    }
                }
                if (obs->players == 2 && obs->structure[c] == 1 && obs->owner[c] == -2 && cityPrice[c] == 0 &&
                    obs->army[c] >= 40 && obs->army[c] <= 50) {
                    cityPrice[c] = int(obs->army[c]);
                    pricedCities.push_back(c);
                    newCityEvidence = true;
                }
                v.owner = obs->owner[c];
                v.army = int(std::clamp<std::int64_t>(obs->army[c], 0, 100000000));
                v.kind = obs->structure[c];
                v.blocked = obs->terrain[c] == 1;
                v.seen = tick;
                if (hostile(c) && v.firstEnemy < 0)
                    v.firstEnemy = tick;
            } else {
                if (v.seen < 0)
                    v.blocked = obs->fog_obstacles[c];
                if (mine(c)) {
                    if (obs->players == 2 && breachArmy[c] > 0) {
                        v.owner = 1 - seat;
                        v.army = breachArmy[c];
                        v.seen = tick;
                        if (v.firstEnemy < 0) {
                            v.firstEnemy = tick;
                            earliestLandLimit[c] = int(obs->total_land[1 - seat]) + enemyLosses + 1;
                        }
                    } else {
                        v.owner = -3;
                        v.army = 0;
                    }
                }
                if (hostile(c) && !obs->alive[v.owner]) {
                    if (v.kind == 2)
                        v.kind = 1;
                    v.owner = -3;
                    v.army = v.kind ? std::max(1, v.army / 2) : 0;
                }
            }
            if (mine(c)) {
                owned.push_back(c);
                if (v.army > 1)
                    mobile.push_back(c);
            }
            if (hostile(c) && tick - v.seen < 20) {
                enemies.push_back(c);
                if (md(c, home) < nearest) {
                    nearest = md(c, home);
                    selectedEnemy = v.owner;
                }
            }
            if (hostile(c) && v.kind == 2)
                kings.push_back(c);
            if (!mine(c) && v.kind == 1 && !wall(c))
                structures.push_back(c);
        }
        auto pass = [&](int c) { return open(c); };
        flood({home}, homeDist, pass);
        flood(owned, ownDist, pass);
        flood(enemies, contact, pass);
        flood(kings, kingDist, pass);
        for (int c : owned)
            for (int v : edges[c])
                if (!wall(v) && !mine(v) && open(v)) {
                    frontierSeeds.push_back(c);
                    break;
                }
        flood(frontierSeeds, frontier, [&](int c) { return mine(c); });
        std::fill_n(enemyPower.begin(), n, 0);
        for (int e : enemies)
            if (cells[e].seen == tick) {
                if (obs->players == 2 && home >= 0 &&
                    std::max(std::abs(e / w - home / w), std::abs(e % w - home % w)) <= 1)
                    homeExposed = true;
                for (int v : edges[e])
                    if (v >= 0)
                        enemyPower[v] = std::max(enemyPower[v], cells[e].army - 1);
            }
        // Estimate where another observation is valuable. The first enemy
        // contact and the minimum duel spawn separation constrain the search.
        for (int c = 0; c < n; ++c) {
            int fog = 0, exits = 0;
            for (int v : edges[c])
                if (!wall(v)) {
                    fog += cells[v].seen < 0;
                    exits += !mine(v) && open(v);
                }
            interest[c] = fog;
            float forward = std::min(16, homeDist[c]) * .025f;
            if (!enemies.empty())
                forward = .42f / (1 + .19f * contact[c]);
            if (!kings.empty())
                forward += .70f / (1 + .15f * kingDist[c]);
            float reward = 1.0f + .10f * fog + .075f * std::min(3, exits) + forward;
            if (hostile(c))
                reward += 1.35f;
            reward *= tick < 50 ? 1.f : 1.f + .13f * ((tick % 50) - 23) / 25.f;
            if (cells[c].kind == 1 && hostile(c))
                reward += 7;
            cellReward[c] = reward;
        }
    }
    // Dynamic programming on the shortest route DAG. Enemy stacks can collect
    // their own garrisons and must pay for our defenders at every step.
    // Tree knapsack. Each selected branch costs one move into its parent.
    // Keep the first playable command for each achievable relief deadline.
    struct Relief {
        int power = -1;
        Move first{};
    };
    std::array<std::array<Relief, 16>, capacity> rescueTrees;
    Relief earliestRelief(int &response, int needed, int delay, int allies) {
        int count = 0;
        while (count < allies && distance[queue[count]] <= delay)
            ++count;
        for (int j = 0; j < count; ++j) {
            int c = queue[j];
            for (int t = 0; t <= delay - distance[c]; ++t)
                rescueTrees[c][t] = {};
            rescueTrees[c][0].power = 0;
        }
        for (int j = count - 1; j > 0; --j) {
            int c = queue[j], p = pathNext[c];
            for (int t = delay - distance[p]; t > 0; --t) {
                auto &plan = rescueTrees[p][t];
                for (int branch = 0; branch < t; ++branch) {
                    const auto &subtree = rescueTrees[c][branch];
                    const auto &existing = rescueTrees[p][t - branch - 1];
                    if (subtree.power < 0 || existing.power < 0)
                        continue;
                    int arrival = cells[c].army - 1 + subtree.power;
                    if (arrival < 1 || existing.power + arrival <= plan.power)
                        continue;
                    plan.power = existing.power + arrival;
                    plan.first = subtree.first.from >= 0 ? subtree.first : Move{c, p, false};
                }
            }
        }
        response = unreachable;
        Relief fallback{};
        for (int t = 1; t <= delay; ++t) {
            if (rescueTrees[home][t].power > fallback.power)
                fallback = rescueTrees[home][t];
            if (rescueTrees[home][t].power >= needed) {
                response = t;
                return rescueTrees[home][t];
            }
        }
        return (fallback);
    }
    int reliefSource = -1, reliefNext = -1;
    void defend() {
        reliefSource = reliefNext = -1;
        reserve = 0;
        int count = flood({home}, distance, [&](int c) { return open(c); });
        int danger = -1, delay = 100, deficit = 0;
        float severity = -1;
        int maxDefSteps = std::clamp(Tuning::defenseHorizon, 8, 15);
        int scanDef = std::max(14, maxDefSteps + 2);
        std::array<bool, 8> near{};
        for (int e : enemies)
            if (distance[e] <= scanDef && cells[e].seen + 2 >= tick && cells[e].army >= 3)
                near[cells[e].owner] = true;
        for (int p = 0; p < obs->players; ++p)
            if (near[p]) {
                pathNeed[home] = 0;
                for (int i = 1; i < count; ++i) {
                    int c = queue[i], least = 100000000;
                    if (distance[c] > scanDef)
                        break;
                    for (int v : edges[c])
                        if (v >= 0 && distance[v] < distance[c]) {
                            int toll = v == home ? 0 : (cells[v].owner == p ? -guard(v) : guard(v));
                            least = std::min(least, pathNeed[v] + 1 + toll);
                        }
                    pathNeed[c] = least;
                }
                for (int e : enemies)
                    if (cells[e].owner == p && distance[e] <= scanDef && cells[e].seen + 2 >= tick &&
                        cells[e].army >= 3) {
                        int steps = distance[e];
                        int arrival = cells[e].army - pathNeed[e] - (steps - 1) / 2;
                        if (steps <= Tuning::homeReserveRadius)
                            reserve = std::max(reserve, arrival);
                        int gap = arrival - cells[home].army;
                        float risk = (gap + 8.f) / (steps * steps);
                        if (steps <= maxDefSteps && gap > 0 && risk > severity) {
                            danger = e;
                            delay = steps;
                            deficit = gap;
                            severity = risk;
                        }
                    }
            }
        // Beyond contact a newly generated garrison and reaction time absorb
        // part of a stack. Never immobilize the general for a remote scout.
        for (int e : edges[home])
            if (hostile(e) && cells[e].army > 2 && cells[home].army > cells[e].army + 1) {
                bool covered = true;
                for (int v : edges[home])
                    if (v != e && hostile(v) && cells[v].army >= 3)
                        covered = false;
                if (covered)
                    bid({home, e, false}, 70 + cells[e].army, home);
            }
        if (danger < 0)
            return;
        int allies = flood({home}, distance, [&](int c) { return mine(c); });
        pathNeed[home] = 0;
        for (int i = 1; i < allies; ++i) {
            int c = queue[i], d = distance[c];
            if (d > delay)
                break;
            int bestGain = -1, parent = -1;
            for (int v : edges[c])
                if (v >= 0 && distance[v] + 1 == d && pathNeed[v] > bestGain) {
                    bestGain = pathNeed[v];
                    parent = v;
                }
            pathNeed[c] = bestGain + std::max(0, cells[c].army - 1);
            pathNext[c] = parent;
        }
        int response = unreachable, needed = deficit + 3 + int(deficit * .10f);
        Relief plan;
        if (obs->players == 2)
            plan = earliestRelief(response, needed, delay, allies);
        bool canDelay = obs->players == 2 && delay >= 6 && response + 3 <= delay;
        bool winningRace = obs->players == 2 && !active.moves.empty() && active.preparations == 0 &&
                           active.target >= 0 && hostile(active.target) && cells[active.target].kind == 2 &&
                           int(active.moves.size()) < delay;
        bool canSave = response <= delay || plan.power >= deficit;
        bool hopelessWhileAttacking = !canSave && !active.moves.empty() && active.preparations == 0 &&
                                      int(active.moves.size()) <= delay + 2;
        if (canDelay) {
            reliefSource = plan.first.from;
            reliefNext = plan.first.to;
        } else if (plan.first.from >= 0) {
            float baseUrg = ((obs->players == 2) && !winningRace && !hopelessWhileAttacking) ? 350.f : 48.0f;
            float emergency =
                baseUrg + 2.6f * std::min(deficit, plan.power) / (1.f + std::min(delay, response) * .6f);
            bid(plan.first, emergency, home);
        }
        for (int i = 1; i < allies; ++i) {
            int c = queue[i], d = distance[c];
            if (d > delay)
                break;
            int parent = pathNext[c];
            if (cells[c].army > 1 && !canDelay && plan.first.from < 0) {
                float delivered = std::min(deficit + 3, pathNeed[c]);
                float value = 26 + 3.4f * delivered / (.7f + d);
                if (pathNeed[c] >= deficit)
                    value += 12.f / (.5f + d);
                bid({c, parent, false}, value, home);
            }
        }
        for (int c : edges[danger])
            if (mine(c) && c != home && cells[c].army > 1) {
                int hit = std::min(cells[danger].army, cells[c].army - 1);
                float val = 24 + 2.8f * std::min(hit, deficit + 5);
                if ((obs->players == 2) && !winningRace && cells[danger].seen == tick &&
                    cells[c].army - 1 > cells[danger].army)
                    val += 450.f;
                bid({c, danger, false}, val, home);
            }
    }
    // Enumerate short simple paths for the next expansion command. Walking
    // through a friendly stack explicitly credits its troops only once.
    void walk(int c, int force, int depth, int *path, Move first, float sum, float startCost) {
        for (int v : edges[c]) {
            if (wall(v) || std::find(path, path + depth + 1, v) != path + depth + 1)
                continue;
            bool ours = mine(v);
            int troops = force - 1 + (ours ? cells[v].army : -guard(v));
            if (troops < 1)
                continue;
            Move m = depth ? first : Move{c, v, false};
            float gain = ours ? -.25f : cellReward[v];
            if (!ours && cells[v].kind)
                gain += cells[v].kind == 2 ? (live > 2 ? 140.f : 12.f) : 7.f;
            if (!ours)
                gain -= std::min(live > 2 ? 9.f : 4.f, (live > 2 ? .20f : .095f) * guard(v));
            if (obs->players == 2 && !ours)
                gain += hostile(v) ? battleRebate * std::min(36, guard(v)) : -neutralPrice * guard(v);
            if (enemyPower[v] >= troops)
                gain -= std::min(3.f, .15f * troops);
            if (ours && v == lastFrom && c == lastTo)
                gain -= 1.4f;
            float total = sum + gain;
            // A tiny stack that can open the same land leaves the producer
            // available for a later expedition. Reward fresh scouting early.
            float value = (total + std::min(2, interest[v]) * .06f - startCost) / (depth + 1.f);
            if (!ours)
                bid(m, value, v);
            if (depth < 3 && troops > 1) {
                path[depth + 1] = v;
                walk(v, troops, depth + 1, path, m, total, startCost);
            }
        }
    }
    float neutralPrice = 0.f, battleRebate = 0.f;
    void priceTroops() {
        if (obs->players != 2)
            return;
        int them = 1 - seat;
        float ours = std::max(0.f, float(obs->total_army[seat] - obs->total_land[seat]));
        float opponent = std::max(0.f, float(obs->total_army[them] - obs->total_land[them]));
        float ratio = (ours + 30.f) / (opponent + 30.f);
        neutralPrice = std::clamp(0.88f - (ratio - 1.f) * 0.74f, .02f, 1.55f);
        battleRebate = 0.07f * std::clamp(ratio, .6f, 1.6f);
    }
    // Enemy land that can be held through the next income pulse swings one
    // troop to each side of the balance. Prefer a weak square with further
    // enemy land beyond it, so the same column can threaten several captures.
    void valueEnemyLand() {
        int startT = 75;
        if (obs->players != 2 || tick < startT || enemies.empty())
            return;
        float timeInCycle = (tick % 50) / 50.f;
        float cycW = 1.15f;
        for (int c = 0; c < n; ++c) {
            if (!hostile(c) || cells[c].kind)
                continue;
            int enemyNeighbours = 0;
            for (int v : edges[c])
                enemyNeighbours += hostile(v);
            float safety = enemyPower[c] < 5 ? 1.f : .55f;
            cellReward[c] += safety * (.26f * enemyNeighbours + cycW * timeInCycle);
        }
    }
    void expansion() {
        int path[6];
        int scanned = 0;
        for (int c : mobile) {
            if ((++scanned % 32) == 0 && expired())
                break;
            if (frontier[c] > 3)
                continue;
            path[0] = c;
            float price = std::min(1.5f, cells[c].army * .020f);
            if (cells[c].kind && tick >= 50)
                price += .45f;
            if (c == home && reserve > 1)
                price += 2.f;
            walk(c, cells[c].army, 0, path, {}, 0, price);
        }
    }
    // Reverse BFS fixes the number of commands. Among equal length routes,
    // minimize the starting army needed to cross every intermediate square.
    std::array<unsigned char, capacity> exposed{};
    std::array<int, capacity> reliefDistance{};
    void estimateExposure(int target) {
        std::fill_n(exposed.begin(), n, 0);
        for (int k = 0; k < n; ++k)
            if (hostile(k) || k == target) {
                int x = k % w, y = k / w;
                for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); ++yy)
                    for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); ++xx)
                        exposed[yy * w + xx] = 1;
            }
        flood({target}, reliefDistance, [&](int c) { return open(c) && !mine(c); });
    }
    // Search a second approach that keeps the column outside enemy vision.
    void covertRoutes(int target, int extra) {
        using Entry = std::pair<float, int>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
        std::array<float, capacity> cost;
        std::fill_n(cost.begin(), n, 1e20f);
        std::fill_n(distance.begin(), n, unreachable);
        cost[target] = 0;
        distance[target] = 0;
        pathNext[target] = -1;
        pathNeed[target] = guard(target) + extra + 1;
        heap.emplace(0.f, target);
        while (!heap.empty()) {
            auto [price, v] = heap.top();
            heap.pop();
            if (price != cost[v] || distance[v] > 28)
                continue;
            float edge = 1.f;
            if (v != target) {
                edge += 1.7f * (exposed[v] ? 1.f : occupancy[v] * .55f);
                edge += 0.06f * (mine(v) ? 0.f : std::min(60, guard(v)));
                if (mine(v))
                    edge -= std::min(.35f, (cells[v].army - 1) * .018f);
            }
            for (int c : edges[v])
                if (open(c) && price + edge < cost[c]) {
                    cost[c] = price + edge;
                    distance[c] = distance[v] + 1;
                    pathNext[c] = v;
                    pathNeed[c] = std::max(2, pathNeed[v] + 1 +
                                                  (v == target ? 0
                                                   : mine(v)   ? -cells[v].army
                                                               : guard(v)));
                    heap.emplace(cost[c], c);
                }
        }
    }
    // Count defenders that can arrive between first sight and impact.
    std::array<float, capacity> sightRisk{}, revealedCost{}, secretCost{};
    std::array<int, capacity> fastNext{}, fastDistance{}, fastNeed{};
    void predictedVision() {
        for (int c = 0; c < n; ++c) {
            if (exposed[c]) {
                sightRisk[c] = 1;
                continue;
            }
            float largest = 0, sum = 0;
            for (int y = std::max(0, c / w - 1); y <= std::min(h - 1, c / w + 1); ++y)
                for (int x = std::max(0, c % w - 1); x <= std::min(w - 1, c % w + 1); ++x) {
                    int v = y * w + x;
                    float p = hostile(v) ? 1.f : occupancy[v];
                    largest = std::max(largest, p);
                    sum += p;
                }
            // Neighboring occupancies are correlated: a whole enemy province
            // should not count as nine independent sightings.
            sightRisk[c] = std::min(1.f, largest + .09f * (sum - largest) * (1.f - largest));
        }
    }
    // Once the first visible move gives away an attack, disappearing on a
    // later square does not restore surprise. Compute the fast continuation
    // in the alerted state, then the best approach in the concealed state.
    void alarmRoutes(int target, int extra) {
        using Item = std::pair<float, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
        int rival = 1 - seat;
        float premium = std::clamp(
            .95f + .008f * std::max(0, int(obs->total_army[rival] - obs->total_land[rival])), 1.f, 3.0f);
        auto edge = [&](int v) {
            float toll = v == target
                             ? 0.f
                             : (mine(v) ? -.012f * std::min(30, available(v)) : .043f * std::min(85, guard(v)));
            return 1.f + toll;
        };
        std::fill_n(revealedCost.begin(), n, 1e20f);
        std::fill_n(fastDistance.begin(), n, unreachable);
        revealedCost[target] = 0;
        fastDistance[target] = 0;
        fastNext[target] = -1;
        fastNeed[target] = guard(target) + extra + 1;
        heap.emplace(0, target);
        while (!heap.empty()) {
            auto [cost, v] = heap.top();
            heap.pop();
            if (cost != revealedCost[v] || fastDistance[v] >= 29)
                continue;
            float step = edge(v) + premium;
            for (int c : edges[v])
                if (open(c) && cost + step < revealedCost[c]) {
                    revealedCost[c] = cost + step;
                    fastDistance[c] = fastDistance[v] + 1;
                    fastNext[c] = v;
                    fastNeed[c] = std::max(2, fastNeed[v] + 1 +
                                                  (v == target ? 0
                                                   : mine(v)   ? -cells[v].army
                                                               : guard(v)));
                    heap.emplace(revealedCost[c], c);
                }
        }
        std::fill_n(secretCost.begin(), n, 1e20f);
        std::fill_n(distance.begin(), n, unreachable);
        secretCost[target] = 0;
        distance[target] = 0;
        pathNext[target] = -1;
        pathNeed[target] = fastNeed[target];
        heap.emplace(0, target);
        // First sight switches to the fast route. Seed all observation
        // boundaries with the cost of the revealed suffix.
        for (int c = 0; c < n; ++c)
            if (fastDistance[c] < unreachable && sightRisk[c] >= .70f) {
                secretCost[c] = revealedCost[c];
                distance[c] = fastDistance[c];
                pathNext[c] = fastNext[c];
                pathNeed[c] = fastNeed[c];
                heap.emplace(secretCost[c], c);
            }
        while (!heap.empty()) {
            auto [cost, v] = heap.top();
            heap.pop();
            if (cost != secretCost[v] || distance[v] >= 29)
                continue;
            float step = edge(v) + .7f * sightRisk[v];
            for (int c : edges[v])
                if (open(c) && sightRisk[c] < .70f && cost + step < secretCost[c]) {
                    secretCost[c] = cost + step;
                    distance[c] = distance[v] + 1;
                    pathNext[c] = v;
                    pathNeed[c] = std::max(2, pathNeed[v] + 1 +
                                                  (v == target ? 0
                                                   : mine(v)   ? -cells[v].army
                                                               : guard(v)));
                    heap.emplace(secretCost[c], c);
                }
        }
        // Store one common suffix per vertex. A fast suffix that leaves
        // sight could otherwise accidentally re-enter a different hidden path.
        for (int c = 0; c < n; ++c)
            if (distance[c] < unreachable && pathNext[c] >= 0 && distance[pathNext[c]] >= distance[c]) {
                pathNext[c] = fastNext[c];
            }
    }

    float readyDefense(int root, int target, const std::vector<int> &march, int prep, int spare,
                       int intercept) {
        int steps = int(march.size()), warning = steps + prep;
        if (!exposed[root]) {
            warning = 1;
            for (int j = 0; j < steps; ++j)
                if (exposed[march[j]] || occupancy[march[j]] > .80f) {
                    warning = steps - j;
                    break;
                }
        }
        float risk = sightRisk[root], expected = risk * (steps + prep);
        for (int j = 0; j < steps; ++j) {
            float stronger = std::max(risk, sightRisk[march[j]]);
            expected += (stronger - risk) * (steps - j);
            risk = stronger;
        }
        warning = std::max(warning, int(expected + .5f));
        int located = 0, first = 0, second = 0, firstDist = 0, secondDist = 0;
        for (int e : enemies)
            if (e != target && cells[e].seen + 3 >= tick) {
                int excess = std::max(0, guard(e) - 1);
                located += excess;
                int d = reliefDistance[e];
                if (d > warning || std::find(march.begin(), march.end(), e) != march.end())
                    continue;
                if (excess > first) {
                    second = first;
                    secondDist = firstDist;
                    first = excess;
                    firstDist = d;
                } else if (excess > second) {
                    second = excess;
                    secondDist = d;
                }
            }
        float next = (firstDist + secondDist <= warning ? .70f : .15f) * second;
        float unlocated =
            std::min(190.f, 0.19f * std::max(0, spare - located) * std::min(1.f, (warning + 1) / 10.f));
        float defEst = std::max(.70f * intercept, 0.78f * (first + next) + unlocated);

        return defEst;
    }
    void routes(int target, int extra) {
        int count = flood({target}, distance, [&](int c) { return open(c); });
        pathNeed[target] = (mine(target) ? 1 : guard(target) + 1) + extra;
        pathNext[target] = -1;
        for (int i = 1; i < count; ++i) {
            int c = queue[i], need = 100000000, parent = -1;
            for (int v : edges[c])
                if (v >= 0 && distance[v] + 1 == distance[c]) {
                    int value = pathNeed[v] + 1;
                    if (v != target)
                        value = std::max(2, value + (mine(v) ? -cells[v].army : guard(v)));
                    if (value < need || (value == need && mine(v) && !mine(parent))) {
                        need = value;
                        parent = v;
                    }
                }
            pathNeed[c] = need;
            pathNext[c] = parent;
        }
    }
    int focal = -1;
    std::array<int, capacity> focalDist;
    std::array<float, capacity> likelihood{}, information{}, forceValue{}, hiddenKing{};
    std::array<int, capacity> landmarkDistance[6];
    // Estimate the value of revealing a cell from distinct early contacts and
    // the still-unseen spawn region. Observed capitals override the estimate.
    // Recover the duel generator's distribution conditional on the *visible*
    // obstacle mask and our own spawn. Neutral cities were obstacles when
    // the two spawns were drawn. Rejected pairs gradually relax the ratio.
    std::array<float, capacity> shape{}, spawnPrior{};
    std::array<int, capacity> shapeQueue, shapeDist;
    std::array<int, capacity> shapeStamp{};
    int shapeCursor = 0, shapeSerial = 0;
    bool priorReady = false;
    bool spawnBlocked(int v) const { return wall(v) || cells[v].kind == 1; }
    void buildPrior() {
        if (priorReady || obs->players != 2 || n > 1024)
            return;
        static const auto weights = [] {
            std::array<float, 15> out{};
            float value = int(std::pow(1.18, 15));
            for (int d = 1; d <= 14; ++d) {
                out[d] = value;
                value /= d < 7 ? 1.18f : 1.1f;
                if (d < 5)
                    value /= 1.6f;
            }
            return out;
        }();
        int stepChunk = 120;
        for (int end = std::min(n, shapeCursor + stepChunk); shapeCursor < end; ++shapeCursor) {
            int source = shapeCursor;
            if (spawnBlocked(source))
                continue;
            int tail = 1, first = 0;
            ++shapeSerial;
            shapeQueue[0] = source;
            shapeDist[source] = 0;
            shapeStamp[source] = shapeSerial;
            for (int j = 0; j < tail; ++j) {
                int c = shapeQueue[j], d = shapeDist[c] + 1;
                if (d > 14)
                    continue;
                for (int v : edges[c])
                    if (!spawnBlocked(v) && shapeStamp[v] != shapeSerial) {
                        shapeStamp[v] = shapeSerial;
                        shapeQueue[tail++] = v;
                        shapeDist[v] = d;
                        if (d != 1 || ++first <= 3)
                            shape[source] += weights[d];
                    }
            }
        }
        if (shapeCursor < n)
            return;
        std::array<float, 101> thresholds{}, density{}, mass{};
        for (int r = 0; r <= 100; ++r)
            thresholds[r] = 1.f - std::pow(.5f + .005f * r, 4.f) - .02f;
        auto retry = [&](float a, float b) {
            float ratio = std::min(a, b) / std::max(1.f, std::max(a, b));
            return int(std::lower_bound(thresholds.begin(), thresholds.end(), ratio, std::greater<float>()) -
                       thresholds.begin());
        };
        int total = 0;
        for (int a = 0; a < n; ++a)
            if (shape[a] > 0)
                for (int b = a + 1; b < n; ++b)
                    if (shape[b] > 0 && md(a, b) >= 15) {
                        ++total;
                        ++density[retry(shape[a], shape[b])];
                    }
        if (total) {
            float surviving = 1, accepted = 0;
            for (int r = 0; r <= 100; ++r) {
                accepted += density[r] / total;
                mass[r] = surviving;
                surviving *= std::max(0.f, 1 - accepted);
            }
            for (int r = 99; r >= 0; --r)
                mass[r] += mass[r + 1];
            for (int c = 0; c < n; ++c)
                if (shape[c] > 0 && md(home, c) >= 15)
                    spawnPrior[c] = 0.025f + (1.f - 0.025f) * mass[retry(shape[home], shape[c])] / mass[0];
        }
        priorReady = true;
    }

    // On duel maps, balanced pairs of neutral cities start with the same army.
    // Distinct cities may also have equal prices by chance. Marginalize over
    // possible partners, keeping a nonzero floor for singles and unseen partners.
    void readCityPairs() {
        if (!newCityEvidence || obs->players != 2 || !kings.empty())
            return;
        newCityEvidence = false;
        std::fill_n(twinEvidence.begin(), n, 1.f);
        if (pricedCities.size() < 1 || pricedCities.size() > 40)
            return;
        if ((pricedCities.size() < 2))
            return;
        std::vector<std::array<int, capacity>> ranges(pricedCities.size());
        auto pass = [&](int c) { return !wall(c); };
        for (size_t i = 0; i < pricedCities.size(); ++i)
            flood({pricedCities[i]}, ranges[i], pass);
        for (size_t i = 0; i < pricedCities.size(); ++i) {
            int a = pricedCities[i], near = ranges[i][home];
            if (near > 12)
                continue;
            std::vector<int> partners;
            for (size_t j = 0; j < pricedCities.size(); ++j)
                if (cityPrice[pricedCities[j]] == cityPrice[a] && ranges[j][home] >= near + 4)
                    partners.push_back(int(j));
            if (partners.empty()) {
                continue;
            }
            for (int c = 0; c < n; ++c) {
                if (cells[c].seen >= 0 || !open(c))
                    continue;
                float bestFit = 0;
                for (int j : partners) {
                    int error = std::abs(ranges[i][c] - ranges[j][home]) + std::abs(ranges[j][c] - near);
                    bestFit = std::max(bestFit, 1.f / (1.f + .11f * error * error));
                }
                twinEvidence[c] *= .7f + 1.6f * bestFit;
            }
        }
    }

    void locate() {
        readCityPairs();
        auto pass = [&](int c) { return open(c); };
        if (!kings.empty()) {
            float high = -1e20f;
            for (int c : kings) {
                int p = cells[c].owner;
                float value =
                    1.f / (4 + std::min(50, ownDist[c])) *
                    std::clamp(float(obs->total_army[seat] + 8) / (obs->total_army[p] + 8), .40f, 2.5f);
                if (c == focal)
                    value *= 1.15f;
                if (value > high) {
                    focal = c;
                    high = value;
                }
            }
        } else if (tick % 5 == 0 || lastProbeTick + 1 == tick || focal < 0 || cells[focal].seen >= 0) {
            int anchor = -1, earliest = 100000000;
            for (int c = 0; c < n; ++c)
                if (cells[c].firstEnemy >= 0 && cells[c].firstEnemy < earliest) {
                    anchor = c;
                    earliest = cells[c].firstEnemy;
                }
            const int maxLM = 3;
            std::array<int, 6> landmarks{anchor, -1, -1, -1, -1, -1};
            for (int j = 1; j < maxLM && anchor >= 0; ++j) {
                int when = 100000000;
                for (int c = 0; c < n; ++c)
                    if (cells[c].firstEnemy >= 0 && cells[c].firstEnemy < when) {
                        bool separate = true;
                        for (int i = 0; i < j; ++i)
                            if (landmarks[i] >= 0 && md(c, landmarks[i]) < 5)
                                separate = false;
                        if (separate) {
                            landmarks[j] = c;
                            when = cells[c].firstEnemy;
                        }
                    }
            }
            for (int j = 0; j < maxLM; ++j)
                if (landmarks[j] < 0)
                    continue;
                else if (obs->players == 2) {
                    int at = cells[landmarks[j]].firstEnemy;
                    flood({landmarks[j]}, landmarkDistance[j], [&](int x) {
                        if (enemyExcludedThrough[x] > at)
                            return false;
                        return open(x) || (at > 110 && cells[x].seen < 0 && obs->fog_obstacles[x]);
                    });
                } else
                    flood({landmarks[j]}, landmarkDistance[j], pass);
            // Reject impossible spawns and weight reachable unseen territory.
            std::array<unsigned char, capacity> hasNearCity{};
            if ((obs->players == 2)) {
                for (int c = 0; c < n; ++c) {
                    bool isCityCand = (cells[c].seen < 0 && obs->fog_obstacles[c]) || cells[c].kind == 1;
                    if (!isCityCand)
                        continue;
                    int cy = c / w, cx = c % w;
                    for (int y = std::max(0, cy - 6); y <= std::min(h - 1, cy + 6); ++y) {
                        int rem = 6 - std::abs(y - cy);
                        for (int x = std::max(0, cx - rem); x <= std::min(w - 1, cx + rem); ++x)
                            hasNearCity[y * w + x] = 1;
                    }
                }
                if (tick >= 55) {
                    std::fill_n(compSize.begin(), n, 0);
                    for (int s = 0; s < n; ++s) {
                        if (compSize[s] || !open(s) || mine(s) || (obs->visible[s] && !hostile(s)))
                            continue;
                        int head = 0, tail = 0;
                        queue[tail++] = s;
                        compSize[s] = -1;
                        while (head < tail) {
                            int u = queue[head++];
                            for (int v : edges[u])
                                if (v >= 0 && !compSize[v] && open(v) && !mine(v) &&
                                    (!obs->visible[v] || hostile(v))) {
                                    compSize[v] = -1;
                                    queue[tail++] = v;
                                }
                        }
                        for (int k = 0; k < tail; ++k)
                            compSize[queue[k]] = tail;
                    }
                }
            }
            const int minEnemyComp =
                obs->players == 2 ? std::max(0, int(obs->total_land[1 - seat]) - enemyLosses - 6) : 0;
            float total = 0;
            for (int c = 0; c < n; ++c) {
                float prob = 1;
                if (cells[c].seen >= 0 || !open(c) || homeDist[c] >= unreachable)
                    prob = 0;
                if (md(c, home) < (obs->players == 2 ? 15 : std::max(9, 16 - obs->players)))
                    prob = 0;
                if ((obs->players == 2) && prob > 0 && !hasNearCity[c])
                    prob = 0;
                if ((obs->players == 2) && prob > 0 && tick >= 55 && compSize[c] < minEnemyComp)
                    prob *= 0.04f;
                for (int j = 0; j < maxLM && landmarks[j] >= 0; ++j) {
                    int dist = landmarkDistance[j][c];
                    if (obs->players == 2) {
                        int at = cells[landmarks[j]].firstEnemy;
                        if (dist > earliestLandLimit[landmarks[j]])
                            prob *= 0.01f;
                        float spread = std::clamp(at * .07f, 3.5f, 11.f);
                        float wt = j < 3 ? 0.13f : 0.08f;
                        prob *= 1.f / (1.f + wt * std::abs(dist - spread));
                    } else
                        prob *= 1.f / (1 + .075f * std::abs(dist - 4));
                }
                if (!enemies.empty())
                    prob *= 1.f / (1 + (obs->players == 2 ? 0.14f : .24f) * contact[c]);
                if (priorReady && prob > 0)
                    prob *= spawnPrior[c];
                if (obs->players == 2 && prob > 0)
                    prob *= originSupport(c) * std::clamp(twinEvidence[c], .12f, 9.f);
                likelihood[c] = prob;
                total += prob;
            }
            float scale = total > 0 ? 1.f / total : 0;
            for (int c = 0; c < n; ++c) {
                float mass = 0;
                for (int y = std::max(0, c / w - 1); y <= std::min(h - 1, c / w + 1); ++y)
                    for (int x = std::max(0, c % w - 1); x <= std::min(w - 1, c % w + 1); ++x)
                        mass += likelihood[y * w + x];
                information[c] = mass * scale;
            }
            for (int c = 0; c < n; ++c)
                hiddenKing[c] = likelihood[c] * scale;
            float high = 0;
            for (int c = 0; c < n; ++c)
                if (likelihood[c] > 0) {
                    float mass = 0;
                    for (int y = std::max(0, c / w - 2); y <= std::min(h - 1, c / w + 2); ++y)
                        for (int x = std::max(0, c % w - 2); x <= std::min(w - 1, c % w + 2); ++x)
                            mass += likelihood[y * w + x];
                    float score = (4 * likelihood[c] + mass) / (1 + .045f * ownDist[c]);
                    if (c == focal)
                        score *= 1.08f;
                    if (score > high) {
                        high = score;
                        focal = c;
                    }
                }
            if (high == 0)
                focal = -1;
        }
        flood({focal}, focalDist, pass);
        for (int c = 0; c < n; ++c) {
            if (kings.empty() && !enemies.empty() && !mine(c))
                cellReward[c] += std::min(1.3f, information[c] * 19.f);
            float hunt = 1.f / (1 + .12f * focalDist[c]);
            float fight = 1.f / (1 + .25f * contact[c]);
            int detour = std::max(0, homeDist[c] + focalDist[c] - focalDist[home]);
            float central = (.75f + .38f / (1 + .25f * detour));
            forceValue[c] = central * (0.45f * hunt + .18f * fight) * (tick < 95 ? .12f : 1.f);
        }
    }
    static constexpr int horizon = 18, width = 72;
    struct March {
        float acquiredThreat = 0, continuationValue = 0;
        std::array<short, horizon + 1> path{};
        int force = 0, initial = 0;
        float loot = 0, gatheredPrice = 0, merit = 0;
    };
    std::array<March, width> layer;
    std::vector<March> nextLayer;
    std::array<int, capacity> strongestRoute;

    float enemyMobileArmy = 0, estimatedGarrison = 0;
    std::array<float, capacity> distanceToAttack{}, armyCostPerStep{};

    // A stack that barely reaches a capital and one that brings a decisive
    // surplus have different uses. The return saturates once relief is covered.
    void priceAttackRoutes() {
        int enemy = 1 - seat;
        enemyMobileArmy = std::max(0.f, float(obs->total_army[enemy] - obs->total_land[enemy]));
        estimatedGarrison = kings.empty() ? std::min(37.f, 6.f + .12f * enemyMobileArmy) : float(guard(focal));
        for (int c = 0; c < n; ++c) {
            distanceToAttack[c] = std::max(0.f, float(focalDist[c]) - (kings.empty() ? 1.4f : 0.f));
            armyCostPerStep[c] = 1.05f + .4f * occupancy[c] + (hostile(c) ? .30f : 0.f);
        }
    }
    float attackPotential(int c, int force, float extraSteps = 0.f) const {
        float steps = std::max(0.f, distanceToAttack[c] - extraSteps);
        float relief = std::min(80.f, .20f * enemyMobileArmy) * std::min(1.f, .12f * steps);
        float required = estimatedGarrison + armyCostPerStep[c] * steps + relief + 3.f;
        float ratio = std::clamp(force / std::max(4.f, required), 0.f, 4.f);
        float odds = ratio * ratio / (1.f + ratio * ratio);
        float access = 1.f / (1.f + .12f * steps + .0027f * steps * steps);
        return 88.f * odds * access + (kings.empty() ? 7.f * std::min(.7f, information[c]) * odds : 0.f);
    }
    void campaign() {
        bool priceAttack = obs->players == 2 && focal >= 0 && tick >= 65;
        if (priceAttack)
            priceAttackRoutes();
        int count = 0;
        for (int depth = 1; depth <= horizon; ++depth) {
            nextLayer.clear();
            auto extend = [&](const March &prev, int v) {
                if (wall(v) || prev.force < 2 ||
                    std::find(prev.path.begin(), prev.path.begin() + depth, v) != prev.path.begin() + depth)
                    return;
                bool ours = mine(v);
                int g = guard(v);
                int force = prev.force - 1 + (ours ? g : -g);
                if (force < 1)
                    return;
                int s = prev.path[0], first = depth == 1 ? v : prev.path[1];
                float loot = prev.loot;
                float price = prev.gatheredPrice;
                float acquiredThreat = prev.acquiredThreat;
                if (ours) {
                    loot -= .23f;
                    if (priceAttack && g > 2)
                        acquiredThreat += .35f * attackPotential(v, g - 1);
                    price += std::min(250, g - 1) * forceValue[v] * (g < 10 ? .50f : .99f);
                } else {
                    loot += cellReward[v] + (hostile(v) ? .85f : 0.f) - std::min(16.f, g * .13f);
                    if (cells[v].kind == 1)
                        loot += hostile(v) ? 26.f : std::clamp(4.f + .025f * (tick - 100), 4.f, 16.f);
                    if (cells[v].kind == 2)
                        loot += live > 2 ? 160.f : 12.f;
                    if (enemyPower[v] > force && depth <= 3)
                        loot -= std::min(20.f, .50f * std::min(force, enemyPower[v]));
                    if (obs->players == 2)
                        loot += hostile(v) ? battleRebate * std::min(48, g) : -neutralPrice * g;
                    if (cells[v].seen < 0)
                        loot += .25f;
                    if (kings.empty() && cells[v].seen < 0 && focalDist[v] <= 6)
                        loot += .65f;
                }
                if (obs->players == 2 && kings.empty() && tick >= 110 && depth <= 8 && information[v] > .002f) {
                    int dx = v % w - prev.path[depth - 1] % w, dy = v / w - prev.path[depth - 1] / w;
                    int vx = v % w, vy = v / w;
                    float discovery = 0;
                    for (int offset = -1; offset <= 1; ++offset) {
                        int x = vx + dx + (dx ? 0 : offset), y = vy + dy + (dy ? 0 : offset);
                        if (x < 0 || x >= w || y < 0 || y >= h)
                            continue;
                        int z = y * w + x;
                        if (cells[z].seen >= 0 || !hiddenKing[z])
                            continue;
                        bool newSight = true;
                        for (int j = 0; j < depth - 1; ++j)
                            if (std::abs(x - prev.path[j] % w) <= 1 && std::abs(y - prev.path[j] / w) <= 1) {
                                newSight = false;
                                break;
                            }
                        if (newSight)
                            discovery += hiddenKing[z];
                    }
                    float discW = 65.0f;
                    loot += discW * discovery * (1.f + 0.85f * std::min(45, force) / 45.f);
                }
                float delivery =
                    std::min(250, force) * forceValue[v] - std::min(250, prev.initial) * forceValue[s] - price;
                if (pressAttack && !kings.empty() && hostile(v) && cells[v].kind == 2)
                    loot += 120.f;
                float advance = std::clamp(focalDist[s] - focalDist[v], -15, 15) * 0.18f;
                float rhythm = tick < 60 ? 1.f : 1.32f - .58f * (tick % 50) / 49.f;
                float changeInThreat =
                    priceAttack ? attackPotential(v, force) - attackPotential(s, prev.initial) - acquiredThreat
                                : 0.f;
                float merit = loot + rhythm * delivery + advance + .50f * changeInThreat;
                float score = merit / (depth + (priceAttack ? 1.6f : 2.5f));
                if (depth == 1 && cells[v].kind == 2 && hostile(v))
                    score = 10000;
                bid({s, first, false}, score, v);
                if (depth == horizon || force < 2)
                    return;
                March next = prev;
                next.path[depth] = short(v);
                next.force = force;
                next.loot = loot;
                next.gatheredPrice = price;
                next.merit = merit + .04f * std::min(120, force);
                next.acquiredThreat = acquiredThreat;
                next.continuationValue = next.merit;
                if (priceAttack)
                    next.continuationValue += attackPotential(v, force, 4.f) - attackPotential(v, force) +
                                              .04f * std::min(150, force);
                nextLayer.push_back(next);
            };
            if (depth == 1) {
                for (int s : mobile) {
                    if (s == home && reserve > 1)
                        continue;
                    March start;
                    start.path[0] = short(s);
                    start.force = start.initial = cells[s].army;
                    for (int v : edges[s])
                        extend(start, v);
                }
            } else
                for (int i = 0; i < count; ++i) {
                    const auto &p = layer[i];
                    int c = p.path[depth - 1];
                    for (int v : edges[c])
                        extend(p, v);
                }
            if (nextLayer.empty() || expired())
                break;
            auto better = [](const March &a, const March &b) { return a.merit > b.merit; };
            // Two marches at the same depth and destination can offer quite
            // different attacks. Keep the best-scoring march and the one that
            // would arrive with the most troops. If they coincide, keep it once.
            std::fill_n(mark.begin(), n, -1);
            std::fill_n(strongestRoute.begin(), n, -1);
            for (int i = 0; i < int(nextLayer.size()); ++i) {
                int cell = nextLayer[i].path[depth];
                int &bestScore = mark[cell];
                int &mostTroops = strongestRoute[cell];
                if (bestScore < 0 || better(nextLayer[i], nextLayer[bestScore]))
                    bestScore = i;
                if (mostTroops < 0 || nextLayer[i].force > nextLayer[mostTroops].force ||
                    (nextLayer[i].force == nextLayer[mostTroops].force &&
                     better(nextLayer[i], nextLayer[mostTroops])))
                    mostTroops = i;
            }
            int unique = 0;
            for (int i = 0; i < int(nextLayer.size()); ++i) {
                int cell = nextLayer[i].path[depth];
                if (mark[cell] == i || strongestRoute[cell] == i)
                    nextLayer[unique++] = nextLayer[i];
            }
            count = std::min(width, unique);
            if (unique > count) {
                if (priceAttack) {
                    // Preserve some approaches whose return comes after a few
                    // more moves, alongside the routes paying off immediately.
                    int immediate = count * 2 / 3;
                    std::nth_element(nextLayer.begin(), nextLayer.begin() + immediate,
                                     nextLayer.begin() + unique, better);
                    std::nth_element(nextLayer.begin() + immediate, nextLayer.begin() + count,
                                     nextLayer.begin() + unique, [](const March &a, const March &b) {
                                         return a.continuationValue > b.continuationValue;
                                     });
                } else {
                    std::nth_element(nextLayer.begin(), nextLayer.begin() + count, nextLayer.begin() + unique,
                                     better);
                }
            }
            std::copy_n(nextLayer.begin(), count, layer.begin());
        }
    }
    struct Order {
        std::vector<Move> moves;
        bool reconnaissance = false;
        int optionalCaptures = 0, arrivalBy = -1, promisedForce = 0;
        float quality = 0;
        int preparations = 0, expected = 0, initialSteps = 0, advanced = 0;
        int target = -1, started = 0, progressed = 0, issued = 0;
    };
    Order active, proposed;
    std::array<int, capacity> nodeDepth, treeParent, treeOrder, treeArmy;
    std::array<bool, capacity> selected{};
    std::array<float, capacity> treeYield;
    std::array<int, capacity> reservedMarch{}, homeStamp{};
    int marchSerial = 0, homeSerial = 0;

    int tree(int root) {
        std::fill_n(nodeDepth.begin(), n, unreachable);
        treeOrder[0] = root;
        nodeDepth[root] = 0;
        treeParent[root] = -1;
        treeYield[root] = 0;
        int tail = 1;
        for (int i = 0; i < tail; ++i) {
            int c = treeOrder[i], d = nodeDepth[c];
            if (d >= 14)
                continue;
            for (int v : edges[c])
                if (mine(v) && reservedMarch[v] != marchSerial && nodeDepth[v] > d) {
                    float gain = treeYield[c] + std::min(300, available(c));
                    if (nodeDepth[v] == unreachable) {
                        nodeDepth[v] = d + 1;
                        treeOrder[tail++] = v;
                    } else if (gain <= treeYield[v])
                        continue;
                    treeParent[v] = c;
                    treeYield[v] = gain;
                }
        }
        return tail;
    }
    // Evaluate the prefixes of a connected gathering tree. Each selected edge
    // costs exactly one command, including bridges occupied by a single army.
    // A shared trunk is charged once. Issue orders in postorder before marching.
    enum class Objective { City, Scout, Capital };
    void assemble(int root, int target, const std::vector<int> &march, float worth, Objective style) {
        ++marchSerial;
        for (int c : march)
            if (mine(c))
                reservedMarch[c] = marchSerial;
        int tail = tree(root);
        for (int i = 0; i < tail; ++i) {
            int c = treeOrder[i];
            selected[c] = false;
            treeArmy[c] = available(c);
            if (c == home && reserve > 1)
                treeArmy[c] = cells[c].army / 2 >= reserve ? cells[c].army / 2 : 0;
        }
        if (treeArmy[root] == 0 && tail == 1)
            return;
        selected[root] = true;
        int power = 1 + treeArmy[root], moves = 0;
        int enemy = hostile(target) ? cells[target].owner : selectedEnemy;
        int spare =
            enemy < 0 ? std::max(0, strongestEnemy - 40) : int(obs->total_army[enemy] - obs->total_land[enemy]);
        int cost = 0, intercept = 0, worst = 0, loot = 0;
        for (int c : march) {
            cost += mine(c) ? 1 - cells[c].army : 1 + guard(c);
            worst = std::max(worst, cost);
            if (!mine(c))
                loot += hostile(c) ? 2 : 1;
            if (cells[c].seen >= 0)
                for (int v : edges[c])
                    if (hostile(v) && v != target && std::find(march.begin(), march.end(), v) == march.end())
                        intercept = std::max(intercept, guard(v) - 1);
        }
        if (style == Objective::Capital)
            spare = std::max(0, spare - guard(target));
        int steps = int(march.size());
        int maxR = decisive && style != Objective::City ? 27 : 14;
        for (int round = 0; round <= maxR && !expired(); ++round) {
            int turns = moves + steps;
            int growth = style == Objective::Capital && steps > 1 ? turns / 2 : 0;
            int homeBonus = 0;
            if (((obs->players == 2)) && home >= 0 && nodeDepth[home] != unreachable && selected[home] &&
                home != root && !(reserve > 1)) {
                int waitT = std::max(0, moves - nodeDepth[home]);
                homeBonus = waitT / 2;
            }
            int surplus = power + homeBonus - cost - growth;
            if (power + homeBonus > worst && surplus > 0) {
                float standing = 1;
                if (style != Objective::City && steps > 1) {
                    float need = style == Objective::Capital
                                     ? std::max(float(intercept) * .8f, std::min(220.f, spare * .26f))
                                     : std::max(float(intercept) * .70f, std::min(120.f, spare * .25f));
                    if (obs->players == 2 && style == Objective::Capital)
                        need = readyDefense(root, target, march, moves, spare, intercept);
                    need *= style == Objective::Capital ? Tuning::assaultForce : Tuning::scoutingForce;
                    standing = std::clamp((surplus + 3.f) / (need + 6.f), .01f, Tuning::maxForceRatio);
                    standing *= standing;
                    if (pressAttack && style == Objective::Capital && surplus > 4)
                        standing = std::max(standing, .38f);
                } else if (style == Objective::City && contact[target] <= 3)
                    standing = std::clamp((surplus + 6.f) / (intercept + 12.f), .10f, 1.f);
                float value = (worth * standing + loot) / (turns + 4.f);
                if (style != Objective::City && obs->players == 2) {
                    float arrivalRatio = (surplus + 3.f) / (.45f * spare + 10.f);
                    value *= std::pow(std::clamp(arrivalRatio, .15f, 2.30f), Tuning::survivorWeight);
                }
                if (style == Objective::City && !hostile(target) && tick < 350) {
                    float usable = std::max(0.f, float(obs->total_army[seat] - obs->total_land[seat]));
                    value *= std::clamp((usable - guard(target)) / (.70f * guard(target) + 10.f), .35f, 1.4f);
                }
                if (live > 2 && style == Objective::Capital && enemy >= 0) {
                    float odds = (obs->total_army[seat] + 22.f) / (obs->total_army[enemy] + 22.f);
                    value *= std::clamp(odds, .5f, 1.8f);
                }
                if (decisive && style != Objective::City) {
                    float opponent = std::max(18.f, float(spare));
                    float required =
                        style == Objective::Capital
                            ? std::max(18.f, readyDefense(root, target, march, moves, spare, intercept))
                            : std::max(18.f, .36f * opponent + 14.f);
                    float odds = std::clamp((surplus + 2.f) / (required + 6.f), .015f, 1.55f);
                    int slack = std::max(10, crossingAt - tick);
                    float urgency = 1.f + .018f * std::max(0, turns - slack);
                    value =
                        (style == Objective::Capital ? Tuning::urgentCapitalValue : Tuning::urgentScoutValue) *
                        odds * odds / ((1.f + .040f * turns) * urgency);
                }
                if (target == active.target)
                    value *= 1.10f;
                if (value > proposed.quality) {
                    proposed = {};
                    proposed.quality = value;
                    proposed.target = target;
                    proposed.reconnaissance = style == Objective::Scout;
                    proposed.started = proposed.progressed = tick;
                    if ((obs->players == 2) && nodeDepth[home] != unreachable && selected[home] &&
                        home != root) {
                        ++homeSerial;
                        for (int j = tail - 1; j >= 1; --j) {
                            int c = treeOrder[j];
                            if (!selected[c])
                                continue;
                            if (c == home)
                                homeStamp[c] = homeSerial;
                            if (homeStamp[c] == homeSerial && treeParent[c] >= 0)
                                homeStamp[treeParent[c]] = homeSerial;
                        }

                        for (int j = tail - 1; j >= 1; --j) {
                            int c = treeOrder[j];
                            if (selected[c] && homeStamp[c] != homeSerial)
                                proposed.moves.push_back({c, treeParent[c], c == home && reserve > 1});
                        }
                        for (int j = tail - 1; j >= 1; --j) {
                            int c = treeOrder[j];
                            if (selected[c] && homeStamp[c] == homeSerial)
                                proposed.moves.push_back({c, treeParent[c], c == home && reserve > 1});
                        }

                    } else {
                        for (int j = tail - 1; j >= 1; --j) {
                            int c = treeOrder[j];
                            if (selected[c])
                                proposed.moves.push_back({c, treeParent[c], c == home && reserve > 1});
                        }
                    }
                    proposed.preparations = int(proposed.moves.size());
                    proposed.initialSteps = proposed.preparations + int(march.size());
                    proposed.expected = surplus;
                    int c = root;
                    for (int v : march) {
                        proposed.moves.push_back({c, v, c == home && reserve > 1});
                        c = v;
                    }
                }
            }
            int bestLeaf = -1, add = 0, amount = 0;
            float high = 0;
            for (int j = 1; j < tail; ++j) {
                int c = treeOrder[j];
                if (selected[c] || treeArmy[c] == 0)
                    continue;
                int length = 0, gain = 0;
                for (int v = c; !selected[v]; v = treeParent[v]) {
                    ++length;
                    gain += treeArmy[v];
                }
                int maxM = decisive && style != Objective::City
                               ? 48
                               : (pressAttack && style != Objective::City ? Tuning::gatherLimit : 32);
                if (length + moves > maxM || gain == 0)
                    continue;
                float density = gain / (length + .5f);
                if (density > high) {
                    high = density;
                    bestLeaf = c;
                    add = length;
                    amount = gain;
                }
            }
            if (bestLeaf < 0)
                break;
            for (int c = bestLeaf; !selected[c]; c = treeParent[c])
                selected[c] = true;
            moves += add;
            power += amount;
        }
    }
    void expedition(int target, float worth, Objective style) {
        // Staging at the last friendly cell lets the assault gather several
        // distant reserves before stepping onto an exposed enemy square.
        bool covert = obs->players == 2 && style == Objective::Capital;
        if (covert) {
            estimateExposure(target);
            predictedVision();
        }
        int variants = covert ? 3 : 1;
        for (int lane = 0; lane < variants && !expired(); ++lane) {
            bool isAlarm = covert && lane == 2;
            if (isAlarm)
                alarmRoutes(target, std::clamp(strongestEnemy / 5, 12, 200));
            else if (style == Objective::Capital && covert && lane == 1)
                covertRoutes(target, std::clamp(strongestEnemy / 5, 12, 200));
            else
                routes(target, std::clamp(strongestEnemy / 5, 12, 200));

            std::array<Target, 6> gates;
            for (auto &g : gates)
                g = {-1, -1e20f};
            for (int c : owned)
                if (distance[c] >= 1 && distance[c] <= 25 && !mine(pathNext[c])) {
                    float mass = std::min(100, available(c));
                    for (int v : edges[c])
                        if (mine(v))
                            mass += .50f * std::min(100, available(v));
                    float score =
                        -distance[c] + .04f * mass - .035f * std::max(0, pathNeed[c] - (strongestEnemy / 5));
                    Target g{c, score};
                    for (auto &slot : gates)
                        if (g.value > slot.value)
                            std::swap(slot, g);
                }
            // A column assembled behind the front can stay outside the
            // opponent's vision for the first few moves of its march.
            std::array<Target, 3> stagingGates{};
            for (auto &g : stagingGates)
                g = {-1, -1e20f};
            if (covert)
                for (int c : owned) {
                    if (exposed[c] || distance[c] < 3 || distance[c] > 25 || !mine(pathNext[c]))
                        continue;
                    int at = c, approach = 0, pickups = 0, notice = 0;
                    while (at >= 0 && mine(at) && approach <= 6) {
                        if (exposed[at] && !notice)
                            notice = distance[at];
                        pickups += std::min(120, available(at));
                        at = pathNext[at];
                        ++approach;
                    }
                    if (at < 0 || approach > 6)
                        continue;
                    if (!notice)
                        notice = distance[at];
                    float local = std::min(130, available(c));
                    for (int v : edges[c])
                        if (mine(v) && !exposed[v])
                            local += .50f * std::min(100, available(v));
                    float score = -.76f * distance[c] - .35f * notice + .07f * local + .018f * pickups;
                    Target g{c, score};
                    for (auto &slot : stagingGates)
                        if (g.value > slot.value)
                            std::swap(slot, g);
                }
            std::vector<int> march;
            std::vector<Target> choices(gates.begin(), gates.end());
            choices.insert(choices.end(), stagingGates.begin(), stagingGates.end());
            for (auto gate : choices)
                if (gate.cell >= 0 && !expired()) {
                    march.clear();
                    bool alarmed = isAlarm && sightRisk[gate.cell] >= .70f;
                    for (int at = gate.cell; at != target && march.size() < 35;) {
                        int v = alarmed ? fastNext[at] : pathNext[at];
                        if (v < 0 || std::find(march.begin(), march.end(), v) != march.end())
                            break;
                        march.push_back(v);
                        at = v;
                        if (isAlarm && sightRisk[v] >= .70f)
                            alarmed = true;
                    }
                    if (march.empty() || march.back() != target)
                        continue;
                    assemble(gate.cell, target, march, worth, style);
                }
        }
    }
    void combat() {
        for (int e : enemies)
            if (cells[e].seen == tick && cells[e].army >= 3) {
                int power = cells[e].army;
                for (int c : edges[e])
                    if (mine(c) && cells[c].army >= 3) {
                        int sent = cells[c].army - 1;
                        if (c == home && reserve > 1 && cells[c].army <= power + 1)
                            continue;
                        float menace = std::max(0.f, 1.f - homeDist[e] / 12.f);
                        float worth = (.03f + menace * .23f) * std::min(power, sent);
                        if (sent > power)
                            worth += 1.0f + .055f * std::min(80, power);
                        if (cells[e].kind && sent <= power)
                            worth *= .4f;
                        if (sent < 4 || (sent < power && power < 8))
                            continue;
                        bid({c, e, false}, worth, e);
                    }
            }
    }

    int closestProducerDistance(int c) const {
        int best = md(home, c);
        for (int v : owned)
            if (cells[v].kind)
                best = std::min(best, md(v, c));
        return best;
    }
    float cityCommitment(int c) const {
        if (obs->players != 2 || hostile(c))
            return 1.f;
        int enemy = 1 - seat;
        int margin = int(obs->total_army[seat] - obs->total_army[enemy]) - guard(c);
        int cityGap = economicTowers[enemy] - int(obs->total_cities[seat]);
        int territory = int(obs->total_land[seat] - obs->total_land[enemy]);
        // Price in future production as well as troops that can reach the buyer.
        float balance = margin + .68f * territory + 14.f * cityGap;
        float safety = std::clamp((balance + 36.0f) / 50.f, 0.1f, 1.6f);
        if (kings.empty() && contact[c] >= 5 && reserve < 4)
            safety *= 2.3f;
        if (contact[c] < 4 && enemyPower[c] > 3)
            safety *= .45f;
        return safety;
    }
    float investment(int c) const {
        if (hostile(c))
            return live > 2 ? 73.f : 57.f;
        int land = 0, cities = 0;
        for (int p = 0; p < obs->players; ++p)
            if (p != seat && obs->alive[p]) {
                land = std::max(land, int(obs->total_land[p]));
                cities = std::max(cities, economicTowers[p]);
            }
        float ours = float(obs->total_army[seat]);
        float remainingArmyRatio = (ours - guard(c)) / (strongestEnemy + 12.f);
        float value = std::clamp(19.f + 15.f * (remainingArmyRatio - .80f) + .022f * (tick - 120), 11.f, 38.f);
        value += std::clamp((land - int(obs->total_land[seat])) * .15f +
                                4.f * (cities - int(obs->total_cities[seat])),
                            -5.f, 15.f);
        if (contact[c] < 3)
            value *= .72f;
        int producerDistance = closestProducerDistance(c);
        if (live > 2) {
            value *= contact[c] >= 4 ? 2.7f : .95f;
            if (producerDistance <= 4 && obs->total_cities[seat] < 2)
                value *= 1.5f;
        }
        if (producerDistance > 5 && contact[c] > 5)
            value *= .85f;
        return value;
    }
    // Optional field captures have a deadline. An interruption can consume their
    // slack; a lost outpost must never invalidate the remaining military orders.
    void trimOptionalCaptures() {
        if (active.arrivalBy < 0 || active.optionalCaptures <= 0)
            return;
        int skip = 0;
        int late = std::max(0, tick + int(active.moves.size()) - active.arrivalBy);
        while (skip < active.optionalCaptures && skip < int(active.moves.size())) {
            const auto m = active.moves[skip];
            int sent = mine(m.from) ? (m.half ? cells[m.from].army / 2 : cells[m.from].army - 1) : 0;
            bool lost = mine(m.to) || sent <= guard(m.to) || enemyPower[m.to] > sent - guard(m.to);
            if (skip >= late && !lost)
                break;
            ++skip;
        }
        if (skip) {
            active.moves.erase(active.moves.begin(), active.moves.begin() + skip);
            active.optionalCaptures -= skip;
            active.preparations -= skip;
            active.initialSteps -= skip;
        }
    }
    bool preservesArrival(const Order &offer) {
        if (active.arrivalBy < 0 || offer.target != active.target || offer.moves.empty() ||
            active.moves.empty())
            return true;
        auto old = projectSchedule(active.moves, active.preparations);
        if (old.force <= 0)
            return true;
        int remaining = std::max(active.arrivalBy - tick, int(active.moves.size()));
        if (int(offer.moves.size()) > remaining)
            return false;
        auto next = projectSchedule(offer.moves, offer.preparations);
        return next.force >= std::min(active.promisedForce, old.force);
    }

    void operations() {
        if (scoutResolved())
            active = {};
        trimOptionalCaptures();
        if (obs->players == 2 && active.preparations > 0 && int(active.moves.size()) > active.preparations) {
            // Completed branches need not be rebuilt. Launch from the staging
            // stack as soon as the entire remaining march is already affordable.
            int head = active.preparations;
            auto depart = active.moves[head];
            int force = mine(depart.from) ? cells[depart.from].army : 0;
            for (int j = head; j < int(active.moves.size()) && force > 1; ++j) {
                auto m = active.moves[j];
                force = (m.half ? force / 2 : force - 1) + (mine(m.to) ? cells[m.to].army : -guard(m.to));
                if (force <= 0) {
                    force = 0;
                    break;
                }
            }
            int objective = active.target;
            int threshold = cells[objective].kind == 1 && !hostile(objective)
                                ? 3
                                : std::max(5, int(.82f * active.expected));
            if (force >= threshold) {
                active.moves.erase(active.moves.begin(), active.moves.begin() + head);
                active.preparations = 0;
                active.optionalCaptures = 0;
            }
            while (active.preparations > 0 && !active.moves.empty()) {
                Move first = active.moves.front();
                if (!mine(first.from) || !mine(first.to) || cells[first.from].army > 1)
                    break;
                active.moves.erase(active.moves.begin());
                --active.preparations;
                active.optionalCaptures = std::max(0, active.optionalCaptures - 1);
            }
        }
        bool valid = false;
        if (!active.moves.empty() && !mine(active.target)) {
            Move m = active.moves.front();
            int send = mine(m.from) ? (m.half ? cells[m.from].army / 2 : cells[m.from].army - 1) : 0;
            valid = send > 0 && !wall(m.to) && (mine(m.to) || send > guard(m.to));
            if (valid && !mine(m.to) && enemyPower[m.from] > send + 4)
                valid = false;
        }
        if (!valid)
            active = {};
        bool marching = valid && active.advanced > 0 && !active.preparations && active.target >= 0 &&
                        (((hostile(active.target) && cells[active.target].kind == 2)));
        // Compare a new expedition with the commands that remain in the
        // current one. Work already completed must not be charged twice.
        float remainingValue = active.quality;
        if (valid && active.initialSteps > 0 && active.target >= 0 && cells[active.target].kind == 2)
            remainingValue *= std::clamp((active.initialSteps + 4.f) / (active.moves.size() + 4.f), 1.f, 5.f);
        if (!valid || (tick % 5 == 0 && !marching)) {
            proposed = {};
            float capV = pressAttack || decisive ? Tuning::capitalPressureValue : Tuning::capitalValue;
            float scoV = pressAttack ? Tuning::scoutPressureValue : Tuning::scoutValue;

            const float capitalValue = capV;
            const float scoutValue = scoV;
            for (int c : kings)
                if (!expired())
                    expedition(c, live > 2 ? 210.f : capitalValue, Objective::Capital);
            constexpr int scTick = 150;
            if (kings.empty() && focal >= 0 && !expired() && tick >= (live > 2 || pressAttack ? 75 : scTick))
                expedition(focal, live > 2 ? 52.f : scoutValue, Objective::Scout);
            std::vector<Target> cities;
            for (int c : structures) {
                int d = unreachable;
                for (int v : edges[c])
                    if (v >= 0)
                        d = std::min(d, ownDist[v] + 1);
                if (d <= 8)
                    cities.push_back({c, (hostile(c) ? 2.f : 1.f) / (2 + d)});
            }
            std::sort(cities.begin(), cities.end(), [](Target a, Target b) { return a.value > b.value; });
            for (int i = 0; i < std::min(4, int(cities.size())) && !expired(); ++i) {
                int c = cities[i].cell;
                float value = investment(c) * cityCommitment(c);

                if (pressAttack)
                    value *= hostile(c) ? 2.3f : 0.15f;
                if (obs->players == 2 && !hostile(c))
                    value *= std::clamp(1.15f - neutralPrice * 1.3f, .04f, 1.6f);

                expedition(c, value, Objective::City);
            }
            if (!proposed.moves.empty() && (!valid || preservesArrival(proposed)) &&
                (!valid || proposed.quality > remainingValue * (active.issued >= 3 ? 1.6f : 1.28f) ||
                 tick - active.progressed > 8)) {
                if (valid && active.arrivalBy >= 0 && proposed.target == active.target) {
                    proposed.arrivalBy = active.arrivalBy;
                    proposed.promisedForce = active.promisedForce;
                }
                active = proposed;
            }
        }
        if (!active.moves.empty()) {
            float opCap = (Tuning::maxCommitment);
            float opVal =
                (marching ? std::max(active.quality, float(remainingValue)) : active.quality) *
                (obs->players == 2 ? std::clamp(1.f + Tuning::commitmentPerMove * active.issued, 1.f, opCap)
                                   : 1.f);
            if ((obs->players == 2 && !marching))
                opVal = std::min(opVal, 310.f);
            bid(active.moves.front(), opVal, active.target);
        }
    }
    std::uint64_t stream = 0;
    unsigned draw() {
        stream ^= stream << 13;
        stream ^= stream >> 7;
        stream ^= stream << 17;
        return unsigned(stream >> 24);
    }
    std::array<Move, 50> book;
    float bookScore = -1e20f;
    std::array<int, capacity> simulated{}, visited{};
    int serial = 0, visitId = 0;
    bool useBook = true, scoredWithPrior = false;
    // Search complete dispatch schedules before the first land pulse. All
    // sampled boards treat unrevealed obstacles identically to mountains.
    // Economic ties are broken by scouting and by next-round frontier access.
    void openingSample() {
        ++serial;
        std::array<Move, 50> plan;
        std::array<int, 52> land;
        int count = 1, active = home, power = 1, garrison = 1, transit = -1;
        int delay = 14 + draw() % 14;
        int bias = int(draw() % 5);
        land[0] = home;
        simulated[home] = serial;
        for (int t = 0; t < 50; ++t) {
            if (t >= delay) {
                if (active == home || power < 2) {
                    active = home;
                    power = garrison;
                    transit = -1;
                }
                if (power >= 2) {
                    int chosen = -1;
                    if (transit >= 0) {
                        for (int v : edges[active])
                            if (v == transit)
                                chosen = v;
                        transit = -1;
                    }
                    float high = -1e20f;
                    if (chosen < 0)
                        for (int v : edges[active])
                            if (open(v) && simulated[v] != serial) {
                                int exits = 0;
                                for (int u : edges[v]) {
                                    if (open(u)) {
                                        if (simulated[u] != serial)
                                            ++exits;
                                    }
                                }
                                float score =
                                    (draw() % 1024) / 300.f + .16f * std::min(20, homeDist[v]) + exits * .21f;
                                if (bias < 3)
                                    score += .16f * (focalDist[home] - focalDist[v]);
                                if (power > 2 && !exits)
                                    score -= 3;
                                if (score > high) {
                                    high = score;
                                    chosen = v;
                                }
                            }
                    if (chosen < 0) {
                        // Seek the nearest unused exit through our occupied
                        // tiles. A different equal-cost exit gives a new wave.
                        ++visitId;
                        std::array<int, 52> openCells, steps, first;
                        int tail = 1;
                        openCells[0] = active;
                        steps[0] = 0;
                        first[0] = -1;
                        visited[active] = visitId;
                        for (int j = 0; j < tail; ++j) {
                            int c = openCells[j], d = steps[j];
                            if (d >= 6)
                                continue;
                            for (int v : edges[c])
                                if (open(v) && visited[v] != visitId) {
                                    int f = d ? first[j] : v;
                                    if (simulated[v] != serial) {
                                        float value = -1.4f * d + (draw() % 1024) / 700.f;
                                        if (value > high) {
                                            high = value;
                                            chosen = f;
                                            if (d == 1)
                                                transit = v;
                                            else
                                                transit = -1;
                                        }
                                    } else {
                                        visited[v] = visitId;
                                        first[tail] = f;
                                        steps[tail] = d + 1;
                                        openCells[tail++] = v;
                                    }
                                }
                        }
                    }
                    if (chosen >= 0) {
                        plan[t] = {active, chosen, false};
                        if (active == home)
                            garrison = 1;
                        --power;
                        if (simulated[chosen] != serial) {
                            simulated[chosen] = serial;
                            land[count++] = chosen;
                        } else
                            power += chosen == home ? garrison : 1;
                        active = chosen;
                        if (active == home)
                            garrison = power;
                    }
                }
            }
            if (t % 2)
                ++garrison;
        }
        int frontier = 0, extent = 0, forward = 0;
        float pos = 0;
        for (int j = 0; j < count; ++j) {
            int c = land[j], exits = 0;
            for (int v : edges[c])
                exits += open(v) && simulated[v] != serial;
            frontier += exits > 0;
            extent = std::max(extent, std::min(18, homeDist[c]));
            int progress = std::clamp(focalDist[home] - focalDist[c], -20, 20);
            forward = std::max(forward, progress);
            pos += progress;
        }
        float score = 12.f * count + .65f * frontier + .55f * extent + 1.1f * forward + .045f * pos;
        if (count >= 20)
            score += incomeFrontier(land, count);
        if (score > bookScore) {
            bookScore = score;
            book = plan;
        }
    }
    std::array<int, capacity> onRoute{};
    int stamp = 0;
    // Check short capital attacks against visible garrisons and nearby relief.
    // Fog makes the success margin an estimate even for a short route.
    void finishPath(int target, int *path, int depth) {
        if (depth == 3 && expired())
            return;
        int c = path[depth];
        if (depth > 0 && mine(c) && cells[c].army >= 3) {
            int force = cells[c].army;
            float resistance = 0;
            ++stamp;
            for (int j = 0; j <= depth; ++j)
                onRoute[path[j]] = stamp;
            for (int j = depth - 1; j >= 0; --j) {
                int v = path[j], t = depth - j;
                int growth = cells[v].owner < 0 ? 0
                                                : (tick + t - 1) / 50 - tick / 50 +
                                                      (cells[v].kind ? ((tick + t - 1) / 2 - tick / 2) : 0);
                force += mine(v) ? cells[v].army + growth - 1 : -guard(v) - growth - 1;
                if (force <= 0)
                    break;
                for (int e : edges[v])
                    if (hostile(e) && onRoute[e] != stamp && cells[e].owner == cells[target].owner)
                        resistance = std::max(resistance, float(guard(e) - 1));
            }
            if (force > 0) {
                float backup = 0;
                for (int e : enemies)
                    if (onRoute[e] != stamp && cells[e].owner == cells[target].owner &&
                        md(e, target) <= depth && cells[e].army >= 3)
                        backup = std::max(backup, float(guard(e) - 1));
                resistance = std::max(resistance, backup) + std::max(0, depth - 2) * 2;
                float certainty = (force + 2.f) / (resistance + 5.f);
                if (certainty > 1.35f) {
                    float score = (live > 2 ? 125.f : 55.f) * std::min(1.6f, certainty) / (depth + 1);
                    bid({c, path[depth - 1], false}, score, target);
                }
            }
        }
        if (depth == 6)
            return;
        for (int v : edges[c]) {
            if (wall(v) || std::find(path, path + depth + 1, v) != path + depth + 1)
                continue;
            if (ownDist[v] > 6 - depth && !mine(v))
                continue;
            path[depth + 1] = v;
            finishPath(target, path, depth + 1);
        }
    }
    struct Change {
        int c = -1, owner = -3, army = 0;
    };
    struct Exchange {
        std::array<Change, 4> changes{};
        int count = 0, winner = -1;
    };
    Change stateAt(const Exchange &board, int c, int after = 0) const {
        Change r{c, cells[c].owner, guard(c)};
        for (int j = 0; j < board.count; ++j)
            if (board.changes[j].c == c) {
                r = board.changes[j];
                break;
            }
        if (after && r.owner >= 0) {
            int t = tick + 1;
            r.army += int(t % 50 == 0) + int(cells[c].kind != 0 && t % 2 == 0);
        }
        return r;
    }
    static void writeChange(Exchange &b, Change r) {
        for (int i = 0; i < b.count; ++i)
            if (b.changes[i].c == r.c) {
                b.changes[i] = r;
                return;
            }
        b.changes[b.count++] = r;
    }
    void resolveLocal(Exchange &b, Move m, int who) const {
        if (m.from < 0 || b.winner >= 0)
            return;
        auto a = stateAt(b, m.from), z = stateAt(b, m.to);
        if (a.owner != who || a.army < 2)
            return;
        int sent = m.half ? a.army / 2 : a.army - 1;
        a.army -= sent;
        if (z.owner == who)
            z.army += sent;
        else if (sent > z.army) {
            if (cells[z.c].kind == 2)
                b.winner = who;
            z.owner = who;
            z.army = sent - z.army;
        } else
            z.army -= sent;
        writeChange(b, a);
        writeChange(b, z);
    }
    Exchange clash(Move a, int attacker, Move d) const {
        Exchange b;
        if (a.from < 0) {
            resolveLocal(b, d, 1 - attacker);
            return b;
        }
        if (d.from < 0) {
            resolveLocal(b, a, attacker);
            return b;
        }
        bool first;
        if (a.to == d.from && d.to != a.from)
            first = true;
        else if (d.to == a.from && a.to != d.from)
            first = false;
        else if ((cells[a.to].owner == attacker) != (cells[d.to].owner == 1 - attacker))
            first = cells[a.to].owner == attacker;
        else if ((cells[a.to].kind == 2) != (cells[d.to].kind == 2))
            first = cells[d.to].kind == 2;
        else if (guard(a.from) != guard(d.from))
            first = guard(a.from) > guard(d.from);
        else
            first = attacker == tick % 2;
        if (first) {
            resolveLocal(b, a, attacker);
            resolveLocal(b, d, 1 - attacker);
        } else {
            resolveLocal(b, d, 1 - attacker);
            resolveLocal(b, a, attacker);
        }
        return b;
    }
    int oneTurnMargin(const Exchange &b, int king, int attacker) const {
        if (b.winner >= 0)
            return b.winner == attacker ? 100000 : -100000;
        int g = stateAt(b, king, 1).army, backup = 0, high = -100000;
        for (int z : edges[king])
            if (z >= 0) {
                auto u = stateAt(b, z, 1);
                if (u.owner == 1 - attacker)
                    backup = std::max(backup, u.army - 1);
            }
        for (int v : edges[king])
            if (v >= 0) {
                auto u = stateAt(b, v, 1);
                if (u.owner != attacker || u.army <= 1)
                    continue;
                int cut = backup;
                for (int z : edges[v])
                    if (z >= 0 && z != king) {
                        auto inter = stateAt(b, z, 1);
                        if (inter.owner == 1 - attacker)
                            cut = std::max(cut, inter.army - 1);
                    }
                high = std::max(high, u.army - 1 - g - cut);
            }
        return high;
    }
    void localCommands(int center, int who, bool attacking, std::vector<Move> &out) {
        out.clear();
        out.push_back({});
        for (int y = std::max(0, center / w - 3); y <= std::min(h - 1, center / w + 3); ++y)
            for (int x = std::max(0, center % w - 3); x <= std::min(w - 1, center % w + 3); ++x) {
                int c = y * w + x;
                if (md(c, center) > 3 || cells[c].owner != who || guard(c) < 2)
                    continue;
                if (who != seat && cells[c].seen + 2 < tick)
                    continue;
                for (int v : edges[c])
                    if (open(v) && md(v, center) <= 2 &&
                        (!attacking || md(v, center) <= 1 || cells[v].owner != who)) {
                        out.push_back({c, v, false});
                        if (c == center && cells[c].army >= 4)
                            out.push_back({c, v, true});
                    }
            }
    }
    std::vector<Move> attackers, replies;
    // Test two simultaneous move pairs near a capital. A second-turn attack
    // must survive both an immediate reinforcement and a hit on its source.
    void checkTwoTurns(int king, bool attack) {
        int who = attack ? seat : 1 - seat;
        bool nearby = false;
        for (int y = std::max(0, king / w - 2); y <= std::min(h - 1, king / w + 2); ++y)
            for (int x = std::max(0, king % w - 2); x <= std::min(w - 1, king % w + 2); ++x) {
                int c = y * w + x;
                if (md(c, king) <= 2 && cells[c].owner == who && guard(c) >= 3 &&
                    guard(c) + 6 >= guard(king) / 2)
                    nearby = true;
            }
        if (!nearby || expired())
            return;
        localCommands(king, who, true, attackers);
        localCommands(king, 1 - who, false, replies);
        if (attack) {
            int high = 2;
            Move choice;
            for (Move m : attackers)
                if (m.from >= 0) {
                    int worst = oneTurnMargin(clash(m, who, {}), king, who);
                    if (worst <= high)
                        continue;
                    for (Move d : replies) {
                        worst = std::min(worst, oneTurnMargin(clash(m, who, d), king, who));
                        if (worst <= high)
                            break;
                    }
                    if (worst > high) {
                        high = worst;
                        choice = m;
                    }
                }
            if (choice.from >= 0)
                bid(choice, 9950.f, king);
            return;
        }
        auto risk = [&](Move d, int limit) {
            int worst = -100000;
            for (Move m : attackers) {
                worst = std::max(worst, oneTurnMargin(clash(m, who, d), king, who));
                if (worst >= limit)
                    break;
            }
            return worst;
        };
        Move original = best.move;
        if (original.from >= 0 && md(original.from, king) > 3 && md(original.to, king) > 2)
            original = {};
        int worst = risk(original, 100001);
        if (worst <= 0 || best.value >= 9900.f)
            return;
        Move choice;
        int low = worst;
        for (Move d : replies)
            if (d.from >= 0) {
                int value = risk(d, low);
                if (value < low) {
                    low = value;
                    choice = d;
                }
            }
        if (choice.from >= 0 && low < worst)
            bid(choice, 9800.f, king);
    }

    // Count each possible capital on its first reveal along a scout route.
    // Discount that discovery when the arriving army is too small to attack.
    struct HuntNode {
        std::array<short, 19> path{};
        std::array<uint64_t, 2> seen{};
        int power = 0, alert = -1;
        float chances = 0, rank = 0, land = 0;
    };
    std::array<std::array<uint64_t, 2>, capacity> sightMask{};
    std::array<int, 128> hypotheses{};
    std::array<float, capacity> futureSight{};
    std::vector<Move> searchMarch;
    int searchTarget = -1;
    float searchWorth = 0;
    void buildWatchMap() {
        std::vector<Target> candidates;
        for (int c = 0; c < n; ++c)
            if (hiddenKing[c] > .0001f)
                candidates.push_back({c, hiddenKing[c]});
        int k = std::min(128, int(candidates.size()));
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                          [](const Target &a, const Target &b) { return a.value > b.value; });
        std::fill_n(sightMask.begin(), n, std::array<uint64_t, 2>{});
        for (int j = 0; j < k; ++j) {
            int h = candidates[j].cell;
            hypotheses[j] = h;
            for (int y = std::max(0, h / w - 1); y <= std::min(this->h - 1, h / w + 1); ++y)
                for (int x = std::max(0, h % w - 1); x <= std::min(w - 1, h % w + 1); ++x)
                    sightMask[y * w + x][j / 64] |= uint64_t(1) << (j % 64);
        }
        for (int c = 0; c < n; ++c)
            futureSight[c] = information[c];
        for (int d = 0; d < 6; ++d)
            for (int k = 0; k < n; ++k) {
                int c = d % 2 ? n - 1 - k : k;
                if (!open(c))
                    continue;
                for (int v : edges[c])
                    if (open(v))
                        futureSight[c] = std::max(futureSight[c], .78f * futureSight[v]);
            }
    }
    void watchman() {
        int wTick = 95;
        if (obs->players != 2 || !kings.empty() || tick < wTick || focal < 0 || reserve > 10) {
            searchMarch.clear();
            return;
        }
        if (!searchMarch.empty()) {
            Move m = searchMarch.front();
            if ((mine(m.from)) && cells[m.from].army >= 4 && open(m.to) &&
                (mine(m.to) || cells[m.from].army - 1 > guard(m.to)) &&
                enemyPower[m.from] < cells[m.from].army) {
                bid(m, searchWorth, searchTarget);
                return;
            }
            searchMarch.clear();
        }
        int wPer = (std::max(1, Tuning::scoutInterval));
        if (tick % wPer || expired())
            return;
        buildWatchMap();
        std::vector<HuntNode> layer, next;
        int wMinA = (Tuning::minimumScoutArmy);
        for (int c : mobile)
            if (available(c) >= wMinA && focalDist[c] <= 26 && (c != home || reserve < 2)) {
                HuntNode node;
                node.path[0] = short(c);
                node.power = cells[c].army;
                node.seen = sightMask[c];
                layer.push_back(node);
            }
        int mobileEnemy = std::max(0, int(obs->total_army[1 - seat] - obs->total_land[1 - seat]));
        float high = 0;
        for (int d = 1; d <= 17 && !layer.empty() && !expired(); ++d) {
            next.clear();
            for (const auto &p : layer) {
                int at = p.path[d - 1];
                for (int v : edges[at]) {
                    if (!open(v) || std::find(p.path.begin(), p.path.begin() + d, v) != p.path.begin() + d)
                        continue;
                    int power = p.power - 1 + (mine(v) ? cells[v].army : -guard(v));
                    if (power < 3 || (d <= 2 && enemyPower[at] >= p.power))
                        continue;
                    HuntNode q = p;
                    q.path[d] = short(v);
                    q.power = power;
                    if (q.alert < 0 && (hostile(v) || occupancy[v] > .80f || contact[v] <= 1))
                        q.alert = d;
                    int warning = q.alert < 0 ? 1 : d - q.alert + 2;
                    float reserveMass =
                        5.f + std::min(155.f, mobileEnemy * (.15f + .018f * std::min(14, warning)));
                    float ability = std::clamp((power - 2.f) / (reserveMass + 4.f), .05f, 1.25f);
                    ability = std::min(1.f, ability * ability);
                    for (int word = 0; word < 2; ++word) {
                        uint64_t fresh = sightMask[v][word] & ~q.seen[word];
                        q.seen[word] |= fresh;
                        while (fresh) {
                            int bit = __builtin_ctzll(fresh);
                            fresh &= fresh - 1;
                            int h = hypotheses[word * 64 + bit];
                            float turnCost = md(h, v) == 2 ? .83f : 1.f;
                            q.chances += hiddenKing[h] * ability * turnCost / (1.f + .028f * d);
                        }
                    }
                    q.land += mine(v) ? 0.f : hostile(v) ? 1.55f : 1.f;
                    float routeValue = (620.f * q.chances + .36f * q.land) / (d + 3.f);
                    if (q.chances > .012f && routeValue > high) {
                        high = routeValue;
                        searchTarget = v;
                        searchMarch.clear();
                        for (int j = 1; j <= std::min(7, d); ++j)
                            searchMarch.push_back({q.path[j - 1], q.path[j], false});
                    }
                    q.rank = 520.f * q.chances + 160.f * futureSight[v] * ability +
                             .045f * std::min(150, power) + .33f * q.land - .16f * std::min(27, focalDist[v]);
                    next.push_back(q);
                }
            }
            int unique = 0;
            std::fill_n(mark.begin(), n, -1);
            for (int j = 0; j < int(next.size()); ++j) {
                int &pos = mark[next[j].path[d]];
                if (pos < 0) {
                    pos = unique++;
                    next[pos] = next[j];
                } else if (next[j].rank > next[pos].rank)
                    next[pos] = next[j];
            }
            int keep = std::min(44, unique);
            if (keep < unique)
                std::nth_element(next.begin(), next.begin() + keep, next.begin() + unique,
                                 [](const auto &a, const auto &b) { return a.rank > b.rank; });
            layer.assign(next.begin(), next.begin() + keep);
        }
        if (high > 1.8f && !searchMarch.empty()) {
            searchWorth = std::min(Tuning::scoutBidLimit, high) * 1.12f;
            bid(searchMarch.front(), high, searchTarget);
        } else
            searchMarch.clear();
    }

    std::array<int, capacity> exitEpoch{}, exitOwner{}, exitVisited{};
    int openingEpoch = 0, routeEpoch = 0;

    // Match each land tile that will receive income to a distinct empty exit.
    // A peninsula with six frontier tiles but two exits can spend only two of
    // its fresh one-army reinforcements without a friendly transfer.
    bool assignFrontierExit(int source) {
        for (int next : edges[source]) {
            if (!open(next) || simulated[next] == serial || exitVisited[next] == routeEpoch)
                continue;
            exitVisited[next] = routeEpoch;
            if (exitEpoch[next] == openingEpoch && !assignFrontierExit(exitOwner[next]))
                continue;
            exitOwner[next] = source;
            exitEpoch[next] = openingEpoch;
            return true;
        }
        return false;
    }

    float incomeFrontier(const std::array<int, 52> &land, int count) {
        ++openingEpoch;
        int matching = 0, homeExits = 0;
        float forwardLand = 0, coveredProbability = 0;
        for (int i = 1; i < count; ++i) {
            ++routeEpoch;
            matching += assignFrontierExit(land[i]);
        }
        for (int next : edges[home])
            homeExits += open(next) && simulated[next] != serial;
        for (int i = 0; i < count; ++i) {
            int cell = land[i];
            int advance = focal >= 0 ? focalDist[home] - focalDist[cell] : 0;
            forwardLand += std::clamp((advance - 4) * .14f, 0.f, 1.f);
            if (priorReady)
                coveredProbability += information[cell];
        }
        return Tuning::matchingWeight * (matching + .8f * std::min(2, homeExits)) + forwardLand +
               1.9f * std::min(2.f, coveredProbability);
    }

    int lastObservedStack = -1, lastObservedOffset = 0, lastAdvanceTurn = -20;
    std::array<int, capacity> interceptSteps{}, interceptParent{}, interceptArmy{};
    std::array<float, capacity> crossingProbability{};
    // A visible departure and an adjacent gain of the same size suggest
    // a stack in motion. The small slack covers accompanying income.
    void trackVisibleAdvance() {
        if (obs->players != 2 || tick < 60 || !n)
            return;
        int peak = 5;
        for (int c = 0; c < n; ++c) {
            if (cells[c].owner != 1 - seat || cells[c].seen != tick - 1 || !obs->visible[c])
                continue;
            int sent = cells[c].army - (obs->owner[c] == 1 - seat ? int(obs->army[c]) : 0);
            if (sent <= peak)
                continue;
            for (int v : edges[c]) {
                if (v < 0 || !obs->visible[v] || obs->owner[v] != 1 - seat || obs->army[v] < 4)
                    continue;
                int previous = cells[v].owner == 1 - seat ? cells[v].army : -cells[v].army;
                if (std::abs(int(obs->army[v]) - previous - sent) > 3)
                    continue;
                peak = sent;
                lastObservedStack = v;
                lastObservedOffset = v - c;
                lastAdvanceTurn = md(v, home) < md(c, home) ? tick : -20;
            }
        }
    }
    // From a threatened general, only a legal half transfer can preserve its reserve.
    int interceptSupply(int c) const {
        if (c != home || reserve <= 1)
            return available(c);
        int half = cells[c].army / 2;
        return cells[c].army - half >= reserve ? half : 0;
    }

    // Distribute the column over shortest approaches and intercept where
    // a friendly supply path arrives in time to cover the crossing.
    void interceptInvader() {
        if (obs->players != 2 || tick < 85 || best.value > 9500)
            return;
        int invader = -1;
        float risk = 0;
        for (int e : enemies) {
            int d = homeDist[e];
            if (cells[e].seen != tick || d < 2 || d > 13 || guard(e) < 10)
                continue;
            bool moving = e == lastObservedStack && lastAdvanceTurn + 4 >= tick;
            if (!moving && d > 5 && !homeExposed)
                continue;
            float force = guard(e) - .55f * guard(home) - d * 1.2f;
            float urgency = force / (3.f + d) * (moving ? 1.6f : 1.f);
            if (urgency > risk) {
                risk = urgency;
                invader = e;
            }
        }
        if (invader < 0 || risk < 1.1f)
            return;
        int from = homeDist[invader], force = guard(invader);
        std::fill_n(crossingProbability.begin(), n, 0.f);
        crossingProbability[invader] = 1.f;
        for (int step = 0; step < std::min(from, 7); ++step) {
            int d = from - step;
            for (int c = 0; c < n; ++c)
                if (homeDist[c] == d && crossingProbability[c] > .015f) {
                    float branching = 0, branch[4] = {};
                    for (int j = 0; j < 4; ++j) {
                        int v = edges[c][j];
                        if (!open(v) || homeDist[v] != d - 1)
                            continue;
                        float resistance = mine(v) ? std::min(80, guard(v)) : 0;
                        branch[j] = 1.f / (1.f + .10f * resistance);
                        if (step == 0 && c == lastObservedStack && lastAdvanceTurn + 2 >= tick &&
                            v - c == lastObservedOffset)
                            branch[j] *= 1.5f;
                        branching += branch[j];
                    }
                    if (branching > 0)
                        for (int j = 0; j < 4; ++j)
                            if (branch[j])
                                crossingProbability[edges[c][j]] +=
                                    crossingProbability[c] * branch[j] / branching;
                }
        }
        Move chosen;
        float high = 0;
        for (int gate = 0; gate < n; ++gate) {
            int eta = from - homeDist[gate];
            if (eta < 1 || eta > 6 || gate == home || !mine(gate) || crossingProbability[gate] < .30f)
                continue;
            int deficit = force - eta - guard(gate);
            if (deficit < 4)
                continue;
            std::array<int, 85> q;
            int head = 0, tail = 1;
            q[0] = gate;
            interceptSteps[gate] = 0;
            // A six-step Manhattan ball contains at most 85 cells.
            ++interceptEpoch;
            interceptStamp[gate] = interceptEpoch;
            interceptArmy[gate] = 0;
            interceptParent[gate] = -1;
            while (head < tail) {
                int v = q[head++], steps = interceptSteps[v] + 1;
                if (steps > eta)
                    continue;
                for (int c : edges[v]) {
                    if (!mine(c) || (c == home && reserve > 1 && interceptSupply(c) == 0))
                        continue;
                    int extra = interceptArmy[v] + interceptSupply(c);
                    if (interceptStamp[c] != interceptEpoch) {
                        interceptStamp[c] = interceptEpoch;
                        interceptSteps[c] = steps;
                        q[tail++] = c;
                    } else if (interceptSteps[c] != steps || interceptArmy[c] >= extra)
                        continue;
                    interceptArmy[c] = extra;
                    interceptParent[c] = v;
                }
            }
            for (int i = 1; i < tail; ++i) {
                int c = q[i], d = interceptSteps[c], sent = interceptArmy[c];
                if (interceptSupply(c) <= 0 || sent + 2 < deficit || eta - d > 2)
                    continue;
                if (c == home && !homeExposed && eta > 1)
                    continue;
                float v = crossingProbability[gate] * (.45f + .55f * std::min(1.f, force / 28.f)) *
                          (eta == d ? 1.f : .68f) / (1.f + .11f * d);
                if (c == home)
                    v *= .70f;
                if (v > high) {
                    high = v;
                    chosen = {c, interceptParent[c], c == home && reserve > 1};
                }
            }
        }
        if (chosen.from >= 0 && high >= .22f)
            bid(chosen, Tuning::interceptionWeight * high * std::min(100, force), home);
    }
    std::array<int, capacity> interceptStamp{};
    int interceptEpoch = 0;

    // Replace a gather-then-march order with a joint schedule of field captures,
    // military transfers and the march. Every alternative has the reference
    // order's destination, command deadline and required arriving army.
    // Search three shortest-path frontiers. Their tie-breaks respectively
    // preserve army, gain land, and count the next land payment as army.
    static constexpr int supplyBudget = 34;
    struct Projection {
        int force = -1, land = 0, early = 0, payout = 0, threat = 0, firstSight = -1;
        int frontTime = 1000, frontArmy = 0;
    };
    struct ProjectedCell {
        int stamp = 0, owner = -1, army = 0, at = 0;
    };
    // A march can start inside our territory. Friendly pickups along it can
    // replace transfers that a frontier-only rally would have required.
    struct MarchOption {
        int root = -1, lane = 0, length = 0, material = 0, area = 0, nearby = 0;
    };
    std::array<ProjectedCell, capacity> projectedBoard{};
    int simulationNumber = 0, lastSchedulingTick = -100, scheduledStart = -1, scheduledTarget = -1;
    std::array<int, capacity> distanceToObjective{}, routeOrder{}, routeMark{}, reservedForOrder{},
        supplyDepth{}, supplyParent{};
    std::array<std::array<int, capacity>, 3> routeSuccessor{}, routeArmyChange{}, routeLand{};
    std::array<int, capacity> supplyNodes{};
    std::array<std::array<int, supplyBudget + 1>, capacity> gatherable{};
    std::array<std::array<signed char, supplyBudget + 1>, capacity> childCommands{};
    int scheduleId = 0;
    ProjectedCell &projectedCell(int c, int t) {
        auto &q = projectedBoard[c];
        if (q.stamp != simulationNumber)
            q = {simulationNumber, cells[c].owner, guard(c), tick};
        if (q.owner >= 0)
            q.army += t / 50 - q.at / 50 + (cells[c].kind ? t / 2 - q.at / 2 : 0);
        q.at = t;
        return q;
    }
    Projection projectSchedule(const std::vector<Move> &moves, int prep) {
        ++simulationNumber;
        Projection result;
        for (int i = 0; i < int(moves.size()); i++) {
            auto m = moves[i];
            int t = tick + i;
            auto &u = projectedCell(m.from, t), &v = projectedCell(m.to, t);
            if (u.owner != seat || u.army <= 1)
                return {};
            int sent = m.half ? u.army / 2 : u.army - 1;
            if (m.from == home && reserve > 1 && u.army - sent < reserve)
                return {};
            u.army -= sent;
            if (v.owner == seat)
                v.army += sent;
            else {
                if (sent <= v.army)
                    return {};
                int gain = v.owner < 0 ? 1 : 2;
                result.land += gain;
                if (i < 12)
                    result.early += gain;
                if (t / 50 == tick / 50)
                    result.payout += gain;
                v.owner = seat;
                v.army = sent - v.army;
            }
            if (i >= prep) {
                result.threat = std::max(result.threat, enemyPower[m.to] - v.army);
                if (result.frontTime == 1000 && distanceToObjective[m.to] <= 8) {
                    result.frontTime = i;
                    result.frontArmy = v.army;
                }
                if (result.firstSight < 0 && (hostile(m.to) || contact[m.to] <= 1))
                    result.firstSight = i;
            }
            result.force = v.army;
        }
        return result;
    }
    void mapMarchRoutes(int target) {
        int total = flood({target}, distanceToObjective, [&](int c) { return open(c); });
        std::copy_n(queue.begin(), total, routeOrder.begin());
        for (int lane = 0; lane < 3; lane++) {
            routeSuccessor[lane][target] = -1;
            routeArmyChange[lane][target] = routeLand[lane][target] = 0;
            for (int i = 1; i < total; i++) {
                int c = routeOrder[i], parent = -1, material = 0, land = 0;
                for (int v : edges[c])
                    if (v >= 0 && distanceToObjective[v] + 1 == distanceToObjective[c]) {
                        int net = routeArmyChange[lane][v] + (mine(v) ? guard(v) - 1 : -1 - guard(v));
                        int area = routeLand[lane][v] + (mine(v) ? 0 : hostile(v) ? 2 : 1);
                        auto score = [&](int m, int a) {
                            if (lane == 0)
                                return std::pair<int, int>{m, a};
                            if (lane == 1)
                                return std::pair<int, int>{a, m};
                            return std::pair<int, int>{m + a, a};
                        };
                        if (parent < 0 || score(net, area) > score(material, land)) {
                            parent = v;
                            material = net;
                            land = area;
                        }
                    }
                routeSuccessor[lane][c] = parent;
                routeArmyChange[lane][c] = material;
                routeLand[lane][c] = land;
            }
        }
    }
    // Tree knapsack. A child can contribute only after every selected branch
    // below it has moved. The edge from child to parent consumes one command.
    Clock::time_point planningDeadline() const { return deadline + std::chrono::milliseconds(4); }

    int solveGatheringTree(int root, int budget, Clock::time_point stop = Clock::time_point::max()) {
        std::fill_n(supplyDepth.begin(), n, unreachable);
        int tail = 1;
        supplyNodes[0] = root;
        supplyDepth[root] = 0;
        supplyParent[root] = -1;
        for (int i = 0; i < tail; i++) {
            int c = supplyNodes[i], d = supplyDepth[c] + 1;
            if (d > budget)
                break;
            for (int v : edges[c])
                if (mine(v) && routeMark[v] != scheduleId && supplyDepth[v] == unreachable) {
                    supplyDepth[v] = d;
                    supplyParent[v] = c;
                    supplyNodes[tail++] = v;
                }
        }
        for (int i = tail - 1; i >= 0; i--) {
            if ((i & 31) == 0 && Clock::now() >= stop)
                return -1;
            int c = supplyNodes[i];
            auto &out = gatherable[c];
            std::fill_n(out.begin(), budget + 1, -1000000);
            out[0] = std::max(0, available(c));
            if (c == home && reserve > 1)
                out[0] = 0;
            for (int v : edges[c])
                if (v >= 0 && supplyDepth[v] < unreachable && supplyParent[v] == c) {
                    auto &child = gatherable[v];
                    auto &decisions = childCommands[v];
                    std::fill_n(decisions.begin(), budget + 1, 0);
                    for (int k = budget; k > 0; k--) {
                        for (int j = 0; j < k; j++) {
                            if (child[j] < 1 || out[k - j - 1] < 0)
                                continue;
                            int force = child[j] + out[k - j - 1];
                            if (force > out[k]) {
                                out[k] = force;
                                decisions[k] = static_cast<signed char>(j + 1);
                            }
                        }
                    }
                }
        }
        return tail;
    }
    void recoverGatheringOrders(int node, int k, std::vector<Move> &orders) {
        std::array<int, 4> cost{};
        for (int d = 3; d >= 0; d--) {
            int child = edges[node][d];
            if (child < 0 || supplyDepth[child] == unreachable || supplyParent[child] != node)
                continue;
            cost[d] = childCommands[child][k];
            k -= cost[d];
        }
        // Move general production last among branches at this junction.
        int last = -1, at = home;
        if (supplyDepth[home] < unreachable && node != home) {
            while (at >= 0 && supplyDepth[at] > supplyDepth[node] + 1)
                at = supplyParent[at];
            for (int d = 0; d < 4; d++)
                if (cost[d] && edges[node][d] == at)
                    last = d;
        }
        for (int i = 0; i < 5; i++) {
            int d = i == 4 ? last : i;
            if (d < 0 || (i < 4 && d == last) || !cost[d])
                continue;
            int child = edges[node][d];
            recoverGatheringOrders(child, cost[d] - 1, orders);
            orders.push_back({child, node, false});
        }
    }
    // Unit capacities enforce separate donors and targets. Successive cheapest
    // augmenting paths optimize the three costs lexicographically.
    struct AllocationEdge {
        int to, rev, capacity;
        std::array<int, 3> cost;
        Move move;
    };
    int matchFieldOrders(int limit, std::vector<Move> &out, Clock::time_point cutoff) {
        if (limit <= 0)
            return 0;
        valueScoutCaptures(
            active.preparations < int(active.moves.size()) ? active.moves[active.preparations].from : home);
        std::vector<int> donors, dests;
        std::vector<int> index(n, -1);
        for (int c : mobile)
            if (reservedForOrder[c] != scheduleId && !cells[c].kind && enemyPower[c] < cells[c].army + 1)
                donors.push_back(c);
        for (int c : donors)
            for (int v : edges[c])
                if (open(v) && !mine(v) && obs->visible[v] && !cells[v].kind &&
                    reservedForOrder[v] != scheduleId && index[v] < 0) {
                    index[v] = int(dests.size());
                    dests.push_back(v);
                }
        int terminal = 1 + int(donors.size() + dests.size());
        std::vector<std::vector<AllocationEdge>> graph(terminal + 1);
        auto link = [&](int a, int b, std::array<int, 3> cost, Move m) {
            std::array<int, 3> neg = {-cost[0], -cost[1], -cost[2]};
            int ai = int(graph[a].size()), bi = int(graph[b].size());
            graph[a].push_back({b, bi, 1, cost, m});
            graph[b].push_back({a, ai, 0, neg, {}});
        };
        int offset = 1 + int(donors.size());
        for (int j = 0; j < int(dests.size()); j++)
            link(offset + j, terminal, {0, 0, 0}, {});
        for (int i = 0; i < int(donors.size()); i++) {
            int c = donors[i];
            link(0, 1 + i, {0, 0, 0}, {});
            for (int v : edges[c]) {
                if (v < 0 || index[v] < 0)
                    continue;
                int minimum = guard(v) + 1;
                int half = cells[c].army / 2, all = cells[c].army - 1;
                bool split = half >= minimum && half - guard(v) >= enemyPower[v];
                int sent = split ? half : all;
                if (sent < minimum || sent - guard(v) < enemyPower[v])
                    continue;
                int displacement = (sent - minimum) * (1 + int(focalDist[v] > focalDist[c]));
                int unseen = 0;
                for (int yy = std::max(0, v / w - 1); yy <= std::min(h - 1, v / w + 1); yy++)
                    for (int xx = std::max(0, v % w - 1); xx <= std::min(w - 1, v % w + 1); xx++)
                        unseen += cells[yy * w + xx].seen < 0;
                link(1 + i, offset + index[v], {-int(hostile(v)), -scoutSavings[v], displacement * 10 - unseen},
                     {c, v, split});
            }
        }
        using Cost = std::array<int, 3>;
        const Cost inf = {1000000000, 0, 0};
        std::vector<Cost> dist(terminal + 1);
        std::vector<int> parent(terminal + 1), which(terminal + 1);
        std::vector<bool> queued(terminal + 1);
        int flow = 0;
        while (flow < limit && Clock::now() < cutoff) {
            std::fill(dist.begin(), dist.end(), inf);
            dist[0] = {0, 0, 0};
            std::queue<int> q;
            q.push(0);
            queued[0] = true;
            int explored = 0;
            while (!q.empty()) {
                if ((++explored & 63) == 0 && Clock::now() >= cutoff)
                    break;
                int v = q.front();
                q.pop();
                queued[v] = false;
                for (int j = 0; j < int(graph[v].size()); j++) {
                    auto &e = graph[v][j];
                    if (!e.capacity)
                        continue;
                    Cost val = {dist[v][0] + e.cost[0], dist[v][1] + e.cost[1], dist[v][2] + e.cost[2]};
                    if (val >= dist[e.to])
                        continue;
                    dist[e.to] = val;
                    parent[e.to] = v;
                    which[e.to] = j;
                    if (!queued[e.to]) {
                        queued[e.to] = true;
                        q.push(e.to);
                    }
                }
            }
            if (!q.empty() || dist[terminal] == inf)
                break;
            for (int v = terminal; v != 0; v = parent[v]) {
                auto &e = graph[parent[v]][which[v]];
                --e.capacity;
                ++graph[v][e.rev].capacity;
            }
            ++flow;
        }
        for (int i = 0; i < int(donors.size()); i++)
            for (const auto &e : graph[i + 1])
                if (e.move.from >= 0 && !e.capacity)
                    out.push_back(e.move);
        std::stable_partition(out.begin(), out.end(), [&](Move m) { return hostile(m.to); });
        return flow;
    }

    bool improvesSchedule(const Projection &next, int length, const Projection &bestForecast, int bestLength,
                          const Projection &reference, int deadlineLength) const {
        if (next.force < reference.force || length > deadlineLength || next.threat > reference.threat)
            return false;
        if (next.firstSight >= 0 && reference.firstSight >= 0 &&
            length - next.firstSight > deadlineLength - reference.firstSight + 2)
            return false;
        auto rating = [](const Projection &p, int time) {
            return std::array<int, 5>{p.payout, p.land, p.early, -time, p.force};
        };
        return rating(next, length) > rating(bestForecast, bestLength);
    }
    struct Dispatch {
        std::vector<Move> orders;
        int prep = 0, fields = 0;
        Projection projection;
        int length() const { return static_cast<int>(orders.size()); }
    };
    static constexpr int maxDispatchLength = 65;
    using DurationFrontier = std::array<std::array<Dispatch, 2>, maxDispatchLength + 1>;

    std::vector<MarchOption> findMarchOptions(int deadlineLength, int originalGate) const {
        std::vector<MarchOption> options;
        for (int lane = 0; lane < 3; lane++)
            for (int c : owned) {
                int d = distanceToObjective[c], budget = std::min(supplyBudget, deadlineLength - d);
                if (d < 1 || d > 32 || budget < 0 || (c == home && reserve > 1))
                    continue;
                int near = available(c);
                for (int v : edges[c])
                    if (mine(v))
                        near += available(v);
                MarchOption opt = {c, lane, d, routeArmyChange[lane][c], routeLand[lane][c], near};
                bool same = false;
                for (int old = 0; old < lane; old++)
                    if (routeSuccessor[old][c] == routeSuccessor[lane][c] &&
                        routeArmyChange[old][c] == opt.material && routeLand[old][c] == opt.area)
                        same = true;
                if (!same)
                    options.push_back(opt);
            }
        auto merit = [&](const MarchOption &o) {
            int pickup = o.nearby + o.material;
            return o.area + std::min(16, (deadlineLength - o.length) / 2) + std::min(18, pickup / 3);
        };
        std::stable_sort(options.begin(), options.end(),
                         [&](const auto &a, const auto &b) { return merit(a) > merit(b); });
        // Evaluate the reference rally and the general before alternative roots.
        for (int key : {home, originalGate}) {
            auto it =
                std::find_if(options.begin(), options.end(), [&](const auto &v) { return v.root == key; });
            if (it != options.end())
                std::rotate(options.begin(), it, it + 1);
        }
        return options;
    }

    bool selectMilitaryPlan(const std::vector<MarchOption> &options, int target, int deadlineLength,
                            const Projection &reference, Clock::time_point stop, DurationFrontier &byDuration,
                            Dispatch &selection) {
        bool changed = false;
        for (auto opt : options) {
            if (Clock::now() >= stop)
                break;
            ++scheduleId;
            std::vector<Move> march;
            for (int c = opt.root; c != target;) {
                int v = routeSuccessor[opt.lane][c];
                if (v < 0)
                    break;
                march.push_back({c, v, false});
                routeMark[v] = scheduleId;
                c = v;
            }
            if (int(march.size()) != opt.length)
                continue;
            int budget = std::min(supplyBudget, deadlineLength - opt.length);
            if (solveGatheringTree(opt.root, budget, stop) < 0)
                break;
            int potentialIncome = (tick + deadlineLength) / 2 - tick / 2 +
                                  ((tick + deadlineLength) / 50 - tick / 50) * (budget + opt.length + 1);
            for (int k = 0; k <= budget; k++) {
                if (Clock::now() >= stop)
                    break;
                int packed = gatherable[opt.root][k];
                if (packed < 0 || 1 + packed + opt.material + potentialIncome < reference.force)
                    continue;
                std::vector<Move> program;
                recoverGatheringOrders(opt.root, k, program);
                if (int(program.size()) != k)
                    continue;
                program.insert(program.end(), march.begin(), march.end());
                int duration = int(program.size());
                auto verdict = projectSchedule(program, k);
                if (verdict.force < 0)
                    continue;
                if (improvesSchedule(verdict, duration, selection.projection, selection.length(), reference,
                                     deadlineLength)) {
                    selection = {program, k, 0, verdict};
                    changed = true;
                }
                auto &choices = byDuration[duration];
                if (choices[0].orders.empty() ||
                    std::pair{verdict.force, verdict.land} >
                        std::pair{choices[0].projection.force, choices[0].projection.land})
                    choices[0] = {program, k, 0, verdict};
                if (choices[1].orders.empty() ||
                    std::pair{verdict.land, verdict.force} >
                        std::pair{choices[1].projection.land, choices[1].projection.force})
                    choices[1] = {std::move(program), k, 0, verdict};
            }
        }
        return changed;
    }

    bool allocateFieldWork(const DurationFrontier &byDuration, const Projection &service, int protectedTime,
                           Dispatch &selection) {
        bool changed = false;
        auto end = std::min(planningDeadline(), Clock::now() + std::chrono::microseconds(950));
        for (int duration = protectedTime - 1; duration > 0 && Clock::now() < end; --duration) {
            for (const auto &candidate : byDuration[duration]) {
                if (candidate.orders.empty() || Clock::now() >= end)
                    continue;
                int slots =
                    std::min(protectedTime - duration, service.frontTime - candidate.projection.frontTime);
                if (slots <= 0 || candidate.projection.land + 2 * slots < selection.projection.land)
                    continue;
                ++scheduleId;
                for (auto m : candidate.orders) {
                    reservedForOrder[m.from] = scheduleId;
                    reservedForOrder[m.to] = scheduleId;
                }
                std::vector<Move> fields;
                matchFieldOrders(slots, fields, end);
                for (int f = int(fields.size()); f > 0; f--) {
                    std::vector<Move> combined(fields.begin(), fields.begin() + f);
                    combined.insert(combined.end(), candidate.orders.begin(), candidate.orders.end());
                    auto v = projectSchedule(combined, candidate.prep + f);
                    if (v.frontTime > service.frontTime || v.frontArmy < service.frontArmy)
                        continue;
                    if (improvesSchedule(v, int(combined.size()), selection.projection, selection.length(),
                                         service, protectedTime)) {
                        selection = {std::move(combined), f + candidate.prep, f, v};
                        changed = true;
                        break;
                    }
                }
            }
        }
        return changed;
    }

    void scheduleExpedition() {
        if (obs->players != 2 || tick < 92 || tick > 165 || active.preparations < 3 || active.target < 0 ||
            reserve > 5 || active.target == home ||
            (!hostile(active.target) && cells[active.target].kind == 1) || best.objective == home ||
            best.value > 900.f || active.moves.empty() ||
            (active.started == scheduledStart && active.target == scheduledTarget) ||
            tick - lastSchedulingTick < 4)
            return;
        Move next = active.moves[0];
        if (next.from != best.move.from || next.to != best.move.to || next.half != best.move.half)
            return;
        int target = active.target, deadlineLength = int(active.moves.size());
        if (deadlineLength < 6 || deadlineLength > maxDispatchLength || active.preparations >= deadlineLength)
            return;
        if (Clock::now() >= planningDeadline())
            return;
        mapMarchRoutes(target);
        auto reference = projectSchedule(active.moves, active.preparations);
        if (reference.force < 8)
            return;
        lastSchedulingTick = tick;
        // Keep both searches inside the arena's per-decision deadline.
        auto stop = std::min(planningDeadline(), Clock::now() + std::chrono::microseconds(1900));
        int originalGate = active.moves[active.preparations].from;
        auto options = findMarchOptions(deadlineLength, originalGate);
        DurationFrontier byDuration{};
        Dispatch selection{active.moves, active.preparations, 0, reference};
        bool changed =
            selectMilitaryPlan(options, target, deadlineLength, reference, stop, byDuration, selection);

        // Independent claims must preserve the best military plan's arrival at
        // both the front and the objective. Preserve the contract over future turns.
        Projection service = selection.projection;
        int protectedTime = selection.length();
        if (allocateFieldWork(byDuration, service, protectedTime, selection))
            changed = true;
        if (!changed)
            return;
        active.optionalCaptures = selection.fields;
        active.arrivalBy = tick + protectedTime;
        active.promisedForce = service.force;
        active.initialSteps = active.issued + selection.length();
        active.expected = selection.projection.force;
        active.preparations = selection.prep;
        active.moves = std::move(selection.orders);
        scheduledStart = active.started;
        scheduledTarget = active.target;
        best.move = active.moves.front();
    }

    static constexpr int originSamples = 7;
    std::array<std::array<short, capacity>, originSamples> hypotheticalDistance{};
    std::array<int, capacity> scoutSavings{};
    int scoutForecastTick = -100, scoutForecastRoot = -1, lastProbeTick = -100, lastProbeObjective = -1;
    // Look at the choice made after reconnaissance. Its value is the expected
    // reduction in travel if the army has to redirect to the true capital.
    void valueScoutCaptures(int root) {
        if (tick == scoutForecastTick && root == scoutForecastRoot)
            return;
        scoutForecastTick = tick;
        scoutForecastRoot = root;
        std::fill_n(scoutSavings.begin(), n, 0);
        auto cutoff = planningDeadline();
        if (!kings.empty() || focal < 0 || root < 0 || Clock::now() >= cutoff)
            return;
        float total = 0;
        for (int c = 0; c < n; c++)
            total += hiddenKing[c];
        if (total <= 0.f)
            return;
        std::array<int, originSamples> origins{}, radius{};
        std::array<std::array<int, originSamples>, originSamples> travel{};
        float cumulative = 0;
        int x = 0;
        for (int i = 0; i < originSamples; i++) {
            if (Clock::now() >= cutoff)
                return;
            float quantile = (i + .5f) * total / originSamples;
            while (x < n - 1 && cumulative + hiddenKing[x] < quantile)
                cumulative += hiddenKing[x++];
            origins[i] = x;
            if (i && origins[i] == origins[i - 1]) {
                hypotheticalDistance[i] = hypotheticalDistance[i - 1];
                radius[i] = radius[i - 1];
                continue;
            }
            std::array<int, capacity> distances;
            int count = flood({x}, distances, [&](int c) { return open(c); });
            std::array<int, 65> buckets{};
            for (int c = 0; c < n; c++)
                hypotheticalDistance[i][c] = short(std::min(64, distances[c]));
            for (int j = 0; j < count; j++) {
                int c = queue[j];
                if (hostile(c) || (!obs->visible[c] && !mine(c)))
                    ++buckets[hypotheticalDistance[i][c]];
            }
            int targetLand = int(obs->total_land[1 - seat]), sum = 0, r = 0;
            while (r < 64 && sum + buckets[r] < targetLand)
                sum += buckets[r++];
            radius[i] = r;
        }
        int prior = 1000000;
        for (int a = 0; a < originSamples; a++) {
            int score = 0;
            for (int i = 0; i < originSamples; i++) {
                travel[a][i] = hypotheticalDistance[a][root] + hypotheticalDistance[a][origins[i]];
                score += travel[a][i];
            }
            prior = std::min(prior, score);
        }
        for (int c = 0; c < n; c++) {
            if ((c & 63) == 0 && Clock::now() >= cutoff) {
                std::fill_n(scoutSavings.begin(), n, 0);
                return;
            }
            if (!open(c) || mine(c) || ownDist[c] != 1)
                continue;
            std::array<int, originSamples> outcome{};
            bool unknown = false;
            for (int yy = std::max(0, c / w - 1); yy <= std::min(h - 1, c / w + 1); yy++)
                for (int xx = std::max(0, c % w - 1); xx <= std::min(w - 1, c % w + 1); xx++) {
                    int v = yy * w + xx;
                    if (cells[v].seen >= 0)
                        continue;
                    unknown = true;
                    for (int i = 0; i < originSamples; i++) {
                        if (v == origins[i])
                            outcome[i] = 2 + origins[i];
                        else if (!outcome[i] && open(v) && hypotheticalDistance[i][v] <= radius[i])
                            outcome[i] = 1;
                    }
                }
            if (!unknown)
                continue;
            int posteriorCost = 0;
            for (int i = 0; i < originSamples; i++) {
                if (std::find(outcome.begin(), outcome.begin() + i, outcome[i]) != outcome.begin() + i)
                    continue;
                int low = 1000000;
                for (int a = 0; a < originSamples; a++) {
                    int val = 0;
                    for (int j = 0; j < originSamples; j++)
                        if (outcome[j] == outcome[i])
                            val += travel[a][j];
                    low = std::min(low, val);
                }
                posteriorCost += low;
            }
            scoutSavings[c] = prior - posteriorCost;
        }
    }
    void scoutForTheArmy() {
        if (obs->players != 2 || tick < 75 || tick > 149 || !kings.empty() || focal < 0 || reserve > 3 ||
            best.move.from < 0 || !mine(best.move.to) || best.objective == home || best.value >= 600.f ||
            lastProbeObjective == focal || tick - lastProbeTick < 2)
            return;
        if (active.arrivalBy >= 0 && active.optionalCaptures == 0 &&
            tick + int(active.moves.size()) >= active.arrivalBy)
            return;
        int rally = home;
        if (!active.moves.empty() && active.preparations < int(active.moves.size()))
            rally = active.moves[active.preparations].from;
        valueScoutCaptures(rally);
        Move pick;
        int peak = originSamples; // One order must save at least one future command in expectation.
        for (int c : mobile) {
            if (c == home || cells[c].kind || cells[c].army > 3 || enemyPower[c] >= cells[c].army + 1)
                continue;
            for (int v : edges[c])
                if (open(v) && !mine(v) && !cells[v].kind && obs->visible[v] && scoutSavings[v] > peak) {
                    int max = cells[c].army - 1;
                    if (max <= guard(v) || max - guard(v) < enemyPower[v])
                        continue;
                    int half = cells[c].army / 2;
                    pick = {c, v, half > guard(v) && half - guard(v) >= enemyPower[v]};
                    peak = scoutSavings[v];
                }
        }
        if (pick.from >= 0) {
            lastProbeTick = tick;
            lastProbeObjective = focal;
            best = {pick, best.value, pick.to};
        }
    }
    bool scoutResolved() const {
        if (active.moves.empty() || !active.reconnaissance || obs->players != 2)
            return false;
        if (!kings.empty())
            return true;
        if (active.target < 0 || cells[active.target].seen < 0)
            return false;
        for (int j = active.preparations; j < int(active.moves.size()); j++) {
            int c = active.moves[j].to;
            for (int y = std::max(0, c / w - 1); y <= std::min(h - 1, c / w + 1); y++)
                for (int x = std::max(0, c % w - 1); x <= std::min(w - 1, c % w + 1); x++)
                    if (cells[y * w + x].seen < 0 && hiddenKing[y * w + x] > 0)
                        return false;
        }
        return true;
    }

    void finish() {
        for (int k : kings) {
            if (ownDist[k] > 6 || expired())
                continue;
            int path[7] = {k};
            finishPath(k, path, 0);
        }
    }

  public:
    explicit Player(int p, std::uint64_t seed) : seat(p), stream(seed ? seed : 1) {}
    std::int64_t act(const ArenaObservation *o) {
        obs = o;
        if (!o || seat < 0 || seat >= o->players || o->players > 8 || !o->alive[seat] || o->width <= 0 ||
            o->height <= 0 || std::int64_t(o->width) * o->height > capacity || o->general_pos < 0 ||
            o->general_pos >= o->width * o->height)
            return 0;
        deadline = Clock::now() + std::chrono::microseconds(3000);
        if (!n)
            geometry();
        observe();
        updateDuelPressure();
        // The second land-income pulse releases the first large frontier wave.
        if (obs->players == 2 && tick >= Tuning::attackTurn)
            pressAttack = true;
        buildPrior();

        if (priorReady && !scoredWithPrior && tick < 14) {
            scoredWithPrior = true;
            bookScore = -1e20f;
            locate();
        }
        if (useBook && tick < 50) {
            if (tick < 14) {

                if (tick == 0 || (tick % 5 == 0 && priorReady))
                    locate();
                for (int i = 0; i < Tuning::openingSamples && (i == 0 || !expired()); ++i)
                    openingSample();

                return 0;
            } else {
                Move m = book[tick];
                if (m.from < 0)
                    return 0;
                if (mine(m.from) && cells[m.from].army > 1 && open(m.to) &&
                    (mine(m.to) || cells[m.from].army - 1 > guard(m.to)))
                    return arena_move(m.from, dir(m));
                useBook = false;
            }
        }
        best = {};
        defend();
        locate();
        inferTerritory();
        if (obs->players == 2 && tick >= 70)
            for (int c = 0; c < n; ++c)
                if (!obs->visible[c]) {
                    cellReward[c] += 1.9f * occupancy[c];
                    forceValue[c] += 0.085f * occupancy[c];
                }
        savingForCity = live > 2 && tick >= 50 && tick < 260 && obs->total_cities[seat] < 3 &&
                        !structures.empty() && contact[home] >= 5 && reserve < 7;
        chooseDeadline();
        priceTroops();
        valueEnemyLand();
        expansion();
        if (pressAttack) {
            best.value *= Tuning::expansionDuringAttack;
        }
        campaign();
        watchman();
        combat();
        finish();
        if (tick >= 45 && !expired())
            operations();
        for (int k : kings)
            for (int c : edges[k])
                if (mine(c) && cells[c].army - 1 > cells[k].army)
                    bid({c, k, false}, 10000, k);
        if (obs->players == 2 && !kings.empty())
            checkTwoTurns(kings.front(), true);
        if (obs->players == 2)
            checkTwoTurns(home, false);
        interceptInvader();
        scheduleExpedition();
        scoutForTheArmy();
        auto m = best.move;
        if (m.from < 0)
            return 0;
        if (!active.moves.empty()) {
            Move a = active.moves.front();
            if (a.from == m.from && a.to == m.to && a.half == m.half) {
                active.moves.erase(active.moves.begin());
                active.progressed = tick;
                ++active.issued;
                if (active.preparations == 0)
                    ++active.advanced;
                active.preparations = std::max(0, active.preparations - 1);
                active.optionalCaptures = std::max(0, active.optionalCaptures - 1);
            } else if (tick - active.progressed > 10)
                active = {};
        }
        if (!searchMarch.empty() && searchMarch[0].from == m.from && searchMarch[0].to == m.to && !m.half)
            searchMarch.erase(searchMarch.begin());
        else
            searchMarch.clear();
        lastFrom = m.from;
        lastTo = m.to;
        lastGoal = best.objective;
        return arena_move(m.from, dir(m), m.half);
    }
};
} // namespace parallax
extern "C" void *arena_create(int p, std::uint64_t seed, const char *) { return new parallax::Player(p, seed); }
extern "C" std::int64_t arena_act(void *state, const ArenaObservation *o) {
    return static_cast<parallax::Player *>(state)->act(o);
}
extern "C" void arena_destroy(void *state) { delete static_cast<parallax::Player *>(state); }
