// Oracle development candidate. One independent planner per seat.
#include "arena_policy.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace oracle {
constexpr int N = 64 * 64, INF = 10000;
template <class T> using Grid = std::array<T, N>;
struct Move {
    int a = -1, b = -1;
    bool half = false;
};
struct Tile {
    int side = -3, army = 0, kind = 0, seen = -1;
    bool rock = false;
};
struct Player {
    int me, w = 0, h = 0, n = 0, t = 0, home = -1, players = 0, live = 0;
    std::uint64_t rng;
    const ArenaObservation *o = nullptr;
    Grid<std::array<int, 4>> adj;
    Grid<Tile> tile{};
    // Graph distances to home, owned land, recent enemies and the search target.
    Grid<int> base, front, enemy, fromGoal, queue;
    Grid<int> threat, defense;
    std::vector<int> ours, them, units, kings, towns;
    // The target belongs to the committed plan. Focus tracks the current estimate.
    int target = -1, focus = -1, launch = -1, losses = 0;
    Move last;
    bool reversed = false;
    bool repeatsChase(int source, int dest, int opponent, int eta) const {
        // A second consecutive reversal is usually a chase around a square.
        // Keep contact and close defence legal even in that case.
        return reversed && eta > 3 && source == last.b && dest == last.a && dest != opponent;
    }
    explicit Player(int seat, std::uint64_t seed) : me(seat), rng(seed | 1) {}
    unsigned draw() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng >> 32;
    }
    bool own(int c) const { return c >= 0 && tile[c].side == me; }
    bool hostile(int c) const { return c >= 0 && tile[c].side >= 0 && !own(c); }
    bool open(int c) const { return c >= 0 && !tile[c].rock && (tile[c].kind != 1 || tile[c].side >= 0); }
    int pop(int c) const { return tile[c].army; }
    int md(int a, int b) const { return std::abs(a % w - b % w) + std::abs(a / w - b / w); }
    int growth(int c, int dt) const {
        return (t + dt) / 50 - t / 50 + (tile[c].kind ? (t + dt) / 2 - t / 2 : 0);
    }
    template <class F> void around(int c, int r, F visit) const {
        for (int y = std::max(0, c / w - r); y <= std::min(h - 1, c / w + r); ++y)
            for (int x = std::max(0, c % w - r); x <= std::min(w - 1, c % w + r); ++x)
                visit(y * w + x);
    }
    int flood(Grid<int> &d, const std::vector<int> &sources, bool allies = false, int skip = -1) {
        std::fill_n(d.begin(), n, INF);
        int end = 0;
        for (int s : sources)
            if (s >= 0 && d[s]) {
                queue[end++] = s;
                d[s] = 0;
            }
        for (int i = 0; i < end; ++i) {
            int c = queue[i];
            for (int v : adj[c])
                if (v != skip && (allies ? own(v) : open(v)) && d[v] == INF) {
                    d[v] = d[c] + 1;
                    queue[end++] = v;
                }
        }
        return end;
    }
    void init() {
        w = o->width;
        h = o->height;
        n = w * h;
        players = o->players;
        for (int c = 0; c < n; ++c)
            adj[c] = {c >= w ? c - w : -1, c % w + 1 < w ? c + 1 : -1, c + w < n ? c + w : -1,
                      c % w ? c - 1 : -1};
    }
    std::vector<int> contacts;
    Grid<int> sight{}, firstWave{};
    int lastTick = -1;
    bool missedExpansion = false;
    int reserveAfter = 0;
    void read() {
        t = int(o->tick);
        observeRival();
        // Land already held on our first observation has no known capture
        // time. A takeover cannot establish the initial expansion footprint.
        if (lastTick < 0 && t > 0 && players == 2 && o->total_land[1 - me] > 1) {
            missedExpansion = true;
            // Observe the existing front before redirecting detached stacks.
            // Emergency relief and direct captures remain available immediately.
            reserveAfter = t + 12;
        }
        // A replay takeover or a gap in server frames invalidates a timed schedule.
        if (t != lastTick + 1 || home != o->general_pos) {
            episode = {};
            purchase = {};
            purchaseReview = -1;
            release = {};
            expedition = {};
            nextAttempt = -1;
            objective = {};
            reaction = {};
            sequence = {};
        }
        if (t != lastTick + 1) {
            hiddenStack = -1;
            orders.clear();
            target = -1;
            prep = 0;
            last = {};
            reversed = false;
            if (t >= 16)
                opening = false;
        }
        lastTick = t;
        // Mutual capture can exchange the generals without ending the duel.
        if (t && home != o->general_pos) {
            if (players == 2)
                tile[home] = {1 - me, 1, 2, t - 1};
            hiddenStack = -1;
            reversed = false;
            last = {};
            orders.clear();
            target = -1;
            prep = 0;
            opening = false;
        }
        home = o->general_pos;
        live = 0;
        for (int p = 0; p < players; ++p)
            live += o->alive[p] != 0;
        if (players == 2 && !missedExpansion && launch < 0 && o->total_land[1 - me] > 1)
            launch = t - 1;
        units.clear();
        ours.clear();
        them.clear();
        towns.clear();
        producers.clear();
        kings.clear();
        std::fill_n(threat.begin(), n, 0);
        for (int c = 0; c < n; ++c) {
            Tile &u = tile[c];
            if (o->visible[c]) {
                if (!sight[c] && o->owner[c] < 0 && t >= 40)
                    emptyAfterOpening[c] = true;
                if (hostile(c) && o->owner[c] == me)
                    ++losses;
                if ((o->owner[c] < 0 || (o->owner[c] == me && forbidden[c] == t)) && !sight[c])
                    forbidden[c] = t + 1;
                u = {o->owner[c], int(std::clamp<std::int64_t>(o->army[c], 0, 500000)), o->structure[c], t,
                     o->terrain[c] == 1};
            } else if (own(c)) {
                // Losing the last source of vision also hides the captor.
                u = {players == 2 ? 1 - me : -3, 1, u.kind, t - 1};
            } else if (u.seen < 0)
                u.rock = o->fog_obstacles[c] != 0;
            if (hostile(c) && !o->alive[u.side] && !o->visible[c]) {
                if (u.kind == 2)
                    u.kind = 1;
                u.side = -3;
                u.army = u.kind ? (u.army + 1) / 2 : 0;
            }
            if (u.kind == 1)
                producers.push_back(c);
            if (own(c)) {
                ours.push_back(c);
                if (pop(c) > 1)
                    units.push_back(c);
            } else if (u.kind == 1 && !u.rock)
                towns.push_back(c);
            if (hostile(c)) {
                if (!sight[c]) {
                    sight[c] = t + 1;
                    firstPower[c] = pop(c);
                    if (t < 160)
                        contacts.push_back(c);
                    if (players == 2 && !missedExpansion && t < 100) {
                        int limit = std::min(t - launch, int(o->total_land[1 - me]) - 1 + losses);
                        firstWave[c] = std::max(1, limit);
                    }
                }
                if (u.kind == 2 && o->alive[u.side])
                    kings.push_back(c);
                if (t - u.seen < 30)
                    them.push_back(c);
                if (u.seen == t) {
                    for (int v : adj[c])
                        if (v >= 0)
                            threat[v] = std::max(threat[v], u.army - 1);
                }
            }
            defense[c] = u.army;
            if (hostile(c) && u.seen < t) {
                int age = t - u.seen;
                int stay = std::min(u.army, 2);
                defense[c] = stay + (u.army - stay) * 5 / (age + 5) + std::min(5, t / 50 - u.seen / 50);
                if (u.kind)
                    defense[c] += std::min(19, (age + 1) / 3);
            }
        }
        flood(base, {home});
        flood(front, ours);
        flood(enemy, them);
        // A neutral city is a destination, never a free transit square. Record
        // the cost of the last step without propagating through its garrison.
        for (int c : towns)
            if (!open(c)) {
                for (int v : adj[c])
                    if (open(v)) {
                        base[c] = std::min(base[c], base[v] + 1);
                        front[c] = std::min(front[c], front[v] + 1);
                        enemy[c] = std::min(enemy[c], enemy[v] + 1);
                    }
            }
    }

    // Before cities change hands, the public obstacle mask determines the
    // starting graph. Cache distances only for possible duel starts.
    struct Origin {
        int c;
        float weight;
        std::vector<unsigned short> dist;
    };
    std::vector<Origin> origins;
    // mass[c] is the normalised weight of an unseen general at c.
    // vision[c] is its 3x3 sum, useful for a single step from owned land.
    Grid<float> mass{}, vision{};
    int cursor = 0;
    float openness = 0;
    float space(const Grid<int> &dist, int count) const {
        float score = 0, weight = 1;
        int radius = 1, exits = 0;
        for (int j = 1; j < count && dist[queue[j]] <= 14; ++j) {
            int d = dist[queue[j]];
            while (radius < d) {
                weight /= radius < 7 ? 1.18f : 1.1f;
                if (radius < 5)
                    weight /= 1.6f;
                ++radius;
            }
            if (d != 1 || ++exits <= 3)
                score += weight;
        }
        return score;
    }
    // Estimate spawn balance from the public obstacle mask. Spread the BFS work
    // over the first turns. No map seeds or private state enter this prior.
    void survey() {
        if (players != 2 || n > 1050 || cursor == n)
            return;
        Grid<int> dist;
        if (!cursor) {
            int k = flood(dist, {home});
            openness = space(dist, k);
        }
        for (int jobs = 0; cursor < n && jobs < 65; ++cursor) {
            int c = cursor;
            if (!open(c) || base[c] == INF || md(home, c) < 15)
                continue;
            ++jobs;
            int k = flood(dist, {c});
            float a = space(dist, k);
            float ratio = std::min(a, openness) / std::max(.01f, std::max(a, openness));
            float weight = std::exp(-std::max(0.f, .919f - ratio) * 66.f);
            origins.push_back({c, .003f + weight, {dist.begin(), dist.begin() + n}});
        }
    }

    Grid<int> islands{}, forbidden{};
    Grid<float> trail{};
    // A player's early land must have been connected to its start through
    // tiles which were not continuously observed empty. Keep the first
    // contact in each region to avoid overcounting a long shared front.
    std::vector<int> clues;
    Grid<std::array<int, 6>> ranges;
    // On balanced duel maps, cities closer to one player are often
    // paired with an equal garrison near the other. The partner may still
    // be any unopened obstacle. Use this only as soft geographic evidence.
    struct Landmark {
        int cell, ours, garrison;
        bool operator==(const Landmark &b) const {
            return cell == b.cell && ours == b.ours && garrison == b.garrison;
        }
    };
    Grid<float> cityOdds{};
    std::vector<Landmark> landmarks, cachedLandmarks;
    std::vector<int> observedCities;
    void cityEvidence() {
        if (players != 2 || t < 45 || missedExpansion || !kings.empty() || n > 700 || cursor != n)
            return;
        landmarks.clear();
        int seen = 0;
        for (int c = 0; c < n; ++c) {
            if (tile[c].kind == 1 && tile[c].side < 0 && pop(c) >= 40 && pop(c) <= 50)
                ++seen;
            else if (!tile[c].rock || tile[c].seen >= 0)
                continue;
            int distance = INF;
            for (int v : adj[c])
                if (open(v))
                    distance = std::min(distance, base[v] + 1);
            if (distance <= 32)
                landmarks.push_back({c, distance, tile[c].kind == 1 ? pop(c) : 0});
        }
        if (landmarks == cachedLandmarks)
            return;
        cachedLandmarks = landmarks;
        observedCities.clear();
        std::fill_n(cityOdds.begin(), n, 0.f);
        if (!seen || seen > 12 || landmarks.size() > 200)
            return;
        for (int i = 0; i < int(landmarks.size()); ++i)
            if (tile[landmarks[i].cell].kind == 1)
                observedCities.push_back(i);
        std::array<int, 200> theirs;
        for (auto &a : origins) {
            if (tile[a.c].seen >= 0)
                continue;
            for (int i = 0; i < int(landmarks.size()); ++i) {
                int distance = INF;
                for (int v : adj[landmarks[i].cell])
                    if (open(v))
                        distance = std::min(distance, 1 + a.dist[v]);
                theirs[i] = distance;
            }
            float score = 0;
            for (int i : observedCities) {
                int x = landmarks[i].ours, y = theirs[i];
                if (x == y || y > 30 || std::min(x, y) >= 17)
                    continue;
                int options = 0, nearest = 6;
                bool paired = false;
                for (int j = 0; j < int(landmarks.size()); ++j) {
                    int u = landmarks[j].ours, v = theirs[j];
                    if ((x - y) * (u - v) >= 0 || v > 30)
                        continue;
                    int error = std::abs(y - u) + std::abs(x - v);
                    int c = landmarks[j].cell;
                    if (tile[c].seen >= 0) {
                        if (pop(c) != pop(landmarks[i].cell))
                            continue;
                        paired |= error <= 4;
                    }
                    options += error <= 2;
                    nearest = std::min(nearest, error);
                }
                score += (paired ? 1.15f : 0.f) - .10f * nearest + .18f * (x < y) +
                         (options ? .24f * std::log(1.f + options) : -.7f);
            }
            cityOdds[a.c] = std::clamp(score, -8.f, 8.f);
        }
    }
    // The shape of the front is evidence in both directions. An empty
    // corridor on a direct path to us is less plausible than an empty flank.
    Grid<int> firstPower{};
    Grid<bool> emptyAfterOpening{};
    std::vector<int> gaps;
    void readFront() {
        gaps.clear();
        if (players != 2 || t < 45 || missedExpansion || !kings.empty())
            return;
        for (int c = 0; c < n; ++c)
            if (tile[c].seen >= 45 && !sight[c] && open(c))
                gaps.push_back(c);
    }
    float frontEvidence(const Origin &a) const {
        if (players != 2 || t < 45 || missedExpansion)
            return 1.f;
        int c = a.c, r = std::max(6, launch / 2);
        int nearestEmpty = 20, nearestEnemy = 22;
        float absent = 0.f;
        for (int v : gaps) {
            int d = a.dist[v];
            if (emptyAfterOpening[v])
                nearestEmpty = std::min(nearestEmpty, d);
            if (d > 11)
                continue;
            bool line = d + base[v] == base[c];
            absent += d <= 3 ? .90f : .07f;
            if (line)
                absent += d <= 3 ? .32f : .05f;
            if (emptyAfterOpening[v] && d <= 5)
                absent += .25f;
        }
        // Seeing two units on a non-producing tile in the second wave
        // suggests that it was held over the first land bonus. Singletons
        // are weaker clues because they may belong to a newer extension.
        int first = contacts.empty() ? 0 : sight[contacts.front()];
        int farEarly = 0, farLate = 0, nearFirst = 24, power = 24;
        float initial = 0, late = 0, nf = 0, nl = 0, occupied = 0;
        for (int v : contacts) {
            int d = std::min(24, int(a.dist[v])), tick = sight[v] - 1;
            nearestEnemy = std::min(nearestEnemy, d);
            if (d <= 11)
                occupied += d <= 5 ? .08f : .10f;
            if (tick <= 50 || (tick < 100 && firstPower[v] == 2))
                farEarly = std::max(farEarly, d);
            else if (tick < 100 && firstPower[v] <= 1) {
                late += 1.8f * std::log(1.f + d) + .11f * std::abs(d - r);
                farLate = std::max(farLate, d);
                ++nl;
            } else if (firstPower[v] >= 3 + tick / 50)
                power = std::min(power, d);
            if (sight[v] == first) {
                initial += 3.f * std::log(1.f + d) + .25f * std::abs(d - r);
                nearFirst = std::min(nearFirst, d);
                ++nf;
            }
        }
        float penalty = 0;
        for (int i = 0; i < int(clues.size()); ++i)
            if (sight[clues[i]] <= 51 && ranges[c][i] > r)
                penalty += 3.f;
        float score = cityOdds[c] + .15f * std::log(a.weight) + .12f * nearestEmpty - .17f * nearestEnemy +
                      occupied - absent - penalty + .15f * farEarly - .90f * (farEarly > r) + .13f * farLate -
                      .09f * power + .34f * nearFirst - initial / std::max(1.f, nf) -
                      late / std::max(1.f, nl);
        return std::exp(std::clamp(score, -35.f, 15.f));
    }

    void footprint() {
        clues.clear();
        if (players != 2 || t < 20)
            return;
        for (int v : contacts) {
            bool fresh = true;
            for (int a : clues)
                if (md(a, v) < 5)
                    fresh = false;
            if (fresh)
                clues.push_back(v);
            if (clues.size() == 6)
                break;
        }
        for (int i = 0; i < int(clues.size()); ++i) {
            int root = clues[i];
            int len = 1;
            queue[0] = root;
            for (int c = 0; c < n; ++c)
                ranges[c][i] = INF;
            ranges[root][i] = 0;
            for (int j = 0; j < len; ++j) {
                int c = queue[j];
                if (ranges[c][i] >= 27)
                    continue;
                for (int v : adj[c])
                    if (open(v) && ranges[v][i] == INF && forbidden[v] < sight[root]) {
                        ranges[v][i] = ranges[c][i] + 1;
                        queue[len++] = v;
                    }
            }
        }
        std::fill_n(islands.begin(), n, 0);
        auto possible = [&](int c) { return open(c) && !own(c) && (!o->visible[c] || hostile(c)); };
        for (int root = 0; root < n; ++root)
            if (islands[root] == 0 && possible(root)) {
                int len = 1;
                queue[0] = root;
                islands[root] = -1;
                for (int j = 0; j < len; ++j)
                    for (int v : adj[queue[j]])
                        if (possible(v) && !islands[v]) {
                            islands[v] = -1;
                            queue[len++] = v;
                        }
                for (int j = 0; j < len; ++j)
                    islands[queue[j]] = len;
            }
    }
    // Manhattan loss separates into two one-dimensional weighted sums.
    // Moving one cell right raises the loss by the mass to the left and
    // lowers it by the remaining mass. Evaluate all columns in one scan.
    std::vector<float> lossX, lossY;
    void expectedDistance() {
        lossX.assign(w, 0.f);
        lossY.assign(h, 0.f);
        for (int c = 0; c < n; ++c)
            if (mass[c] > 0) {
                lossX[c % w] += mass[c];
                lossY[c / w] += mass[c];
            }
        auto axisLoss = [](std::vector<float> &axis) {
            float cost = 0, prefix = 0;
            for (int i = 1; i < int(axis.size()); ++i)
                cost += i * axis[i];
            for (float &weight : axis) {
                prefix += weight;
                weight = cost;
                cost += 2.f * prefix - 1.f;
            }
        };
        axisLoss(lossX);
        axisLoss(lossY);
    }
    // Public land, timing and early contacts give soft evidence. Low likelihood
    // is not a hard exclusion since land can be lost and recaptured in the fog.
    void locate() {
        footprint();
        readFront();
        cityEvidence();
        focus = -1;
        std::fill_n(vision.begin(), n, 0.f);
        std::fill_n(mass.begin(), n, 0.f);
        float highest = -INF;
        for (int c : kings) {
            int p = tile[c].side;
            float merit = (target == c ? 1.4f : 1.f) / (3 + front[c]) / (35 + o->total_army[p]);
            if (merit > highest) {
                highest = merit;
                focus = c;
            }
        }
        if (focus < 0) {
            float total = 0;
            if (cursor == n && !origins.empty()) {
                for (auto &a : origins) {
                    int c = a.c;
                    if (tile[c].seen >= 0)
                        continue;
                    float wt = a.weight;
                    if (t > 45 && islands[c] + losses + 4 < o->total_land[1 - me])
                        wt *= .015f;
                    for (int i = 0; i < int(clues.size()); ++i) {
                        int v = clues[i], d = ranges[c][i], at = sight[v] - 1;
                        int limit = firstWave[v] > 0 ? firstWave[v] : 26;
                        if (!missedExpansion && at <= 50)
                            limit = std::min(limit, std::max(7, launch / 2 + 1));
                        if (!missedExpansion && at > 50 && at < 70)
                            limit = std::min(limit, std::max(9, launch / 2 + 3));
                        float center = std::min(11.f, std::max(4.f, .097f * at));
                        float likelihood = 1.f / (1.f + .17f * std::abs(center - d));
                        if (d > limit)
                            likelihood *= .02f;
                        if (i >= 2)
                            likelihood = .5f + .5f * likelihood;
                        wt *= std::max(.02f, likelihood);
                    }
                    if (!them.empty())
                        wt *= 1.f / (1.f + .12f * enemy[c]);
                    float nearby = 0, absent = 0;
                    for (int v : contacts)
                        if (a.dist[v] <= 6)
                            nearby += 1.f / (1 + a.dist[v]);
                    around(c, 3, [&](int v) {
                        if (a.dist[v] <= 4 && tile[v].seen >= 0 && !sight[v] && tile[v].seen >= 50)
                            absent += 1.f / (.3f + a.dist[v]);
                    });
                    wt *= std::min(4.5f, 1.f + nearby) / (1.f + .38f * absent);
                    total += mass[c] = wt * frontEvidence(a);
                }
            }
            if (total == 0) {
                // FFA fronts near a weaker player offer a better chance of a capture.
                if (players > 2) {
                    std::fill_n(trail.begin(), n, .15f);
                    for (int x : them) {
                        int id = tile[x].side;
                        float relative =
                            std::clamp((o->total_army[me] + 12.f) / (o->total_army[id] + 12.f), .4f, 3.f);
                        around(x, 7, [&](int c) {
                            int d = md(c, x);
                            if (d < 8)
                                trail[c] += relative * relative / (2 + d);
                        });
                    }
                }
                for (int c = 0; c < n; ++c)
                    if (tile[c].seen < 0 && base[c] < INF && md(c, home) >= std::max(9, 16 - players)) {
                        float v = them.empty() ? 1.f : 1.f / (2 + enemy[c]);
                        if (players > 2)
                            v *= trail[c] / ((5 + front[c]) * (5 + front[c]));
                        total += mass[c] = v;
                    }
            }
            // Custom boards may have no plausible standard spawn left.
            if (total == 0) {
                for (int c = 0; c < n; ++c)
                    if (tile[c].seen < 0 && base[c] < INF)
                        total += mass[c] = (1.f + base[c]) / (2.f + enemy[c]);
            }
            if (total > 0) {
                for (int c = 0; c < n; ++c)
                    if (mass[c] > 0) {
                        mass[c] /= total;
                        around(c, 1, [&](int v) { vision[v] += mass[c]; });
                    }
                // Without early exclusions the posterior can cover multiple
                // unrelated fronts. Prefer local coverage in that case.
                const bool useLoss = players == 2 && !missedExpansion && t >= 45;
                if (useLoss)
                    expectedDistance();
                for (int c = 0; c < n; ++c)
                    if (mass[c] > 0) {
                        float group = 0;
                        around(c, 3, [&](int v) { group += mass[v]; });
                        float merit = (group + 2.5f * mass[c] + vision[c]) / (17 + front[c]);
                        // Prefer a plausible search centre with low expected error,
                        // but preserve a bonus for revealing a dense cluster early.
                        if (useLoss) {
                            float loss = lossX[c % w] + lossY[c / w];
                            merit = 36.8f * merit - loss;
                            if (c == target)
                                merit += .13f;
                        } else if (c == target)
                            merit *= 1.06f;
                        if (merit > highest) {
                            focus = c;
                            highest = merit;
                        }
                    }
            }
        }
        if (focus < 0)
            for (int c : them)
                if (focus < 0 || front[c] < front[focus])
                    focus = c;
        flood(fromGoal, {focus});
    }

    // An opening is a complete schedule up to the first land dividend.
    // Count distinct free captures that the new units can make on tick 50.
    bool opening = true;
    std::array<Move, 50> book{};
    float bookValue = -1e9f;
    Grid<int> mark{}, pairing{}, visited{};
    int trial = 0, search = 0;
    bool match(int c) {
        for (int v : adj[c])
            if (open(v) && mark[v] != trial && visited[v] != search) {
                visited[v] = search;
                if (pairing[v] < 0 || match(pairing[v])) {
                    pairing[v] = c;
                    return true;
                }
            }
        return false;
    }
    // The opening assumes empty terrain. On contact re-plan just the current
    // sortie up to the next dispatch, keeping later waves' launch times.
    void rerouteSortie() {
        if (players != 2 || t < 20 || t >= 50 || them.empty())
            return;
        int source = book[t].a, goal = book[t].b;
        if (!own(source) || source == home || pop(source) < 2 || goal < 0 || enemy[goal] > 2)
            return;
        int length = 1;
        while (length < 9 && t + length < 50 && book[t + length].a >= 0 && book[t + length].a != home)
            ++length;
        int path[10] = {source}, best[10] = {};
        float high = 0;
        int len = 0, budget = 512;
        auto scan = [&](auto &&dfs, int step, int power, float score) -> void {
            if (step >= length || power <= 1 || --budget < 0)
                return;
            int c = path[step];
            for (int v : adj[c]) {
                if (!open(v) || own(v) || std::find(path, path + step + 1, v) != path + step + 1)
                    continue;
                int left = power - defense[v] - 1;
                if (left <= 0)
                    continue;
                float val = score + (hostile(v) ? 1.9f : 1.f);
                if (step == 0 && threat[v] >= left && t < 49)
                    val -= std::min(5, 1 + left);
                if (hostile(v) && tile[v].kind == 2)
                    val += 500;
                for (int d = t + length; d < 50; ++d)
                    if (book[d].b == v)
                        val -= 2.f;
                val += .015f * (fromGoal[c] - fromGoal[v]);
                path[step + 1] = v;
                if (val > high) {
                    high = val;
                    len = step + 1;
                    std::copy(path, path + len + 1, best);
                }
                dfs(dfs, step + 1, left, val);
            }
        };
        scan(scan, 0, pop(source), 0);
        for (int j = 0; j < len; ++j)
            book[t + j] = {best[j], best[j + 1]};
    }
#include "include/candidate/lanes.h"
#include "include/candidate/recover.h"
    void sample() {
        std::array<Move, 50> path{};
        std::array<int, 26> land;
        ++trial;
        land[0] = home;
        mark[home] = trial;
        int size = 1, src = home, g = 1, force = 1;
        int start = 16 + draw() % 12;
        float heading = (draw() % 5) * .24f;
        // A schedule stores its launch tick and the number of friendly
        // steps each sortie may spend before reaching fresh land. A narrow
        // start needs earlier departures to keep the last exit unoccupied.
        struct Schedule {
            int start;
            int bridge[5];
        };
        // Rows correspond to one through four open neighbours. Repeated
        // schedules give those timings more samples. A final sortie reaching
        // a cul-de-sac can leave at tick 49 with just one mobile soldier.
        constexpr Schedule schedules[4][8] = {{{22, {0, 2, 2, 1}},
                                               {23, {0, 1, 2, 1}},
                                               {23, {0, 2, 1, 1}},
                                               {21, {0, 2, 2, 1}},
                                               {22, {0, 1, 2, 2}},
                                               {23, {0, 1, 2, 1}},
                                               {24, {0, 2, 2}},
                                               {23, {0, 2, 1, 1}}},
                                              {{22, {0, 1, 2, 1}},
                                               {21, {0, 2, 2, 1}},
                                               {20, {0, 3, 2, 1}},
                                               {21, {0, 2, 2, 2}},
                                               {22, {0, 2, 1, 1}},
                                               {22, {0, 1, 1, 2}},
                                               {20, {0, 2, 3, 1}},
                                               {21, {0, 2, 2, 1}}},
                                              {{25, {0, 1}},
                                               {24, {0, 2}},
                                               {24, {0, 1, 1}},
                                               {24, {0, 1, 0, 1}},
                                               {24, {0, 0, 1, 1}},
                                               {23, {0, 1, 2}},
                                               {23, {0, 2, 0, 1}},
                                               {25, {0, 1}}},
                                              {{26, {}},
                                               {25, {0, 0, 1}},
                                               {24, {0, 1, 0, 0, 1}},
                                               {25, {0, 0, 0, 1}},
                                               {26, {}},
                                               {24, {0, 0, 2}},
                                               {24, {0, 1}},
                                               {26, {}}}};
        const Schedule *schedule = nullptr;
        int wave = 0, hops = 0;
        if (players == 2) {
            int routes = 0;
            for (int v : adj[home])
                routes += open(v);
            if (routes && draw() % 6) {
                schedule = &schedules[routes - 1][draw() % 8];
                start = schedule->start;
            }
            heading = (int(draw() % 7) - 3) * .25f;
        }
        for (int k = 0; k < 50; ++k) {
            if (k >= start) {
                if (force <= 1 || src == home) {
                    src = home;
                    force = g;
                }
                if (force > 1) {
                    int dest = -1;
                    float top = -1e9f;
                    if (schedule) {
                        if (src == home) {
                            if (wave == 5)
                                break;
                            hops = schedule->bridge[wave++];
                        }
                        if (hops > 0) {
                            for (int v : adj[src])
                                if (open(v) && mark[v] == trial && base[v] == base[src] + 1) {
                                    int exits = 0;
                                    for (int z : adj[v])
                                        if (open(z) && base[z] == base[v] + 1 &&
                                            ((mark[z] == trial) == (hops > 1)))
                                            ++exits;
                                    float merit = (draw() % 1024) + 1100.f * exits;
                                    if (merit > top) {
                                        top = merit;
                                        dest = v;
                                    }
                                }
                            if (dest < 0)
                                break;
                            top = 1e9f;
                            --hops;
                        }
                    }
                    for (int v : adj[src])
                        if (open(v) && mark[v] != trial) {
                            int exits = 0;
                            for (int x : adj[v])
                                exits += (open(x) && mark[x] != trial);
                            float val = (draw() % 1024) / 512.f + .28f * exits + .22f * base[v] -
                                        heading * fromGoal[v];
                            if (!exits && force > 2)
                                val -= 5;
                            if (schedule && src != home && k < 46)
                                val -= base[v] == 1 ? 3.f : base[v] == 2 ? .5f : 0.f;
                            if (val > top) {
                                top = val;
                                dest = v;
                            }
                        }
                    if (dest < 0 && schedule)
                        break;
                    if (dest < 0) {
                        std::array<int, 26> q, first;
                        q[0] = src;
                        first[0] = -1;
                        int len = 1;
                        ++search;
                        visited[src] = search;
                        for (int j = 0; j < len && dest < 0; ++j) {
                            int c = q[j], d = draw() % 4;
                            for (int l = 0; l < 4; ++l) {
                                int v = adj[c][(l + d) % 4];
                                if (!open(v) || visited[v] == search)
                                    continue;
                                if (mark[v] != trial) {
                                    dest = first[j];
                                    break;
                                }
                                first[len] = j ? first[j] : v;
                                visited[v] = search;
                                q[len++] = v;
                            }
                        }
                    }
                    if (dest < 0)
                        break;
                    path[k] = {src, dest};
                    if (src == home)
                        g = 1;
                    --force;
                    if (mark[dest] != trial) {
                        land[size++] = dest;
                        mark[dest] = trial;
                    } else
                        force += (dest == home ? g : 1);
                    src = dest;
                    if (src == home)
                        g = force;
                }
            }
            if (k % 2)
                ++g;
        }
        if (size < 20 && bookValue > 270)
            return;
        int stride = 0, forward = 0, fan = 0;
        float center = 0;
        for (int i = 0; i < size; ++i) {
            int c = land[i], delta = fromGoal[home] - fromGoal[c];
            stride = std::max(stride, base[c]);
            forward = std::max(forward, delta);
            center += delta;
            for (int v : adj[c])
                if (v >= 0)
                    pairing[v] = -1;
        }
        for (int i = 1; i < size; ++i) {
            ++search;
            fan += match(land[i]);
        }
        float val = 10.f * size + 3.f * fan + 1.6f * forward + .075f * center + .45f * stride;
        if (players == 2)
            // Reward a forward tip while retaining exits on both flanks.
            val = 25.f * size + 3.4f * fan + 1.5f * forward - .1f * center + .7f * stride;
        if (sampledLanes)
            val = 23.f * size + 1.8f * fan + .4f * stride + laneScore(land, size);
        if (val > bookValue) {
            book = path;
            bookValue = val;
        }
    }

    // Supply trees point towards a staging tile. For each subtree keep the
    // best connected selection at every move count. Delaying the branch
    // containing the general lets it grow until it has to leave.
    static constexpr int B = 48;
    struct Branch {
        int parent, depth, cap;
        std::array<int, B + 1> value;
        std::array<bool, B + 1> hasHome;
        std::array<signed char, B + 1> take;
    };
    Grid<Branch> dp;
    Grid<int> layer;
    int gather(int root, int budget, bool leaveHome = false) {
        // Cap work even on a large fully occupied map. A BFS prefix is closed under parents.
        int count = std::min(384, flood(layer, {root}, true, leaveHome ? home : -1));
        while (count > 0 && layer[queue[count - 1]] > budget)
            --count;
        for (int i = 0; i < count; ++i) {
            int c = queue[i];
            auto &a = dp[c];
            a.parent = -1;
            a.depth = layer[c];
            a.cap = 0;
            a.value[0] = threat[c] >= pop(c) ? 0 : pop(c) - 1;
            a.hasHome[0] = c == home;
            int merit = -INF;
            for (int v : adj[c])
                if (own(v) && layer[v] < a.depth) {
                    int score = std::min(400, pop(v)) * 2 + (v == home ? 500 : 0) - std::min(100, base[v]);
                    if (score > merit) {
                        merit = score;
                        a.parent = v;
                    }
                }
        }
        mergeBranches(count, budget);
        return count;
    }
    // Both sides use the same one-order-per-edge cost model.
    void mergeBranches(int count, int budget) {
        for (int i = count - 1; i > 0; --i) {
            int c = queue[i];
            auto &a = dp[c], &p = dp[a.parent];
            int top = std::min(budget - p.depth, p.cap + a.cap + 1);
            // Descending budgets keep the old parent row intact for this child.
            for (int j = top; j >= 1; --j) {
                int value = (j <= p.cap ? p.value[j] : -1000000000);
                int pick = 0;
                for (int cost = std::max(1, j - p.cap); cost <= std::min(j, a.cap + 1); ++cost) {
                    int v = p.value[j - cost] + a.value[cost - 1];
                    if (v > value) {
                        value = v;
                        pick = cost;
                    }
                }
                p.value[j] = value;
                if (pick)
                    p.hasHome[j] = p.hasHome[j - pick] || a.hasHome[pick - 1];
                a.take[j] = static_cast<signed char>(pick);
            }
            p.cap = top;
        }
    }
    // Children were merged in reverse BFS order. Unpack those choices in
    // forward order, then execute the selected moves from leaves to root.
    Grid<int> selected;
    void unpack(int root, int count, int cost, std::vector<Move> &line) {
        for (int i = 0; i < count; ++i)
            selected[queue[i]] = -1;
        selected[home] = -1;
        selected[root] = cost;
        for (int i = 1; i < count; ++i) {
            int c = queue[i], &k = selected[dp[c].parent];
            if (k <= 0)
                continue;
            int picked = dp[c].take[k];
            k -= picked;
            selected[c] = picked - 1;
        }

        int delay = 0;
        if (layer[home] <= cost && selected[home] >= 0) {
            for (int c = home; c != root; c = dp[c].parent) {
                selected[c] = 2;
                ++delay;
            }
        }
        for (int i = count - 1; i > 0; --i) {
            int c = queue[i];
            if (selected[c] == 0)
                line.push_back({c, dp[c].parent});
        }
        if (delay)
            for (int c = home; c != root; c = dp[c].parent)
                line.push_back({c, dp[c].parent});
    }
    struct Choice {
        Move move;
        float value = -1;
        void offer(Move m, float score) {
            if (score > value) {
                value = score;
                move = m;
            }
        }
    };
    Choice choice;
    int danger = -1;
    Grid<int> arrival;

    int striker = -1;

    // Estimate the earliest viable arrival. Work backwards along shortest paths.
    // marchCost[c] is the minimum army before entering c (leave one behind,
    // then fight or merge). Only the target gets future production here.
    // The enemy gets one extra unit of slack on multi-step routes.
    struct Race {
        int origin = -1, d = INF, power = 0;
        Move next;
    };
    enum class Mission { Estimate, Capture, Probe };
    Grid<int> marchCost, marchDist;
    Race march(int goal, const Grid<int> &distance, const std::vector<int> &starts, bool friendly, int radius,
               Mission mission = Mission::Estimate) {
        Race result;
        int far = 0;
        if (goal < 0)
            return result;
        for (int s : starts)
            if (distance[s] > 0 && distance[s] <= radius && pop(s) >= 4 && tile[s].seen == t) {
                far = std::max(far, distance[s]);
            }
        if (!far)
            return result;
        int len = flood(marchDist, {goal});
        marchCost[goal] = 1 + defense[goal];
        Grid<int> advance;
        for (int i = 1; i < len; ++i) {
            int c = queue[i];
            if (marchDist[c] > far)
                break;
            int dest = -1, cost = 1000000000;
            for (int v : adj[c])
                if (open(v) && marchDist[v] + 1 == marchDist[c]) {
                    if (marchCost[v] < cost) {
                        cost = marchCost[v];
                        dest = v;
                    }
                }
            advance[c] = dest;
            marchCost[c] =
                std::max(1, cost + 1 + (own(c) == friendly && tile[c].side >= 0 ? -defense[c] : defense[c]));
        }
        for (int s : starts)
            if (distance[s] > 0 && distance[s] <= far && tile[s].seen == t && pop(s) >= 4) {
                if (marchDist[s] != distance[s])
                    continue;
                int d = distance[s], v = advance[s];
                if (v < 0 || (friendly && s == last.b && v == last.a && own(v) && d > 4 && reversed))
                    continue;
                int force = pop(s) - marchCost[v] - growth(goal, d - 1);
                if (!friendly && d > 1)
                    force += 1;
                if (force <= 0)
                    continue;
                // Filter before ranking. A small nearby scout can reach a
                // hypothesis, yet have too few troops left to exploit it.
                if (mission != Mission::Estimate &&
                    (pop(s) <= threat[s] || (!own(v) && pop(s) <= defense[v] + 1)))
                    continue;
                if (mission == Mission::Capture && s == home && live > 2 && guardHome >= 2)
                    continue;
                if (mission == Mission::Probe &&
                    ((d >= 6 && force < .19f * pressure * rival.concentration) ||
                     force < std::min(24.f, 4.f + .23f * pressure) || (s != striker && d >= 10)))
                    continue;
                if (d < result.d || (d == result.d && force > result.power))
                    result = {s, d, force, {s, v}};
            }
        return result;
    }

    // Keep distinct estimates for every opponent. Attacking a weaker
    // neighbour should not require matching the largest army on the board.
    int guardHome = 0;
    void fronts() {
        guardHome = 0;
        if (players <= 2 || t < 60)
            return;
        std::array<int, 8> dangerBySide{}, deployed{};
        int deadline = INF;
        for (int e : them) {
            int p = tile[e].side;
            if (tile[e].seen != t)
                continue;
            if (tile[e].kind != 2)
                deployed[p] = std::max(deployed[p], pop(e) - 1);
            int d = base[e];
            if (d > 13 || pop(e) < 8)
                continue;
            int incoming = pop(e) - 2 * d;
            dangerBySide[p] = std::max(dangerBySide[p], incoming);
            if (incoming > pop(home))
                deadline = std::min(deadline, d);
        }
        // One stack per side can approach at a time. Two distinct players can
        // threaten from different directions, even in the same tick.
        std::sort(dangerBySide.begin(), dangerBySide.end());
        guardHome = dangerBySide[7] + dangerBySide[6] / 2;
        if (kings.empty())
            return;
        int goal = -1, opposing = pressure;
        float best = -1;
        Race direct;
        for (int c : kings) {
            if (front[c] >= INF)
                continue;
            int p = tile[c].side;
            int mobile =
                std::max(0, int(std::min<std::int64_t>(1000000, o->total_army[p] - o->total_land[p])));
            int reserve = std::max(defense[c], mobile - deployed[p]);
            Race run;
            if (front[c] <= 12) {
                flood(fromGoal, {c});
                run = march(c, fromGoal, units, true, 12, Mission::Capture);
            }
            float bounty =
                std::min(140.f, 12.f + o->total_land[p] + 12.f * std::max(0, int(o->total_cities[p])));
            float val = (25.f + bounty) / (4 + front[c]) / (15 + reserve);
            if (c == target)
                val *= 1.25f;
            if (run.origin >= 0 && run.d < deadline) {
                val += 100 + std::min(20, run.power) * .1f + 30.f / (2 + run.d);
            } else
                run = {};
            if (val > best) {
                best = val;
                goal = c;
                direct = run;
                opposing = std::min(pressure, std::max(10, reserve));
            }
        }
        if (goal < 0) {
            flood(fromGoal, {focus});
            return;
        }
        if (target >= 0 && target != goal && tile[target].kind == 2)
            orders.clear();
        pressure = opposing;
        focus = goal;
        flood(fromGoal, {goal});
        if (direct.origin >= 0)
            choice.offer(direct.next, 26000 + direct.power);
    }
    Move reserveHome(Move m) {
        if (players <= 2 || live <= 2 || m.a != home || m.b < 0 || guardHome < 3 || base[m.b] >= INF ||
            choice.value >= 5000 || hostile(m.b))
            return m;
        if (own(m.b) || pop(home) / 2 > defense[m.b])
            m.half = true;
        return m;
    }

    // Keep an estimate in [0,1] of the recent expansion rate, the fraction
    // of mobile army in one stack, and evidence of movement towards home.
    struct Rival {
        int land = -1, army = 0, breach = -1, damage = 0, breachLoss = 0;
        float expansion = .5f, concentration = .5f, advance = 0.f;
    } rival;
    // Mixture of rushing home, taking land, merging and trading. Reduce
    // confidence over time. Learn only from identifiable full transfers.
    static constexpr std::array<float, 4> neutral = {.38f, .22f, .22f, .18f};
    std::array<float, 4> motives = neutral;
    std::array<float, 4> priorities(int s, int v) const {
        float forward = base[s] > base[v] ? 1.f : -1.f;
        float gain = own(v) ? 1.f : hostile(v) ? -1.f : 0.f;
        float merge = hostile(v) ? 1.f : 0.f;
        float clash = own(v) ? std::min(pop(v) - 1, 15) / 8.f : 0.f;
        return {std::exp(1.7f * forward + .25f * gain), std::exp(1.45f * gain + .28f * forward - .4f * clash),
                std::exp(1.36f * merge + .07f * std::min(17, hostile(v) ? pop(v) : 0)),
                std::exp(1.f * gain + 1.25f * clash)};
    }
    // Learn choices at actual forks separately from the strongest possible
    // rush. Condition on moving one step closer, so an expansion on another
    // front is not a negative example. All features use the pre-move frame.
    using Features = std::array<float, 13>;
    // Straight ahead, backtrack, occupants, structure, resistance, support,
    // progress, onward choices, and four learned direction preferences.
    static constexpr Features priorTurn = {.8f, -2.f, .75f, -.3f, .8f, -.35f, .3f, .27f, .12f};
    Features turning = priorTurn;
    Move rivalHeading;
    int rivalHeadingTick = -10;
    Features branchFeatures(int s, int v, int previous) const {
        int dir = 0;
        while (dir < 4 && adj[s][dir] != v)
            ++dir;
        int exits = 0;
        for (int u : adj[v])
            exits += open(u) && base[u] < base[v];
        Features x = {float(previous >= 0 && s - previous == v - s),
                      float(previous == v),
                      float(own(v)),
                      float(hostile(v)),
                      float(tile[v].kind != 0),
                      std::min(16, own(v) ? pop(v) : 0) / 8.f,
                      std::min(16, hostile(v) ? pop(v) : 0) / 8.f,
                      float(md(v, home) < md(s, home)),
                      float(exits > 1)};
        if (dir < 4)
            x[9 + dir] = 1;
        return x;
    }
    float branchWeight(const Features &x) const {
        float value = 0;
        for (size_t k = 0; k < x.size(); ++k)
            value += x[k] * turning[k];
        return std::exp(std::clamp(value, -6.f, 6.f));
    }
    int previousCell(int s) const {
        return s == rivalHeading.b && t - rivalHeadingTick <= 3 ? rivalHeading.a : -1;
    }
    void learnTurn(int s, int dest) {
        if (base[dest] < base[s]) {
            Features mean{}, actual = branchFeatures(s, dest, previousCell(s));
            float total = 0;
            for (int v : adj[s]) {
                if (!open(v) || base[v] >= base[s])
                    continue;
                auto x = branchFeatures(s, v, previousCell(s));
                float amount = branchWeight(x);
                total += amount;
                for (size_t k = 0; k < x.size(); ++k)
                    mean[k] += amount * x[k];
            }
            // One bounded online log-likelihood update per resolved move.
            for (size_t j = 0; j < mean.size(); ++j)
                turning[j] = std::clamp(turning[j] + .23f * (actual[j] - mean[j] / total), -3.f, 3.f);
        }
        rivalHeading = {s, dest};
        rivalHeadingTick = t;
    }
    int likelyStep(int s) const {
        float best = 0;
        int step = -1;
        for (int v : adj[s])
            if (open(v) && base[v] < base[s]) {
                float weight = branchWeight(branchFeatures(s, v, previousCell(s)));
                if (weight > best) {
                    best = weight;
                    step = v;
                }
            }
        return step;
    }
    void inferPurpose() {
        if (players != 2)
            return;
        if (t != lastTick + 1 || home != o->general_pos) {
            motives = neutral;
            turning = priorTurn;
            rivalHeading = {};
            return;
        }
        for (int j = 0; j < 4; ++j)
            motives[j] += .035f * (neutral[j] - motives[j]);
        for (size_t i = 0; i < turning.size(); ++i)
            turning[i] += .003f * (priorTurn[i] - turning[i]);
        int foe = 1 - me;
        for (int s : them) {
            if (pop(s) < 6 || tile[s].seen != t - 1 || !o->visible[s] || o->owner[s] != foe ||
                o->army[s] != 1 + (t % 50 == 0) + (t % 2 == 0 && tile[s].kind != 0) || last.b == s)
                continue;
            int dest = -1;
            std::array<float, 4> total{};
            for (int v : adj[s]) {
                if (!open(v))
                    continue;
                auto q = priorities(s, v);
                for (int j = 0; j < 4; ++j)
                    total[j] += q[j];
                if (tile[v].seen != t - 1 || !o->visible[v] || o->owner[v] != foe || v == last.a ||
                    v == last.b)
                    continue;
                int expected = pop(s) - 1 + (hostile(v) ? pop(v) : -pop(v)) + (t % 50 == 0) +
                               (t % 2 == 0 && tile[v].kind != 0);
                if (o->army[v] == expected) {
                    if (dest >= 0)
                        return;
                    dest = v;
                }
            }
            if (dest < 0)
                continue;
            learnTurn(s, dest);
            auto p = priorities(s, dest);
            float norm = 0;
            for (int j = 0; j < 4; ++j) {
                motives[j] *= .12f + p[j] / total[j];
                norm += motives[j];
            }
            for (float &weight : motives)
                weight /= norm;
            return;
        }
    }
    float plausibility(Move m) const {
        if (m.a < 0)
            return .4f;
        // Each style is a distribution over moves from this source. Mixing
        // raw exponentials would give a style with large logits extra votes.
        std::array<float, 4> total{};
        for (int v : adj[m.a])
            if (open(v)) {
                auto p = priorities(m.a, v);
                for (int j = 0; j < 4; ++j)
                    total[j] += p[j];
            }
        auto raw = priorities(m.a, m.b);
        float sum = 0;
        for (int j = 0; j < 4; ++j)
            sum += motives[j] * raw[j] / total[j];
        return sum * std::min(1.f, .3f + .04f * pop(m.a));
    }
    // Called before read() replaces the previous frame. Count an enemy capture
    // even when we captured one of its squares on the same tick.
    void observeRival() {
        inferPurpose();
        if (players != 2)
            return;
        const int other = 1 - me;
        int land = int(o->total_land[other]);
        int army = int(std::min<std::int64_t>(1000000, o->total_army[other]));
        if (t != lastTick + 1 || home != o->general_pos) {
            rival = {};
            forecast = {};
            pace = {};
        }
        if (rival.land >= 0) {
            rival.breach = -1;
            rival.breachLoss = 0;
            for (int c : ours)
                if (!o->visible[c] || o->owner[c] != me) {
                    rival.breach = c;
                    break;
                }
            bool taken = hostile(last.b) && o->visible[last.b] && o->owner[last.b] == me;
            bool expanded = land + taken > rival.land || rival.breach >= 0;
            forecast.gained = expanded;
            readTempo(expanded);
            rival.expansion += .12f * (float(expanded) - rival.expansion);
            rival.advance *= .83f;
            if (rival.breach >= 0 && base[rival.breach] <= 14)
                rival.advance += .38f * (1.f - rival.advance);
            // Income is credited after combat. Territory growth increases
            // dispersed reserves without instantly concentrating them.
            // Local observations use -1 for hidden city counts. The general
            // still produces even when no other production is confirmed.
            int cities = std::max(0, int(o->total_cities[other]));
            int produced = (t % 50 == 0 ? land : 0) + (t % 2 == 0 ? 1 + cities : 0);
            rival.damage = std::max(0, rival.army + produced - army);
            // We may have attacked a second enemy stack in the same tick.
            // Only the garrison on the lost tile fought the hidden arrival.
            if (rival.breach >= 0)
                rival.breachLoss = std::min(rival.damage, pop(rival.breach));
            float strength = rival.concentration * std::max(0, rival.army - rival.land);
            strength += (expanded ? -.6f : 1.1f) - .65f * rival.damage;
            rival.concentration = std::clamp(strength / std::max(1, army - land), 0.f, 1.f);
        }
        rival.land = land;
        rival.army = army;
    }
    // Propagate all feasible hidden locations of the main threat. Their
    // armies are alternatives, so merge by maximum rather than addition.
    struct Trace {
        int cell, army;
    };
    std::vector<Trace> traces;
    std::vector<int> touched;
    Grid<int> possiblePower{};
    int hiddenStack = -1, lastContactTick = -1, hiddenPower = 0;
    void trackThreat() {
        if (players != 2)
            return;
        int greatest = -1, visible = 0, peak = 0;
        for (int v : them)
            if (tile[v].seen == t) {
                visible += pop(v);
                peak = std::max(peak, pop(v));
                if (pop(v) > std::max(11, 2 * base[v]) &&
                    (greatest < 0 || pop(v) - 2 * base[v] > pop(greatest) - 2 * base[greatest]))
                    greatest = v;
            }
        int unseen = std::max(0, rival.army - visible);
        float mobile = std::max(1, rival.army - rival.land);
        rival.concentration = std::min(1.f, std::clamp(rival.concentration, std::max(0, peak - 1) / mobile,
                                                       std::max({0, peak - 1, unseen - 1}) / mobile));
        if (t < 70)
            return;
        if (greatest >= 0) {
            if (hiddenStack >= 0 && base[greatest] < base[hiddenStack] && md(greatest, hiddenStack) == 1)
                rival.advance += .5f * (1.f - rival.advance);
            hiddenStack = greatest;
            lastContactTick = t;
            hiddenPower = pop(greatest);
            traces.assign(1, {greatest, hiddenPower});
            return;
        }
        if (hiddenStack < 0 || t > lastContactTick + 5 || unseen < 5) {
            hiddenStack = -1;
            traces.clear();
            return;
        }
        auto consider = [&](int c, int force) {
            if (!open(c) || tile[c].seen == t || base[c] >= INF)
                return;
            force = std::min(unseen, force + (t % 50 == 0));
            if (force <= possiblePower[c])
                return;
            if (!possiblePower[c])
                touched.push_back(c);
            possiblePower[c] = force;
        };
        for (auto v : traces) {
            consider(v.cell, v.army);
            for (int c : adj[v.cell])
                // Only one order per tick. If our territory was captured the
                // only possible move was into the lost cell.
                if (rival.breach < 0 || c == rival.breach)
                    consider(c, v.army - 1 - rival.breachLoss);
        }
        traces.clear();
        hiddenStack = -1;
        for (int c : touched) {
            int army = possiblePower[c];
            possiblePower[c] = 0;
            traces.push_back({c, army});
            if (hiddenStack < 0 || army - 2 * base[c] > hiddenPower - 2 * base[hiddenStack]) {
                hiddenStack = c;
                hiddenPower = army;
            }
        }
        touched.clear();
    }
    // Project the strongest viable approach to our general. Enemy garrisons
    // help the column. Occupying one of our tiles costs its full garrison.
    struct Approach {
        int origin = -1, steps = INF, deficit = -INF;
        bool closing = false;
    } frontRunner;
    Grid<int> toll, stepTo;
    int recentFrom = -1, recentTick = -1, recentHome = -1;

    void predictRush() {
        frontRunner = {};
        if (players != 2 || t < 60)
            return;
        int far = 0;
        for (int e : them)
            if (tile[e].seen == t && pop(e) >= 6 && base[e] <= 18)
                far = std::max(far, base[e]);
        if (!far)
            return;
        // The breadth-first order is topological on the shortest-path DAG.
        int count = flood(arrival, {home});
        toll[home] = 0;
        for (int i = 1; i < count; ++i) {
            int c = queue[i];
            if (base[c] > far)
                break;
            int least = 1000000000;
            for (int v : adj[c])
                if (open(v) && base[v] < base[c]) {
                    int fee = v == home ? 0 : defense[v];
                    if (hostile(v))
                        fee = -(tile[v].seen == t ? pop(v) : std::min(3, defense[v]));
                    if (toll[v] + fee < least) {
                        least = toll[v] + fee;
                        stepTo[c] = v;
                    }
                }
            toll[c] = least + 1;
        }
        float best = -1e9f;
        for (int e : them)
            if (tile[e].seen == t && pop(e) >= 6 && base[e] <= far) {
                int d = base[e];
                bool closing = (recentFrom >= 0 && recentHome == home && t == recentTick + 1 &&
                                md(e, recentFrom) == 1 && d < base[recentFrom]) ||
                               rival.breach == e;
                int impact = std::min(pop(e) - toll[e], rival.army);
                int gap = impact - pop(home) - growth(home, d - 1);
                float score = (std::max(0, gap) + .15f * impact + (closing ? 4 : 0) + 2) / (2 + d);
                if (score > best) {
                    best = score;
                    frontRunner = {e, d, gap, closing};
                }
            }
        recentFrom = frontRunner.origin;
        recentTick = t;
        recentHome = home;
    }

    // A distant stack merits diversions only if we can see evidence that
    // it is closing on our general. Preserve a quicker winning move.
    void counterRush() {
        int d = frontRunner.steps, gap = frontRunner.deficit;
        if (d < 2 || d > 12 || gap <= 0 || choice.value > 24000 ||
            (d > 5 && !frontRunner.closing && rival.advance <= .45f && motives[0] < .61f))
            return;
        int count = gather(home, d);
        const auto &row = dp[home];
        int k = row.cap;
        int need = std::min(row.value[k], pop(home) + gap + 1);
        while (k > 0 && row.value[k - 1] >= need)
            --k;
        if (k > 0 && row.value[k] >= pop(home)) {
            std::vector<Move> moves;
            unpack(home, count, k, moves);
            for (auto m : moves)
                if (valid(m)) {
                    choice.offer(m, 21000);
                    break;
                }
        }
        // Prefer a timely hit from the flank when this takes more pressure
        // off our general per order. Do not count path garrisons twice.
        int line[12], c = frontRunner.origin;
        for (int i = 0; i < d; ++i) {
            line[i] = c;
            // The loss estimate above guards against the strongest path.
            // Place flank support on the most likely first branch, then
            // assume efficient movement until new evidence arrives.
            c = i == 0 ? likelyStep(c) : stepTo[c];
        }
        auto onLine = [&](int v) { return std::find(line, line + d, v) != line + d; };
        float chance = 1.f, best = 4.f;
        Move pick;
        for (int i = 0; i <= std::min(d - 1, 4); ++i) {
            c = line[i];
            if (i) {
                // A fork makes an advance commitment less reliable.
                int previous = line[i - 1];
                auto weight = [&](int v) {
                    return branchWeight(
                        branchFeatures(previous, v, i > 1 ? line[i - 2] : previousCell(previous)));
                };
                float branch = weight(c), sum = branch;
                for (int v : adj[previous])
                    if (open(v) && v != c && base[v] < base[previous])
                        sum += weight(v);
                chance *= .25f + .75f * branch / sum;
            }
            for (int u : adj[c]) {
                if (!own(u) || u == home || onLine(u))
                    continue;
                if (!i) {
                    float score = 2.f * std::min(gap + 2, pop(u) - 1);
                    if (score > best) {
                        pick = {u, c};
                        best = score;
                    }
                    continue;
                }
                int branches = gather(u, i);
                const auto &supply = dp[u];
                for (int moves = 1; moves <= supply.cap; ++moves) {
                    if (supply.hasHome[moves])
                        continue;
                    float score = chance * std::min(supply.value[moves], gap + 2) / (moves + 1.f);
                    if (score <= best)
                        continue;
                    std::vector<Move> ordersToSide;
                    unpack(u, branches, moves, ordersToSide);
                    int overlap = 0;
                    for (auto m : ordersToSide)
                        if (onLine(m.a))
                            overlap += pop(m.a) - 1;
                    score = chance * std::min(supply.value[moves] - overlap, gap + 2) / (moves + 1.f);
                    if (score <= best || ordersToSide.empty())
                        continue;
                    Move m = ordersToSide.front();
                    if (!valid(m) || (last.b == m.a && last.a == m.b) || threat[m.a] > 2)
                        continue;
                    best = score;
                    pick = m;
                }
            }
        }
        if (pick.a >= 0)
            choice.offer(pick, 22700);
    }
    void reinforceFromMemory() {
        if (hiddenStack < 0 || t <= lastContactTick || t > lastContactTick + 5 || choice.value > 10000 ||
            pressure < 12)
            return;
        int eta = base[hiddenStack];
        if (eta <= 1 || eta > 15 || hiddenPower < pop(home) + 2 * eta || pressure < pop(home) + eta)
            return;
        // An ageing, distant contact is less urgent without signs of pursuit.
        if (eta > 6 && t - lastContactTick > 2 && rival.advance < .15f && rival.expansion > .5f)
            return;
        int count = gather(home, eta);
        int k = dp[home].cap;
        int need = hiddenPower - eta - growth(home, eta - 1);
        // The DP stores movable units, excluding the one left on the tile.
        // A tie leaves the defender in control.
        while (k > 0 && dp[home].value[k - 1] + 1 >= need)
            --k;
        std::vector<Move> moves;
        unpack(home, count, k, moves);
        for (auto m : moves)
            if (valid(m)) {
                choice.offer(m, 5100);
                break;
            }
    }
    // A probe that can continue beyond its target may trade surplus army
    // for information, but never additional distance. Compare whole routes.
    Move probeStep(const Race &probe) {
        if (probe.power < 7)
            return probe.next;
        int c = probe.origin;
        routesTo(focus);
        float best = -1e9f;
        Move next = probe.next;
        for (int v : adj[c])
            if (open(v) && route[v] + 1 == route[c]) {
                int add = own(v) ? pop(v) : -defense[v];
                if (pop(c) + add <= threat[v] + 1 || (v != probe.next.b && pop(c) - costTo[v] < 5))
                    continue;
                float value = coverageOnRoute(c, focus, v) * 20.f + std::clamp(add, -9, 6) +
                              1.4f * hostile(v) - .32f * std::min(30, threat[v]);
                if (value > best) {
                    best = value;
                    next.b = v;
                }
            }
        return next;
    }
    // Direct attacks in a duel compete for the same orders as assembly
    // and border work. Only commit the first transfer, then recompute from
    // the observed result. A new route can collect a second stack en route.
    static constexpr int assaultDepth = 20, assaultWidth = 30;
    struct Column {
        std::array<int, assaultDepth + 1> road{};
        int force = 0, contact = -1;
        float gain = 0, merit = 0;
    };
    struct Strike {
        Move move;
        int eta = INF;
        float edge = 0;
    };
    bool continuingStrike = false;
    struct Relief {
        std::vector<int> supports;
        int hidden = 0;
    };
    Relief defenders(int horizon) const {
        Relief reserves;
        int visible = 0;
        for (int c : them)
            if (tile[c].seen == t) {
                visible += std::max(0, pop(c) - 1);
                if (pop(c) >= 3 && c != focus && fromGoal[c] <= horizon + 2)
                    reserves.supports.push_back(c);
            }
        auto &v = reserves.supports;
        if (v.size() > 12) {
            std::partial_sort(v.begin(), v.begin() + 12, v.end(),
                              [&](int a, int b) { return pop(a) > pop(b); });
            v.resize(12);
        }
        // The general's remembered garrison is charged at the destination.
        int garrison = tile[focus].seen == t ? 0 : std::max(0, defense[focus] - 1);
        reserves.hidden = std::max(0, pressure - visible - garrison);
        return reserves;
    }
    float reliefCost(const Relief &reserves, const Column &line, int step, int contact) const {
        // Count a visible reserve only once. If it cannot reach the general
        // in time, allow a hit on the moving source. Manhattan distance is
        // optimistic for the defender on obstructed flanks.
        int warning = std::max(1, step - contact);
        struct Support {
            int force = 0, eta = 0;
        } largest, runnerUp;
        for (int c : reserves.supports) {
            auto end = line.road.begin() + step;
            if (std::find(line.road.begin(), end, c) != end)
                continue;
            int eta = fromGoal[c];
            if (eta > warning) {
                int k = contact;
                for (; k < step; ++k)
                    if (md(c, line.road[k]) <= k - contact + 1)
                        break;
                if (k == step)
                    continue;
                eta = k - contact + 1;
            }
            Support current{pop(c) - 1, eta};
            if (current.force > largest.force) {
                runnerUp = largest;
                largest = current;
            } else if (current.force > runnerUp.force)
                runnerUp = current;
        }
        // Two independent relief columns have to share the same clock.
        float share = largest.eta + runnerUp.eta <= warning ? .65f : .1f;
        float unseen = std::min(2.f * warning + 5, reserves.hidden * .26f * unit(warning / 7.f));
        return largest.force + share * runnerUp.force + unseen;
    }
    Strike assault(int deadline) const {
        Strike best;
        const int horizon = std::min(assaultDepth, deadline);
        if (focus < 0 || !hostile(focus) || tile[focus].kind != 2 || front[focus] > horizon)
            return best;
        auto reserves = defenders(horizon);
        std::array<Column, assaultWidth> active{};
        std::array<Column, 4 * assaultWidth> next{};
        auto rank = [](const Column &a, const Column &b) { return a.merit > b.merit; };
        int count = 0;
        float high = -1e8f;
        for (int step = 1; step <= horizon; ++step) {
            int generated = 0;
            for (int j = 0; j < (step == 1 ? int(units.size()) : count); ++j) {
                Column fresh;
                if (step == 1) {
                    int s = units[j];
                    if (fromGoal[s] > horizon || pop(s) < 4 || threat[s] >= pop(s))
                        continue;
                    fresh.road[0] = s;
                    fresh.force = pop(s);
                    around(s, 1, [&](int c) {
                        if (hostile(c) && tile[c].seen == t)
                            fresh.contact = 0;
                    });
                }
                const auto &r = step == 1 ? fresh : active[j];
                int root = r.road[0], u = r.road[step - 1];
                for (int v : adj[u]) {
                    // A simple path cannot harvest a friendly stack twice.
                    // Never route through our general to evade the launch check.
                    if (!open(v) || v == home || fromGoal[v] + step > horizon ||
                        fromGoal[v] + step > fromGoal[root] + 4 ||
                        std::find(r.road.begin(), r.road.begin() + step, v) != r.road.begin() + step ||
                        (step == 1 && root == last.b && v == last.a && own(v)))
                        continue;
                    if (root == home && frontRunner.deficit + pop(home) - 1 > 0 &&
                        frontRunner.steps < step + fromGoal[v])
                        continue;
                    int guard = defense[v] + (tile[v].side >= 0 ? growth(v, step - 1) : 0);
                    int force = r.force - 1 + (own(v) ? guard : -guard);
                    if (force <= 0 || (step == 1 && v != focus && force <= threat[v]))
                        continue;
                    float gain = r.gain + (own(v) ? 0.f : hostile(v) ? 2.f : 1.f);
                    if (hostile(v) && tile[v].kind == 1)
                        gain += 15;
                    int contact = r.contact;
                    if (contact < 0 && (!own(v) || enemy[v] <= 1))
                        contact = step;
                    if (v == focus) {
                        float edge = force - reliefCost(reserves, r, step, contact);
                        // Preserve close attempts and races. A speculative
                        // long shot cannot preempt a funded assembly plan.
                        if (edge <= 0 && deadline == INF && step > 3)
                            continue;
                        float score = -3.f * step + .45f * std::clamp(edge, -45.f, 25.f) + .55f * gain;
                        if (edge > 0)
                            score += 60;
                        if (root == last.b)
                            score += 1.5f;
                        if (score > high) {
                            high = score;
                            best = {{root, step == 1 ? v : r.road[1]}, step, edge};
                        }
                        continue;
                    }
                    // Credit production on the tile that changed hands only
                    // after the order resolves, before its next departure.
                    force += growth(v, step) - growth(v, step - 1);
                    if (force <= 1 || step >= horizon)
                        continue;
                    if (generated == int(next.size())) {
                        std::nth_element(next.begin(), next.begin() + assaultWidth, next.end(), rank);
                        generated = assaultWidth;
                    }
                    auto &add = next[generated++];
                    add = r;
                    add.road[step] = v;
                    add.contact = contact;
                    add.force = force;
                    add.gain = gain;
                    add.merit = .27f * std::min(150, force) - 2.7f * fromGoal[v] + gain;
                }
            }
            if (!generated || step >= best.eta + 2)
                break;
            count = std::min(assaultWidth, generated);
            if (generated > count)
                std::nth_element(next.begin(), next.begin() + count, next.begin() + generated, rank);
            std::copy_n(next.begin(), count, active.begin());
        }
        return best;
    }
    // A known general can justify racing to a simultaneous capture. A search
    // target requires a head start and spare army. Otherwise try to cut the
    // enemy's route or bring reinforcements home before its arrival.
    void raceToGeneral() {
        continuingStrike = false;
        if (players != 2 || t < 60 || units.empty())
            return;
        Race counter = march(home, base, them, false, 18);
        if (!kings.empty()) {
            Strike attack = assault(counter.d);
            if (attack.move.a >= 0) {
                continuingStrike = attack.move.a == last.b && attack.edge >= 4;
                choice.offer(attack.move, 30000 + std::max(0.f, attack.edge));
                return;
            }
        } else if (t >= dispatch() && focus >= 0) {
            Race probe = march(focus, fromGoal, units, true, 16, Mission::Probe);
            if (probe.origin >= 0 && probe.d + 1 < counter.d) {
                choice.offer(probeStep(probe), 34 + probe.power * .1f);
            }
        }
        if (choice.value >= 5000 || counter.origin < 0 || counter.d <= 1 || counter.d > 12)
            return;
        int e = counter.origin, d = counter.d;
        if (kings.empty() && striker >= 0 && fromGoal[striker] < d - 3 && fromGoal[striker] <= 6 &&
            pop(striker) > fromGoal[striker] * 2 + 15)
            return;
        flood(arrival, {e});
        float best = 0;
        Move block;
        for (int s : units) {
            if (s == home || pop(s) < 3 || arrival[s] > d + 1 || base[s] > d + 1)
                continue;
            for (int v : adj[s]) {
                if (!open(v) || arrival[v] >= arrival[s])
                    continue;
                int off = arrival[v] + base[v] - d;
                if (v != e && !own(v) && pop(s) <= defense[v] + 1)
                    continue;
                int worth = std::min(counter.power + 3, pop(s) - 1 + (own(v) ? pop(v) : 0));
                if (v != e && worth < std::min(7, counter.power / 2))
                    continue;
                float score =
                    2 * worth - 1.35f * off - 1.f * arrival[v] - (last.a == v && s == last.b ? 4 : 0);
                if (repeatsChase(s, v, e, d))
                    continue;
                if (v == e)
                    score += 20;
                if (score > best) {
                    best = score;
                    block = {s, v};
                }
            }
        }
        if (best > 0) {
            choice.offer(block, 16000 + best);
            return;
        }
        int count = gather(home, d);
        auto &row = dp[home];
        int k = row.cap;
        if (row.value[k] + 1 - pop(home) < counter.power - 3)
            return;
        while (k > 0 && row.value[k - 1] >= pop(home) + counter.power)
            --k;
        std::vector<Move> moves;
        unpack(home, count, k, moves);
        for (auto m : moves)
            if (valid(m)) {
                choice.offer(m, 14500);
                return;
            }
    }
    void respond() {
        danger = -1;
        striker = -1;
        int worst = 0;
        for (int e : them) {
            if (tile[e].seen != t || pop(e) < 3 || base[e] > 20)
                continue;
            int value = pop(e) - base[e] * 2;
            if (value > worst) {
                worst = value;
                danger = e;
            }
        }
        for (int s : units)
            if (striker < 0 || pop(s) > pop(striker))
                striker = s;
        if (danger < 0 || striker < 0)
            return;
        int e = danger, d = base[e];
        if (players == 2 && d > 5 && frontRunner.deficit < 1 && !frontRunner.closing && motives[0] < .48f)
            return;
        if (d == 1 && pop(e) > pop(home) + 1) {
            int best = 0;
            for (int s : adj[home])
                if (own(s) && pop(s) > best && pop(s) > 1) {
                    choice.offer({s, home}, 10000 + pop(s));
                    best = pop(s);
                }
            for (int s : adj[e])
                if (own(s) && s != home && pop(s) > 1)
                    choice.offer({s, e}, 10000 + pop(s));
            if (choice.value >= 5000)
                return;
        }
        if (pop(e) < std::max(9, 3 * d) && d >= 3)
            return;
        if (d > 1 && pop(e) < pop(home) + 1 && pop(e) < 12)
            return;
        if (pop(striker) > fromGoal[striker] * 2 + 12 && fromGoal[striker] < d + 1 &&
            (fromGoal[striker] <= 8 || !kings.empty()))
            return;
        flood(arrival, {e});
        for (int s : units) {
            int x = arrival[s];
            if ((x > 1 && base[s] > d) || x > d || x >= 14 || pop(s) < std::max(3, std::min(16, pop(e) / 3)))
                continue;
            if (s == home && ((x == 1 && pop(s) <= pop(e) + 1) || (x > 1 && pop(s) < pop(e))))
                continue;
            for (int v : adj[s])
                if (open(v) && arrival[v] < x) {
                    int bonus = own(v) ? pop(v) : -defense[v];
                    if (v != e && pop(s) + bonus <= 2)
                        continue;
                    int off = base[v] + arrival[v] - d;
                    float gain =
                        0.25f * std::clamp(bonus, -20, 20) + std::min(pop(s), pop(e)) * 1.f / x - 1.6f * off;
                    if (v == e)
                        gain += 100;
                    if (repeatsChase(s, v, e, d))
                        continue;
                    if (off >= 2 && x >= d && x > 1)
                        continue;
                    choice.offer({s, v}, 6000 + gain);
                }
        }
        if (choice.value >= 5000)
            return;
        if (worst <= pop(home))
            return;
        int count = gather(home, d);
        int k = dp[home].cap;
        if (dp[home].value[k] + 2 * d + 2 < worst)
            return;
        while (k > 0 && dp[home].value[k - 1] >= std::min(dp[home].value[k], worst + 2))
            --k;
        std::vector<Move> rescue;
        unpack(home, count, k, rescue);
        for (auto m : rescue)
            if (pop(m.a) > 1) {
                choice.offer(m, 5000);
                break;
            }
    }
    // Score open walks by their land swing and the force left at the end.
    // An occupied enemy tile changes both players' income on the next pulse.
    static constexpr int depth = 17;
    struct Walk {
        std::array<int, depth + 1> path;
        int force;
        float gain, rank, coverage;
    };
    float discounted(float gain, int step) const { return gain / (1.f + .075f * (step - 1)); }
    // On a cardinal move only three new squares can enter the 3x3 view.
    // Charge a hypothesis on the first step that would reveal it, including
    // on paths that turn back alongside an earlier segment.
    float newlyVisible(const int *path, int length, int next) const {
        if (vision[next] == 0)
            return 0;
        int previous = path[length - 1];
        int dx = next % w - previous % w, dy = next / w - previous / w;
        float result = 0;
        for (int i = -1; i <= 1; ++i) {
            int x = next % w + dx + i * dy, y = next / w + dy + i * dx;
            if (x < 0 || x >= w || y < 0 || y >= h || mass[y * w + x] == 0)
                continue;
            bool fresh = true;
            for (int j = length - 2; j >= 0; --j)
                if (std::abs(x - path[j] % w) <= 1 && std::abs(y - path[j] / w) <= 1) {
                    fresh = false;
                    break;
                }
            if (fresh)
                result += mass[y * w + x];
        }
        return result;
    }

    // Score both information and the ability to capitalise on the contact.
    // A one-unit scout can reveal a king, but usually cannot finish the game.
    Grid<float> bestProbe;
    Grid<int> probeNext;
    float probeValue(int s, int v, int d, int force, float coverage, float income) const {
        float detour = std::max(0, d + fromGoal[v] - fromGoal[s]);
        float strength = std::min(1.f, .55f + force / 48.f);
        return (coverage * strength + .002f * income - .004f * detour) / (4.f + d);
    }
    std::vector<Walk> pool, frontier;
    Grid<int> slot;
    int pressure = 0;
    int dispatch() const { return players == 2 ? 70 : 68; }
    void field() {
        // Before the second land bonus, prioritise a chain of cheap captures.
        const bool earlyRaid = t >= 65 && t < 100;
        pool.clear();
        std::fill_n(bestProbe.begin(), n, 0.f);
        for (int c : units) {
            if (c == home &&
                (threat[home] > 1 || (t > 59 && t < dispatch()) || (t >= 87 && pop(c) < .5f * pressure)))
                continue;
            Walk wv{};
            wv.path[0] = c;
            wv.force = pop(c);
            pool.push_back(wv);
        }
        for (int d = 1; d <= depth && !pool.empty(); ++d) {
            frontier.clear();
            std::fill_n(slot.begin(), n, -1);
            for (const auto &a : pool) {
                int s = a.path[0], c = a.path[d - 1];
                for (int v : adj[c]) {
                    if (v < 0 || tile[v].rock ||
                        std::find(a.path.begin(), a.path.begin() + d, v) != a.path.begin() + d)
                        continue;
                    if (d == 1 && threat[c] >= pop(c) && (!hostile(v) || pop(v) <= pop(c)))
                        continue;
                    bool ally = own(v), foe = hostile(v);
                    int guard = defense[v] + (tile[v].side >= 0 ? growth(v, d - 1) : 0);
                    int power = a.force - 1 + (ally ? guard : -guard);
                    if (power < 1)
                        continue;
                    if (tile[v].kind == 1 && !ally && !foe && guard > 20)
                        continue;
                    float gain = a.gain;
                    if (ally)
                        gain -= earlyRaid ? .17f : .13f;
                    else {
                        gain += foe ? (earlyRaid ? 3.7f : 3.15f) : 1.f;
                        if (foe && tile[v].kind == 1)
                            gain += earlyRaid ? 22 : 28;
                        if (foe && tile[v].kind == 2)
                            gain += earlyRaid ? 360 : 400;
                        if (foe && !earlyRaid)
                            gain += .13f * std::min(22, guard);
                        if (tile[v].seen < 0)
                            gain += earlyRaid ? .1f : .19f;
                        if (!foe && guard > 0)
                            gain -= (earlyRaid ? .95f : .65f) * guard;
                        if (d < 4 && threat[v] >= power)
                            gain -= (earlyRaid ? .8f : .65f) * std::min(16, power);
                    }
                    int first = d == 1 ? v : a.path[1];
                    float coverage = a.coverage;
                    if (!ally && kings.empty() && vision[v] > 0) {
                        float discovered = newlyVisible(a.path.data(), d, v);
                        coverage += discounted(discovered, d);
                        if (discovered > 0 && d <= 16) {
                            float q = probeValue(s, v, d, power, coverage, gain);
                            if (q > bestProbe[s]) {
                                bestProbe[s] = q;
                                probeNext[s] = first;
                            }
                        }
                    }
                    float progress = std::clamp(fromGoal[s] - fromGoal[v], -20, 20);
                    float merit = gain + .42f * progress + .08f * std::min(30, power) +
                                  coverage * (t < 100 ? 9.f : 20.f);
                    if (earlyRaid) {
                        merit = gain + .3f * progress + .04f * std::min(18, power) + coverage * 5.f;
                        if (d > 100 - t && gain < 180)
                            merit -= 5 * (d - (100 - t));
                    }
                    float value = merit / (d + 1.6f);
                    if (d == 1 && !ally)
                        value = std::max(value, foe ? 1.55f : 0.87f);
                    if (d == 1 && !ally && !foe && s != home && pop(s) <= 3 && threat[v] <= 1) {
                        int exits = 0;
                        for (int x : adj[v])
                            exits += open(x) && !own(x);
                        value = 1.48f + .016f * std::min(17, base[v]) + .032f * exits +
                                .02f * (fromGoal[s] - fromGoal[v]);
                    }
                    if (s == last.b && first == last.a)
                        value *= .4f;
                    choice.offer({s, first}, value);
                    if (power < 2 || d == depth)
                        continue;
                    float rank = merit + .11f * std::min(40, power);
                    int &idx = slot[v];
                    if (idx >= 0 && frontier[idx].rank >= rank)
                        continue;
                    if (idx < 0) {
                        idx = int(frontier.size());
                        frontier.push_back(a);
                    }
                    auto &b = frontier[idx];
                    b = a;
                    b.path[d] = v;
                    b.force = power;
                    b.gain = gain;
                    b.coverage = coverage;
                    b.rank = rank;
                }
            }
            // One survivor per endpoint, then a global beam bound.
            if (frontier.size() > 40) {
                std::nth_element(frontier.begin(), frontier.begin() + 40, frontier.end(),
                                 [](auto &a, auto &b) { return a.rank > b.rank; });
                frontier.resize(40);
            }
            pool.swap(frontier);
        }
    }
    std::vector<Move> orders;
    int entered = -1, prep = 0;
    float quality = 0;
    Grid<int> route, link, costTo;
    Grid<float> prizes;
    float coverageOnRoute(int c, int goal, int nextStep) const {
        int routePath[25] = {c};
        int d = 0;
        float value = 0;
        while (c != goal && d < 24) {
            c = d == 0 ? nextStep : link[c];
            value += discounted(newlyVisible(routePath, d + 1, c), d + 1);
            routePath[++d] = c;
        }
        return value;
    }
    // Shortest paths form a DAG. For each approach compare the *union* of
    // the views along its suffix, keeping troop cost and captures separate.
    int routeGoal = -1;
    void routesTo(int goal) {
        if (routeGoal == goal)
            return;
        routeGoal = goal;
        bool explore = tile[goal].kind == 0 && kings.empty();
        int count = flood(route, {goal});
        link[goal] = -1;
        costTo[goal] = 1 + defense[goal];
        prizes[goal] = 0;
        for (int i = 1; i < count; ++i) {
            int c = queue[i];
            float best = -1e30f;
            for (int v : adj[c])
                if (open(v) || v == goal) {
                    if (route[v] + 1 != route[c])
                        continue;
                    int cost = costTo[v] + 1 + (own(c) ? -std::min(5, pop(c)) : defense[c]);
                    float value = prizes[v] + (hostile(c) ? 2.4f : own(c) ? -.5f : 1.f);
                    float score = 2 * value - cost;
                    if (explore && route[c] <= 18)
                        score += 28.f * coverageOnRoute(c, goal, v);
                    if (score > best) {
                        best = score;
                        link[c] = v;
                        costTo[c] = cost;
                        prizes[c] = value;
                    }
                }
        }
    }
    // Part of the opposing army cannot relieve this target in time.
    // Allocate the rest between the garrison and the route interceptors,
    // discounting the stationary garrison already included in route cost.
    int coverEstimate(int goal, int eta) const {
        int remote = 0;
        for (int e : them)
            if (tile[e].seen == t && e != goal && md(e, goal) > eta + 3)
                remote += std::max(0, pop(e) - 1);
        int slack = std::max(0, pressure - remote - std::max(0, defense[goal] - 1));
        float concentration = .22f + .33f * rival.concentration;
        if (pace.preparing)
            concentration += .13f;
        if (t - econ.spending < 14)
            concentration *= .6f;
        return int(std::min(slack * concentration, 3.f * eta + 8.f));
    }
    // A long rally is a poor use of the last moves before production if
    // the column would only cross friendly terrain and still be stopped.
    bool overstretched(int goal, int k, int d, int left) const {
        if (players != 2 || tile[goal].kind == 1 || k <= 2 || t < 74)
            return false;
        int until = 50 - t % 50;
        if (k + d + 2 <= until || (k + 2 < until && d <= 6))
            return false;
        int guard = coverEstimate(goal, k + d);
        if (tile[goal].kind == 2 && left > guard + 2)
            return false;
        int bonus = std::min(d, until - k);
        if (bonus > 4 && left >= guard / 2)
            return false;
        return until < 19 || left <= guard / 2;
    }

    // Compare the staging points by gathering time, arrival strength,
    // conquered income and the chance to reveal the general en route.
    void plan(int goal, float reward) {
        bool city = tile[goal].kind == 1;
        bool king = tile[goal].kind == 2;
        routesTo(goal);
        std::vector<int> gates;
        for (int c : ours)
            if (route[c] > 0 && route[c] < INF && !own(link[c]) && threat[c] < std::max(2, pop(c)))
                gates.push_back(c);
        auto rank = [&](int c) {
            return route[c] + .10f * costTo[link[c]] - .15f * prizes[link[c]] - .12f * std::min(100, pop(c));
        };
        std::sort(gates.begin(), gates.end(), [&](int a, int b) { return rank(a) < rank(b); });
        int limit = city ? 3 : 7;
        for (int r = 0; r < std::min(limit, int(gates.size())); ++r) {
            int c = gates[r], d = route[c];
            if (d > (city ? 12 : 65))
                continue;
            float reveal = city || king ? 0.f : coverageOnRoute(c, goal, link[c]);
            // Budget both assembly and travel against the next land bonus.
            // Keep a minimum assembly window for long or late expeditions.
            int until = 50 - t % 50;
            int cap = (city || players != 2) ? 35 : std::clamp(until - d - 3, 16, 32);
            int budget =
                std::min((t < 100 ? (players == 2 ? std::max(11, 26 - expansionBudget()) : 10) : cap),
                         int(ours.size()) - 1);
            // Find a route whose gathering tree never consumes the home guard.
            bool protect = !city && reserveTarget() > 0;
            if (protect && c == home)
                continue;
            int size = gather(c, budget, protect);
            int bestK = -1;
            for (int k = 0; k <= dp[c].cap; ++k) {
                int force = dp[c].value[k] + 1;
                // The general produces while the other branches consolidate.
                if (dp[c].hasHome[k])
                    force += growth(home, k - layer[home]);
                if (force <= 1 || (k == 0 && threat[c] >= pop(c)))
                    continue;
                int spare = force - costTo[link[c]];
                if (king || (city && hostile(goal)))
                    spare -= std::min(13, (k + d - 1) / 3);
                if (spare <= 0 || overstretched(goal, k, d, spare))
                    continue;
                float merit = 0;
                if (city) {
                    merit = reward / (k + d + 3);
                } else {
                    int reserve = std::max(0, pressure - (king ? defense[goal] : 0));
                    float need = players == 2 ? 4.f + (.27f + .20f * rival.concentration) * reserve + .4f * d
                                              : 6.f + .53f * reserve + .5f * d;
                    need = std::min(130.f,
                                    t < 100 ? (players == 2 ? std::max(14.f, 30.f - 1.3f * expansionBudget())
                                                            : 2.f + .14f * pressure)
                                            : need);
                    float ratio = std::min(1.0f, spare / need);
                    float success = ratio * ratio;
                    // Avoid emptying home for a speculative expedition while
                    // the opponent is closing in or taking land quickly.
                    if (players == 2 && !king && (rival.advance > .28f || rival.expansion > .7f) &&
                        dp[c].hasHome[k] && k > 4)
                        success *= .7f;
                    if (players == 2 && !king && k > 9 && k + d > until - 6)
                        success *= .8f;
                    if (players == 2 && !king && k + d >= until && k > 6)
                        success *= .67f;
                    merit = (reward * (1.f + .5f * reveal) * std::max(king ? .25f : .06f, success) +
                             prizes[link[c]]) /
                            (k + d + 5);
                }
                if (merit > quality) {
                    quality = merit;
                    bestK = k;
                }
            }
            if (bestK < 0)
                continue;
            orders.clear();
            unpack(c, size, bestK, orders);
            prep = int(orders.size());
            for (int u = c; u != goal; u = link[u])
                orders.push_back({u, link[u]});
            target = goal;
            entered = t;
        }
    }
    bool valid(Move m) const { return own(m.a) && pop(m.a) > 1 && m.b >= 0 && !tile[m.b].rock; }
    // Combat removes equal armies on both sides. Subtract the land pulse
    // and skip our own neutral purchases before inferring their income.
    struct Economy {
        int cities = 0, enemyCities = 0, army = 0;
        int previous = -1, prevHome = -1, spending = -100;
        int firstInvestment = -1, payment = 0;
        bool cityAttack = false;
    } econ;
    void readIncome() {
        if (players != 2)
            return;
        if (econ.previous + 1 != t || econ.prevHome != home)
            econ = {};
        int cities = 0, confirmed = 0;
        for (int c : ours)
            cities += tile[c].kind == 1;
        for (int e : them)
            confirmed += tile[e].kind == 1 && tile[e].seen == t;
        int land = int(ours.size()) - rival.land;
        int army = int(std::min<std::int64_t>(o->total_army[me], 1000000)) - rival.army;
        econ.payment = 0;
        if (econ.previous >= 0 && !econ.cityAttack) {
            int delta = army - econ.army - (t % 50 == 0 ? land : 0);
            int payment = delta - (t % 2 == 0 ? cities - econ.enemyCities : 0);
            // Detect the first large neutral garrison payment, including
            // an initial installment that may not yet have secured a city.
            econ.payment = std::max(0, payment);
            if (payment >= 20 && econ.firstInvestment < 0 && !econ.enemyCities)
                econ.firstInvestment = t;
            if (payment >= 27)
                econ.spending = t;
            if (t % 2 == 0 && cities >= delta && cities - delta <= econ.enemyCities + 2)
                econ.enemyCities = cities - delta;
        }
        econ.previous = t;
        econ.prevHome = home;
        econ.enemyCities = std::max(econ.enemyCities, confirmed);
        econ.cities = cities;
        econ.army = army;
    }

    // Count successful expansion events, not issued orders. A capture
    // we made on the same tick may have masked the opponent's land gain.
    struct Pace {
        int growth = 0, opening = 0, lateGrowth = 0;
        bool guarded = true;
        float rate = .5f;
        bool preparing = false, observedPulse = false;
        // The first 18 moves after the second land bonus anchor the prior.
        // Missing observations invalidate that prior and all subsequent samples.
        int early = -1;
        float recentRate = .5f;
        int signals = 0;
    } pace;
    // Give that early signal less influence as more complete waves arrive.
    bool earlyPause() const {
        return pace.early >= 0 && pace.early <= 4 && (t < 250 || pace.recentRate < .50f);
    }
    bool rivalExpandsFast() const { return pace.early >= 13 && (t < 250 || pace.recentRate > .44f); }
    bool rivalConserves() const { return earlyPause() || (pace.signals >= 2 && pace.recentRate < .28f); }
    void readTempo(bool gained) {
        int phase = t % 50;
        if (!phase) {
            pace.growth = 0;
            pace.observedPulse = true;
        } else if (phase <= 18) {
            pace.growth += gained;
            if (phase == 18 && t >= 118 && pace.observedPulse) {
                if (t == 118)
                    pace.early = pace.growth;
                float alpha = pace.signals ? .38f : 1.f;
                pace.recentRate += alpha * (pace.growth / 18.f - pace.recentRate);
                pace.signals++;
            }
            if (t == 55)
                pace.opening = pace.growth;
            if (phase == 12) {
                float rate = pace.growth / 12.f;
                pace.rate = t == 62 ? rate : pace.rate * .55f + .45f * rate;
            }
        }
        // Continued expansion late in this wave often leaves the first
        // main column close to the opposing general. Treat missing data
        // and a very early first expansion as reasons to avoid assuming a clear path.
        if (t >= 71 && t <= 74) {
            pace.lateGrowth += gained;
            if (t == 74 && !missedExpansion)
                pace.guarded = pace.lateGrowth >= 2 || pace.growth < 13 || launch <= 20;
        }
        // Few new tiles can mean either a standing guard or an attack.
        pace.preparing = phase >= 4 && phase < 30 && 2 * pace.growth < std::min(phase, 18);
    }
    // Learn the distribution of *future* observations from this match only.
    // The snapshots in the ring have no labels until twelve more frames arrive.
    struct Context {
        float speed = 0, contact = 0, push = 0, alarm = 0, paid = 0;
        int tick = -1;
        int gains = 0, hits = 0;
    };
    struct Outlook {
        float gains12 = 6, breach12 = 0;
    };
    struct Forecast : Outlook {
        bool gained = false, exposed = false;
        int gains = 0, hits = 0, sample = 0;
        float expansion = .5f, intrusion = 0, cost = 0;
        // A short movement history, a slower style estimate, and a memory of
        // earlier responses when our column was or was not in enemy sight.
        std::array<Context, 96> past{};
        Context now;
        Outlook challenge;
    } forecast;
    static float unit(float x) { return std::clamp(x, 0.f, 1.f); }

    Outlook anticipate(Context query) const {
        const auto &f = forecast;
        // Partial pooling. In a new position regress short bursts towards
        // the longer tempo. Near a dividend, old momentum decays faster.
        int until = 50 - t % 50;
        float momentum = .44f * std::min(1.f, until / 12.f);
        float rate = momentum * query.speed + (.78f - momentum) * f.expansion + .22f * pace.rate;
        float risk = .025f + .22f * f.intrusion + .22f * query.contact + .38f * query.push +
                     .22f * rival.advance + (f.exposed ? .08f : 0.f);
        risk = unit(risk - .12f * query.paid - .07f * query.alarm);
        float prior = 3.f, weight = prior, expansion = prior * rate, attacks = prior * risk;
        for (const auto &row : f.past) {
            int age = t - row.tick;
            if (row.tick < 0 || age < 12)
                continue;
            int phase = age % 50;
            float diff = std::min(phase, 50 - phase) / 10.f;
            auto sq = [](float x) { return x * x; };
            float distance = sq(diff) + 2 * sq(query.speed - row.speed) +
                             3 * sq(query.contact - row.contact) + 4 * sq(query.push - row.push) +
                             3 * sq(query.alarm - row.alarm) + 2 * sq(query.paid - row.paid);
            float wgt = 1.f / ((1.f + distance) * (1.f + distance) * (1.f + age / 360.f));
            weight += wgt;
            expansion += wgt * row.gains / 12.f;
            attacks += wgt * (row.hits > 0);
        }
        return {12 * unit(expansion / weight), unit(attacks / weight)};
    }

    void updateForecast() {
        if (players != 2)
            return;
        auto &f = forecast;
        if (econ.spending == t || econ.firstInvestment == t)
            f.cost += econ.payment;
        // Unrecovered spending declines as newly purchased cities produce.
        f.cost = std::max(0.f, f.cost - .5f * std::max(1, econ.enemyCities));
        if (t < 50) {
            around(home, 1, [&](int v) { f.exposed |= hostile(v) && tile[v].seen == t; });
            return;
        }
        bool hit = rival.breach >= 0 && base[rival.breach] <= 8;
        f.gains += f.gained;
        f.hits += hit;
        f.expansion += .014f * (float(f.gained) - f.expansion);
        f.intrusion += .025f * (float(hit) - f.intrusion);
        float contact = 0, incoming = 0, alarm = 0;
        for (int c : them) {
            if (tile[c].seen != t)
                continue;
            contact = std::max(contact, unit((14 - base[c]) / 9.f));
            if (pop(c) >= 3)
                incoming = std::max(incoming, unit((15 - base[c]) / 9.f) * unit((pop(c) - 2) / 16.f));
            // Visibility is symmetric. Once exposed, a stationary general
            // remains known even if that part of the map goes dark again.
            around(c, 1, [&](int v) {
                if (v == home)
                    f.exposed = true;
                if (own(v) && v != home)
                    alarm = std::max(alarm, unit((pop(v) - 4) / 25.f));
            });
        }
        if (hiddenStack >= 0)
            incoming = std::max(incoming, .7f * unit((15 - base[hiddenStack]) / 9.f));
        f.now = {rival.expansion, contact, incoming, alarm, unit(f.cost / 40.f), t, f.gains, f.hits};
        // Every third frame contributes one sample. The true outcome is the
        // change in cumulative counts, so the current tick never labels itself.
        int index = (t / 3) % int(f.past.size());
        if (t % 3 == 0) {
            auto &mature = f.past[(index + int(f.past.size()) - 4) % int(f.past.size())];
            if (mature.tick == t - 12) {
                mature.gains = f.gains - mature.gains;
                mature.hits = f.hits - mature.hits;
                ++f.sample;
            }
            f.past[index] = f.now;
        }
        static_cast<Outlook &>(f) = anticipate(f.now);
        Context challenge = f.now;
        challenge.alarm = 1;
        f.challenge = anticipate(challenge);
    }

    // Price the opportunity given up by servicing a neutral garrison. The
    // opponent can continue raiding, turn back to guard, or race our general.
    struct Response {
        float race, raid, guard;
    };
    Response response(const Outlook &prediction) const {
        float race = .08f + .53f * prediction.breach12 + .19f * forecast.now.push + .15f * motives[0] +
                     .1f * forecast.exposed;
        float raid = .10f + .74f * prediction.gains12 / 12;
        float guard = .16f + .6f * (1 - prediction.gains12 / 12) + .24f * forecast.now.alarm;
        float sum = race + raid + guard;
        return {race / sum, raid / sum, guard / sum};
    }
    struct Campaign {
        float opportunity = 0, danger = 0;
        int reviewed = -1;
    } campaign;
    void assess() {
        campaign = {};
        if (players != 2 || t < 150 || focus < 0 || !own(home))
            return;
        auto &f = forecast;
        campaign.reviewed = t;
        // Enemy field troops beyond relief range cannot defend the goal.
        // Price both continuation and redirection after they see our stack.
        int remote = 0;
        for (int c : them)
            if (tile[c].seen == t && fromGoal[c] > 12)
                remote += std::max(0, pop(c) - 1);
        int ready = std::max(0, pressure - remote);
        float mobile = float(o->total_army[me] - o->total_land[me]);
        float lead = mobile - ready;
        float reach = 0;
        for (int s : units) {
            if (threat[s] >= pop(s))
                continue;
            float surplus = pop(s) - 1.65f * fromGoal[s] - .26f * ready;
            reach = std::max(reach, unit((surplus + 10) / 32.f));
        }
        auto reply = response(f.challenge);
        float diversion = f.gains12 - f.challenge.gains12;
        float exposed = std::max(0.f, f.cost - .5f * std::min(front[focus], 25));
        float raid = 11 + 12 * reach + .32f * lead + 2 * diversion;
        float guard = 4 + 8 * reach + .23f * lead + diversion;
        float race = -12 + 23 * reach - 16 * f.breach12;
        float value = reply.race * race + reply.raid * raid + reply.guard * guard;
        value += .55f * exposed + std::min(8.f, .21f * std::max(0, econ.army));
        // Information earned on a march retains value even if the attack
        // does not immediately finish. A long unseen approach is slower.
        if (kings.empty())
            value += 9 + 6 * vision[focus] - .45f * std::min(20, front[focus]);
        campaign.opportunity = value;
        campaign.danger = f.breach12 * unit((pressure - pop(home)) / 40.f);
        // A suspended purchase also blocks banking and reinforcements.
        if (!purchase.moves.empty() && !allowCity(purchase.goal))
            purchase = {};
        if (!orders.empty() && tile[target].kind == 1 && tile[target].side < 0 && !allowCity(target))
            orders.clear();
    }
    bool allowCity(int c) const {
        // Preserve the short window after they pay a neutral garrison.
        // Before either side invests, a lead over the next two payouts
        // is often worth defending. Re-evaluate only unstarted projects.
        if (players == 2 && purchase.moves.empty()) {
            bool strike = t - econ.spending < 32 && econ.army > 10;
            bool ahead = !econ.enemyCities && econ.army + 2 * incomeLead() > 0;
            if (strike || ahead)
                return false;
        }
        if (players != 2 || campaign.reviewed != t)
            return true;
        // Start with two cycles of production. Expect a longer match
        // after several waves with similar territory. Avoid redirecting
        // a supply column unnecessarily when it is already under way.
        float parity = unit((18 - std::abs(int(ours.size()) - rival.land)) / 14.f);
        float horizon = unit((t - 150) / 65.f) * (12.f + 32.f * parity);
        float value =
            50.f + horizon - defense[c] - 1.5f * front[c] + .32f * std::clamp(-incomeLead(), -30, 55);
        value += std::min(18.f, (t - 150) / 10.f);
        if ((!purchase.moves.empty() && purchase.goal == c) || (!orders.empty() && target == c))
            value += 10;
        if (enemy[c] < 6)
            value -= (6 - enemy[c]) * 2;
        return value >= campaign.opportunity + 14 * campaign.danger;
    }

    bool initiative() const {
        // Commit the second wave early when they are likely to keep
        // expanding and have not yet seen our general. Fresh evidence of
        // an incursion invalidates this reason to advance the schedule.
        if (t >= 100 && t < 150 && forecast.sample > 0 && forecast.gains12 > 5.f && !forecast.exposed &&
            forecast.breach12 < .22f)
            return true;
        if (t < 100 || t >= 175 || pace.guarded)
            return false;
        if (t >= 150)
            return pace.rate > .69f;
        return t >= 106 && !pace.preparing;
    }
    // Number of cheap border moves to allow before launching a column.
    // Wait two observations before reacting to a possible early rush.
    int expansionBudget() const {
        if (t < 100) {
            if (t < 55)
                return t >= 52 && pace.growth == 0 ? 2 : 5;
            return pace.opening < 3 ? 5 : 18;
        }
        if (initiative())
            return 0;
        if (expectRush())
            return 12;
        if (t < 150)
            return pace.rate > .54f ? 15 : 3;
        return pace.rate > .52f ? 12 : 0;
    }
    bool canLaunch(int goal) const {
        if (players != 2)
            return tile[goal].kind == 2 || t >= 100;
        int phase = t % 50;
        if (t < 100)
            return t >= 50 + expansionBudget() && t <= 60 + expansionBudget() && t <= 74;
        if (initiative())
            return true;
        if (t - econ.spending < 20)
            return true;
        if (t < 150 && kings.empty() && vision[goal] < .4f && econ.army < 10)
            return false;
        if (phase < expansionBudget() && !pace.preparing)
            return false;
        return phase < 31 || econ.army > 20 || !kings.empty();
    }

    void strategy() {
        if (players == 2 && !orders.empty() && t % 50 >= 36 && prep > 0 && prep + 2 >= 50 - t % 50 &&
            tile[target].kind != 1)
            orders.clear();
        if (!orders.empty() && ((t % 50 == 0 && prep > 6) || (t > entered + 5 && quality < 1.6f)))
            orders.clear();
        if (!orders.empty() && (own(target) ||
                                (tile[target].kind == 0 && (tile[target].seen >= 0 || !kings.empty() ||
                                                            (focus >= 0 && md(target, focus) > 5))) ||
                                !valid(orders.front())))
            orders.clear();
        if (orders.empty()) {
            quality = 0;
            if (focus >= 0) {
                bool known = tile[focus].kind == 2;
                if (!expectRush() && canLaunch(focus)) {
                    float value = 640.f;
                    if (live > 2) {
                        value = known ? 590.f : 120.f;
                        if (known)
                            value *= std::clamp((o->total_army[me] + 10.f) /
                                                    (o->total_army[tile[focus].side] + 10.f),
                                                .3f, 1.8f);
                    } else if (!known)
                        value = 280.f;
                    plan(focus, value);
                }
            }
            std::vector<int> options;
            // A neutral city's extra income takes about twice its garrison in
            // ticks to pay back. In a duel, avoid giving up an imminent finish
            // or spending the force needed to match the opponent's mobile army.
            auto mobile = o->total_army[me] - o->total_land[me];
            for (int c : towns) {
                if (front[c] > 8 || (!hostile(c) && !allowCity(c)))
                    continue;
                if (players == 2 && !hostile(c) &&
                    (base[c] > 10 || (frontRunner.deficit > 0 && frontRunner.steps < 10) || enemy[c] < 5 ||
                     mobile < defense[c] + std::max(16.f, pressure * .63f) ||
                     econ.army < (econ.enemyCities > econ.cities ? -25 : 8)))
                    continue;
                options.push_back(c);
            }
            auto score = [&](int c) {
                return (hostile(c) ? 100.f : 0.f) - defense[c] - 3 * front[c] - base[c] * .5f;
            };
            std::sort(options.begin(), options.end(), [&](int a, int b) { return score(a) > score(b); });
            for (int j = 0; j < std::min(4, int(options.size())); ++j) {
                int c = options[j];
                if (hostile(c))
                    plan(c, live > 2 ? 120.f : (players == 2 ? 750.f : 185.f));
                else if (live <= 2 && (players == 2 ? t >= 150 && t % 50 < 26 : t >= 130))
                    plan(c, players == 2 ? 570.f : 40.f);
                else if (live > 2 && t >= 100 && base[c] <= 10 && enemy[c] > 2 && enemy[home] > 2) {
                    float money = float(mobile) - defense[c];
                    if (money > 8)
                        plan(c, 225.f * std::clamp(money / 25.f, .6f, 1.4f));
                }
            }
        }
        if (!orders.empty()) {
            auto m = orders.front();
            if (valid(m) && !(players == 2 && m.b == last.a && m.a == last.b && own(m.b)) &&
                (own(m.b) || pop(m.a) > defense[m.b] + 1)) {
                float val = quality * (1 + std::min(1.f, .08f * (t - entered)));
                if (live == 2 && t >= 100 && val > .7f)
                    val = std::max(val, 3.f);
                if (players == 2 && tile[target].kind == 1 && hostile(target))
                    val = 250.f;
                else if (players == 2 && t < 88)
                    val = 80.f;
                choice.offer(m, val);
            } else
                orders.clear();
        }
    }
    void raid() {
        if (striker < 0 || focus < 0 || (t >= 50 && t < dispatch() && kings.empty()))
            return;
        for (int s : units) {
            int d = fromGoal[s];
            if (pop(s) < (players == 2 ? 13 : 14) || d > 18 || pop(s) < 2 * d + (players == 2 ? 5 : 6))
                continue;
            if (d > 6 &&
                pop(s) < std::min(80.f, players == 2 ? pressure * (.32f + .30f * rival.concentration) + 7
                                                     : pressure * .55f + 8))
                continue;
            if (base[s] < 6 && d > 8)
                continue;
            if (kings.empty())
                routesTo(focus);
            for (int v : adj[s])
                if (open(v) && fromGoal[v] < d) {
                    if (!own(v) && pop(s) <= defense[v] + 1)
                        continue;
                    float val = 30.f + .05f * pop(s) + 1.2f * hostile(v) + 8 * vision[v] - .7f * d -
                                .35f * std::min(60, threat[v]);
                    if (own(v))
                        val += .17f * std::min(25, pop(v));
                    if (kings.empty())
                        val += 7.f * coverageOnRoute(s, focus, v);
                    if (v == last.a && s == last.b)
                        val -= players == 2 ? (own(v) ? 18 : 3) : 2;
                    if (!reversed || s != last.b || v != last.a || !own(v))
                        choice.offer({s, v}, val);
                }
        }
    }
    // Spare moves can collect income before the next land bonus if the
    // current column cannot arrive in time even with no interruptions.
    bool canDivert(int remaining) const {
        if (players != 2)
            return remaining <= 13 && (orders.empty() || prep >= remaining + 3);
        if (remaining > 14)
            return false;
        if (orders.empty())
            return true;
        if (prep <= 0 || prep > int(orders.size()))
            return false;
        // The queue contains both assembly and travel to the committed
        // target. The current search focus may already be somewhere else.
        return int(orders.size()) >= remaining + 7;
    }
    void harvest() {
        if (t < 95 || (choice.value > 28 && choice.move.a >= 0 && fromGoal[choice.move.a] <= 8))
            return;
        int remaining = 50 - t % 50;
        bool divert = canDivert(remaining);
        int slack = players == 2 ? (rival.expansion > .6f ? 3 : 6) : 4;
        int margin = pop(home);
        for (int e : them)
            if (tile[e].seen == t && base[e] <= 10)
                margin = std::min(margin, pop(home) + base[e] * 2 - pop(e));
        if (margin < 0)
            return;
        for (int s : units)
            if (s != home && pop(s) > 1 && threat[s] < pop(s)) {
                for (int v : adj[s]) {
                    if (!open(v) || own(v) || pop(s) <= defense[v] + 1)
                        continue;
                    int available = pop(s) - 1 - defense[v];
                    if (remaining > 1 && threat[v] >= available + 1)
                        continue;
                    bool steal = hostile(v);
                    float reward = steal ? 2.45f : 1.f;
                    if (tile[v].kind == 1)
                        reward += 16;
                    if (focus >= 0)
                        reward += .11f * (fromGoal[s] - fromGoal[v]);
                    reward += 2.f * vision[v];
                    if (steal && pop(s) >= 3 && pop(s) < 23 && (prep > slack || orders.empty()))
                        choice.offer({s, v}, 17 + reward);
                    if (divert) {
                        if (pop(s) > 6 && !steal)
                            continue;
                        choice.offer({s, v}, 14 + reward);
                    }
                }
            }
    }
    // Search only the neighbourhood that can change a two-tick capture.
    // The local board is rolled back after each pair of simultaneous orders.
    struct Square {
        int side, force;
    };
    Grid<Square> local;
    int side(int c) const { return c < 0 ? -1 : local[c].side; }
    int strength(int c) const { return local[c].force; }
    bool first(Move a, Move b, int offset = 0, int general = -1) const {
        if (b.a < 0)
            return true;
        if (a.a < 0)
            return false;
        if (a.b == b.a && b.b != a.a)
            return true;
        if (b.b == a.a && a.b != b.a)
            return false;
        bool f = side(a.a) == side(a.b), g = side(b.a) == side(b.b);
        if (f != g)
            return f;
        bool x = tile[a.b].kind == 2 || a.b == general, y = tile[b.b].kind == 2 || b.b == general;
        if (x != y)
            return !x;
        if (strength(a.a) != strength(b.a))
            return strength(a.a) > strength(b.a);
        return ((t + offset) % 2) ? side(a.a) > side(b.a) : side(a.a) < side(b.a);
    }
    void apply(Move a, int p) {
        if (a.a < 0 || side(a.a) != p || strength(a.a) < 2)
            return;
        int sent = a.half ? strength(a.a) / 2 : strength(a.a) - 1;
        local[a.a].force -= sent;
        Square &to = local[a.b];
        if (to.side == p)
            to.force += sent;
        else if (to.force >= sent)
            to.force -= sent;
        else
            to = {p, sent - to.force};
    }
    int nextPower(int c) const { return strength(c) + (side(c) >= 0 ? growth(c, 1) : 0); }
    // A defender can reinforce the general, or strike the source before
    // it leaves. Against multiple approaches, one order must cover all.
    int cover(int king, int p) const {
        if (side(king) != p)
            return -100000000;
        int largest = 0, second = 0, source = -1, reinforce = 0;
        for (int v : adj[king])
            if (side(v) >= 0) {
                int sent = nextPower(v) - 1;
                if (side(v) == p)
                    reinforce = std::max(reinforce, sent);
                else if (sent > largest) {
                    second = largest;
                    largest = sent;
                    source = v;
                } else
                    second = std::max(second, sent);
            }
        int hit = 0;
        if (source >= 0)
            for (int v : adj[source])
                if (v != king && side(v) == p)
                    hit = std::max(hit, nextPower(v) - 1);
        return nextPower(king) - std::min(largest - reinforce, std::max(second, largest - hit));
    }
    int margin(int king, int p, Move a, Move b) {
        int x = a.a < 0 ? king : a.a, y = a.a < 0 ? king : a.b, u = b.a < 0 ? king : b.a,
            v = b.a < 0 ? king : b.b;
        Square X = local[x], Y = local[y], U = local[u], V = local[v];
        if (first(a, b)) {
            apply(a, X.side);
            apply(b, U.side);
        } else {
            apply(b, U.side);
            apply(a, X.side);
        }
        int value = cover(king, p);
        local[x] = X;
        local[y] = Y;
        local[u] = U;
        local[v] = V;
        return value;
    }
    // Before sending a column into contact, compare simultaneous orders for
    // both sides. A strike on the source can cancel even a retreat. A merge
    // into the threatened stack can resolve before a hostile arrival.
    Move duel(Move current) {
        if (players != 2 || t < 55 || !valid(current) || current.a == home || base[current.a] <= 2 ||
            tile[current.b].kind != 0)
            return current;
        const int a = current.a, b = current.b;
        // Do not disturb a safe transit or a committed interception.
        const int landing = pop(a) - 1 + (own(b) ? pop(b) : -defense[b]);
        if (pop(a) < 6 || choice.value >= 5000 ||
            (threat[a] < pop(a) - 1 && (threat[b] < 5 || threat[b] < landing - 1)))
            return current;
        int e = -1;
        auto visibleEnemy = [&](int v) { return hostile(v) && tile[v].seen == t; };
        around(a, 2, [&](int c) {
            if (visibleEnemy(c) && md(a, c) <= 2 && pop(c) >= 5 && base[c] > 2 &&
                (e < 0 || pop(c) - 4 * md(c, a) > pop(e) - 4 * md(e, a)))
                e = c;
        });
        if (e < 0 || (!kings.empty() && fromGoal[a] <= 4))
            return current;

        // Only these two stacks and directly connected supports may issue
        // orders. Ordinary tiles out of sight can defend but cannot initiate.
        std::vector<Move> moves{current}, replies(1);
        auto add = [&](int s, int v, bool us) {
            if (!open(v) || s == home || tile[v].kind == 2 || (us && s == a && v == b))
                return;
            if (us && !own(v) && !hostile(v) && pop(s) <= defense[v] + 1)
                return;
            (us ? moves : replies).push_back({s, v});
        };
        for (int c : adj[a]) {
            add(a, c, true);
            if (own(c) && pop(c) >= 2)
                add(c, a, true);
            if (visibleEnemy(c) && c != e && pop(c) >= 3)
                add(c, a, false);
        }
        for (int c : adj[e]) {
            add(e, c, false);
            if (visibleEnemy(c) && pop(c) >= 3)
                add(c, e, false);
            if (own(c) && c != a && pop(c) >= 3)
                add(c, e, true);
        }
        // Every possible endpoint and its neighbours lie in this diamond.
        // Include next tick's growth when testing which side can pin a stack.
        around(a, 4, [&](int c) { local[c] = {tile[c].side, defense[c]}; });
        const float pulse = (t + 1) % 50 == 0 ? 2.f : 1.f;
        auto value = [&](int c) {
            int p = side(c);
            if (p < 0)
                return 0.f;
            bool us = p == me;
            int force = nextPower(c);
            int d = us ? fromGoal[c] : base[c];
            float reach = (us ? (kings.empty() ? 3.f : 6.f) : 4.f) / (3 + d);
            float score = pulse + (tile[c].kind == 1 ? 12.f : 0.f) + std::min(force, 90) * reach;
            if (force > 2) {
                int hit = 0;
                for (int v : adj[c])
                    if (side(v) >= 0 && side(v) != p && tile[v].seen == t)
                        hit = std::max(hit, nextPower(v) - 1);
                // Only count the positional cost of being pinned. The
                // exchange itself removes an equal army from both sides.
                if (hit >= force - 1)
                    score -= std::min(force, 42) * (us ? .39f : .13f);
                score += std::min(16, force - 2) * .23f;
            }
            return us ? score : -score;
        };
        auto evaluate = [&](Move m, Move reply) {
            // The score must cover the same region for every matrix entry.
            // Compare the shared actors plus the change on other moved tiles.
            int x = reply.a < 0 ? e : reply.a, y = reply.a < 0 ? e : reply.b;
            std::array<int, 6> cells = {a, e, m.a, m.b, x, y};
            int count = 2;
            for (int i = 2; i < 6; ++i)
                if (std::find(cells.begin(), cells.begin() + count, cells[i]) == cells.begin() + count)
                    cells[count++] = cells[i];
            Square old[6];
            float score = 0.f;
            for (int i = 0; i < count; ++i) {
                old[i] = local[cells[i]];
                score -= value(cells[i]);
            }
            if (first(m, reply)) {
                apply(m, me);
                apply(reply, 1 - me);
            } else {
                apply(reply, 1 - me);
                apply(m, me);
            }
            for (int i = 0; i < count; ++i)
                score += value(cells[i]);
            if (reply.b == m.a && (side(m.a) != me || strength(m.a) <= 0))
                score -= std::min(15.f, .55f * pop(m.a));
            if (side(m.b) == me && !own(m.b))
                score += 6.f * vision[m.b];
            for (int i = 0; i < count; ++i)
                local[cells[i]] = old[i];
            return score;
        };
        std::vector<float> prior;
        prior.reserve(replies.size());
        for (auto reply : replies)
            prior.push_back(plausibility(reply));
        Move result = current;
        float best = -1e9f;
        for (auto m : moves) {
            float worst = 1e9f, total = 0, weight = 0;
            for (size_t j = 0; j < replies.size(); ++j) {
                float score = evaluate(m, replies[j]);
                worst = std::min(worst, score);
                total += score * prior[j];
                weight += prior[j];
            }
            // Hedge against the best reply and retain the longer plan when
            // the local orders are close. Avoid repeating a cancelled march.
            float score = .58f * worst + .42f * total / weight;
            if (m.a == a && m.b == b)
                score += 2.f;
            else if (m.b == last.a && m.a == last.b && own(m.b))
                score -= 4.f;
            if (score > best) {
                best = score;
                result = m;
            }
        }
        return result;
    }

    Move tactics(Move current) {
        bool dangerNow = false;
        for (int e : them)
            if (tile[e].seen == t && base[e] <= 2 && pop(e) >= 2)
                dangerNow = true;
        if (!dangerNow)
            return current;
        std::vector<Move> replies(1), answers(1);
        auto load = [&](int c) { local[c] = {tile[c].side, defense[c]}; };
        around(home, 3, [&](int c) {
            load(c);
            if (base[c] > 2 || pop(c) < 2 || tile[c].seen != t || tile[c].side < 0)
                return;
            // Hitting the source resolves before it can leave. Even a
            // single unit from three steps away may save the general.
            if (base[c] == 2 && hostile(c))
                for (int s : adj[c])
                    if (own(s) && pop(s) >= 2)
                        answers.push_back({s, c});
            for (int v : adj[c])
                if (open(v) && base[v] <= 1) {
                    if (own(c))
                        answers.push_back({c, v});
                    else
                        replies.push_back({c, v});
                }
        });
        if (current.a >= 0) {
            load(current.a);
            load(current.b);
        }
        auto floor = [&](Move m) {
            int result = 100000000;
            for (auto reply : replies) {
                result = std::min(result, margin(home, me, m, reply));
                if (result <= -100000000)
                    break;
            }
            return result;
        };
        int score = floor(current);
        if (score >= 0)
            return current;
        if (current.a == home && pop(home) > 2)
            answers.push_back({current.a, current.b, true});
        for (auto m : answers) {
            int safe = floor(m);
            if (safe > score) {
                score = safe;
                current = m;
            }
        }
        return current;
    }
    // Search for a route that pays before the next land dividend. A beam
    // shares one budget across all sources. Rate the whole prefix, including
    // the cost of friendly merges and the value of taking enemy land.
    static constexpr int sweepHorizon = 15;
    struct Chain {
        int route[sweepHorizon + 1], power;
        float gain, score;
    };
    void sweep() {
        int remaining = 50 - t % 50;
        if (players != 2 || t < 80 || focus < 0 || remaining > sweepHorizon || choice.value >= 5000)
            return;
        // Allow a short promising probe to finish before diverting for land.
        if (kings.empty() && choice.move.a >= 0 && fromGoal[choice.move.a] < 12 && choice.value > 21 &&
            t < 145)
            return;
        // Don't interrupt a collection that can still finish its mission in time.
        if (!orders.empty() && prep > 0 && int(orders.size()) < remaining)
            return;
        static constexpr int width = 82;
        Chain beam[width]{}, expanded[4 * width]{};
        auto better = [](const Chain &a, const Chain &b) { return a.score > b.score; };
        int count = 0;
        float best = 0;
        Move take;
        for (int d = 1; d <= remaining; ++d) {
            int next = 0;
            for (int j = 0; j < (d == 1 ? int(units.size()) : count); ++j) {
                Chain empty{};
                if (d == 1) {
                    empty.route[0] = units[j];
                    empty.power = pop(units[j]);
                }
                auto &cur = d == 1 ? empty : beam[j];
                int s = cur.route[0], c = cur.route[d - 1];
                if (d == 1 && (threat[s] >= pop(s) || (s == home && (pop(s) < 7 || enemy[s] < 6))))
                    continue;
                for (int v : adj[c]) {
                    if (!open(v) || std::find(cur.route, cur.route + d, v) != cur.route + d ||
                        (d == 1 && v == last.a && s == last.b))
                        continue;
                    bool ally = own(v), foe = hostile(v);
                    int force = cur.power - 1 + (ally ? defense[v] : -defense[v]);
                    if (force < 1)
                        continue;
                    if (d == 1 && threat[v] >= force && remaining > 1)
                        continue;
                    float reward = ally ? 0 : foe ? 2.75f : 1;
                    if (!ally && !foe && defense[v] > 0)
                        reward -= defense[v];
                    if (foe && tile[v].kind == 1)
                        reward += 15;
                    if (foe && tile[v].kind == 2)
                        reward += 200;
                    // Reward proximity to likely starts. The larger early
                    // information bonus is paid only once per hypothesis.
                    if (vision[v] > 0) {
                        reward += 3 * vision[v];
                        if (t < 200)
                            reward += 18 * newlyVisible(cur.route, d, v);
                    }
                    if (d < 5 && threat[v] >= force)
                        reward -= 1.f;
                    float gain = cur.gain + reward;
                    float merit = gain + .095f * (fromGoal[s] - fromGoal[v]) + .006f * std::min(22, force);
                    float rate = merit / (d + 1.1f);
                    if (rate > best && !ally) {
                        best = rate;
                        take = {s, d == 1 ? v : cur.route[1]};
                    }
                    if (force == 1 || d == remaining)
                        continue;
                    float rank = merit + .09f * std::min(force, 15);
                    // Only the first layer has unbounded source count.
                    if (next == 4 * width) {
                        std::nth_element(expanded, expanded + width, expanded + next, better);
                        next = width;
                    }
                    expanded[next] = cur;
                    auto &b = expanded[next++];
                    b.route[d] = v;
                    b.power = force;
                    b.gain = gain;
                    b.score = rank;
                }
            }
            if (next == 0)
                break;
            if (next > width)
                std::nth_element(expanded, expanded + width, expanded + next, better);
            count = std::min(width, next);
            std::copy(expanded, expanded + count, beam);
        }
        if (take.a < 0)
            return;
        choice.offer(take, (kings.empty() ? 115.f : 31.f) * best);
    }
    // A land lead can mask their concentrated army. A slow expansion
    // immediately following the second dividend is a cue to regroup.
    bool expectRush() const {
        return players == 2 && t >= 110 && t < 150 && pace.observedPulse && pace.growth <= 5 &&
               t - econ.spending > 20 && t - econ.firstInvestment >= 23 &&
               int(ours.size()) >= rival.land + 5 && econ.army >= -8;
    }
    void coverWave() {
        if (!expectRush() || choice.value >= 5000 || (frontRunner.deficit > 0 && frontRunner.steps < 6) ||
            pressure < 20 || (striker >= 0 && fromGoal[striker] < 6 && pop(striker) > 18))
            return;
        if (t >= 132)
            return;
        int goal = int(pressure * 0.78f);
        if (pop(home) >= goal)
            return;
        int count = gather(home, std::min(24, 132 - t));
        auto &row = dp[home];
        int k = row.cap;
        int need = std::min(goal, row.value[k]);
        if (need <= pop(home))
            return;
        while (k > 0 && row.value[k - 1] >= need)
            --k;
        std::vector<Move> support;
        unpack(home, count, k, support);
        for (auto m : support) {
            if (valid(m) && !(m.a == last.b && m.b == last.a)) {
                choice.offer(m, 8170);
                return;
            }
        }
    }
    // When ahead on income, protect a larger reserve from turn 150 on.
    void bank() {
        constexpr int until = 30;
        constexpr float fraction = .92f;
        if (players != 2 || t < 150 || t < reserveAfter || t % 50 >= until || choice.value > 8000 ||
            pressure < 66 || incomeLead() <= 0 || !own(home) || pop(home) > fraction * pressure ||
            (striker >= 0 && pop(striker) > .6f * pressure && striker != home))
            return;
        int budget = std::min(24, until - t % 50);
        int count = gather(home, budget);
        int k = dp[home].cap;
        if (dp[home].value[k] < pop(home) + 1)
            return;
        int need = std::min(dp[home].value[k], int(fraction * pressure));
        while (k > 0 && dp[home].value[k - 1] >= need)
            --k;
        std::vector<Move> todo;
        unpack(home, count, k, todo);
        banking = todo;
        for (auto m : todo)
            if (valid(m) && !(m.a == last.b && m.b == last.a)) {
                choice.offer(m, 7200);
                return;
            }
    }
    // A probe may divert a stack only when the immediate front is safe.
    void scout() {
        if (!kings.empty() || focus < 0 || t < 55 || danger >= 0)
            return;
        for (int c : units) {
            if (bestProbe[c] <= .006f || c == home || pop(c) < 5 || threat[c] >= pop(c))
                continue;
            int v = probeNext[c];
            float score = (t < 100 ? 180.f : 430.f) * bestProbe[c];
            if (t < 100 || (pop(c) >= 13 && fromGoal[c] < 13 && (prep <= 1 || c == choice.move.a)))
                choice.offer({c, v}, score);
        }
    }
    // Track a moving incursion for at most four more steps. Use the learned
    // branch preference to identify an interception point. Spending an
    // order on a flank makes sense only when it can stop the whole stack.
    bool cutOffColumn() {
        int e = frontRunner.origin;
        if (choice.value > 23500 || e < 0 || frontRunner.steps < 3 || frontRunner.steps > 14 || pop(e) < 11 ||
            !frontRunner.closing || (rival.breach != e && rival.advance < .42f))
            return false;
        if (striker >= 0 && fromGoal[striker] < 5 && pop(striker) > 18 && base[e] > fromGoal[striker])
            return false;
        float best = 1.6f;
        Move take;
        int c = e, power = pop(c);
        float prob = 1;
        for (int i = 0; i < std::min(5, frontRunner.steps - 1); ++i) {
            for (int u : adj[c]) {
                if (!own(u) || (u == home && pop(u) < power + 3))
                    continue;
                int count = gather(u, i);
                const auto &r = dp[u];
                for (int k = 0; k <= r.cap; ++k) {
                    if (k > 0 && r.hasHome[k])
                        continue;
                    // The defender on the predicted path already contributes
                    // to attrition. Do not rely on collecting its army twice.
                    int have = k == 0 ? pop(u) - 1 : r.value[k];
                    int extra = have - (own(c) ? pop(c) : 0);
                    if (extra <= power || (k == 0 && i > 0 && !own(c)))
                        continue;
                    float score = prob * (power + 10) / (k + 1.f + .35f * i);
                    if (score <= best)
                        continue;
                    std::vector<Move> todo;
                    unpack(u, count, k, todo);
                    if (k && todo.empty())
                        continue;
                    Move m = k ? todo.front() : Move{u, c};
                    if (!valid(m) || (m.b == last.a && last.b == m.a) || m.a == c)
                        continue;
                    best = score;
                    take = m;
                }
            }
            int next = likelyStep(c);
            if (next < 0 || next == home)
                break;
            int ways = 0;
            for (int v : adj[c])
                if (open(v) && base[v] < base[c])
                    ++ways;
            if (ways > 1)
                prob *= .69f;
            c = next;
            power += hostile(c) ? defense[c] - 1 : -1 - defense[c];
            if (power < 5)
                break;
        }
        if (take.a < 0)
            return false;
        choice = {take, 22900};
        return true;
    }

    // Before the next land payment, trade an optional transfer for a
    // frontier tile that will still be ours when the new troops arrive.
    void dividend() {
        int left = 50 - t % 50;
        if (!standoff() || left > 6 || choice.value >= 7400 || frontRunner.deficit > 0 ||
            danger >= 0 || !purchase.moves.empty() ||
            (striker >= 0 && fromGoal[striker] < 6 && pop(striker) > 18))
            return;
        auto m = choice.move;
        if (valid(m) && (tile[m.b].kind || hostile(m.b)))
            return;
        ++waveId;
        Move take;
        float best = valid(m) && !own(m.b) ? 1.65f : left > 2 ? 1.35f : .85f;
        for (int s : units) {
            if (pop(s) > 13 || tile[s].kind || base[s] <= 2 || threat[s] >= pop(s))
                continue;
            for (int v : adj[s]) {
                if (!open(v) || own(v) || tile[v].kind)
                    continue;
                int after = pop(s) - 1 - defense[v];
                if (after <= 0 || threat[v] > after || (left > 1 && replyPower(v) >= after))
                    continue;
                int outlets = 0;
                for (int u : adj[v])
                    if (open(u) && !own(u) && !tile[u].kind && after > defense[u])
                        ++outlets;
                float gain = (hostile(v) ? 2.f : 1.f) + .1f * outlets - .025f * (pop(s) - 2);
                if (gain > best) {
                    best = gain;
                    take = {s, v};
                }
            }
        }
        if (take.a >= 0)
            choice = {take, 7380};
    }

    // Moving onto an enemy source resolves before that unit can withdraw.
    // Hunt raiders and contested junctions, leaving low-value border guards
    // alone. A close race to the general still takes priority.
    void pinRaider() {
        // Keep a viable strike moving. A small border skirmish should
        // not interrupt the next order of the same delivered column.
        if ((t >= 250 && frontRunner.deficit > 0 && choice.value >= 21000) ||
            (continuingStrike && choice.value >= 30000))
            return;
        if ((frontRunner.deficit > 0 && frontRunner.steps < 6) ||
            (choice.value > 25000 && (choice.move.a < 0 || fromGoal[choice.move.a] <= 4)))
            return;
        float best = 0;
        Move take;
        for (int c : them) {
            if (tile[c].seen != t || tile[c].kind == 2)
                continue;
            bool contested = rival.breach == c || threat[c] >= 3;
            if (tile[c].kind != 1 && pop(c) < (contested ? 2 : 5))
                continue;
            for (int v : adj[c]) {
                if (!own(v) || pop(v) <= pop(c) + 1)
                    continue;
                float gain = std::min(80, pop(c) - 1) - std::min(pop(v), 200) * .025f;
                gain += 30 + std::min(20, pop(v) - pop(c) - 1) * .35f;
                if (tile[c].kind == 1)
                    gain += 150;
                if (v == home)
                    gain -= 10;
                if (v == last.b && c == last.a)
                    gain -= 2;
                if (base[c] < 8)
                    gain += 10;
                if (gain > best) {
                    best = gain;
                    take = {v, c};
                }
            }
        }
        if (take.a >= 0)
            choice = {take, 7640};
    }

    // Invest spare mobile army in a rear city during the early part of a
    // growth cycle. Re-evaluate the shortest viable supply tree every tick.
    // Leaving the general or the city exposed disqualifies a supply tree.
    void secureCity() {
        if (choice.value > 7600 || frontRunner.deficit > 0 || !own(home) || !pressure || t % 50 >= 29)
            return;
        const int mobile = int(o->total_army[me] - o->total_land[me]);
        if (mobile < 56 || rival.advance > .35f || (danger >= 0 && base[danger] < 10))
            return;
        std::vector<int> options;
        for (int c : towns)
            if (!hostile(c) && allowCity(c) && front[c] == 1 && enemy[c] >= 4 && defense[c] <= 62 &&
                mobile - defense[c] >= .65f * pressure)
                options.push_back(c);
        auto rank = [&](int c) { return defense[c] + .6f * base[c] - .8f * std::min(16, enemy[c]); };
        std::sort(options.begin(), options.end(), [&](int a, int b) { return rank(a) < rank(b); });
        float best = 1e8f;
        Move take;
        int budget = std::min(15, 30 - t % 50);
        for (int i = 0; i < std::min(4, int(options.size())); ++i) {
            int c = options[i];
            for (int u : adj[c]) {
                if (!own(u) || threat[u] > 2)
                    continue;
                int count = gather(u, budget);
                const auto &r = dp[u];
                for (int k = 0; k <= r.cap; ++k) {
                    int force = r.value[k] + (r.hasHome[k] ? growth(home, k - layer[home]) : 0);
                    if (force <= defense[c] || enemy[c] < std::min(6, 4 + k / 3))
                        continue;
                    if (r.hasHome[k] && (enemy[home] < 10 || pop(home) > .38f * mobile || enemy[c] < 7))
                        continue;
                    float cost = rank(c) + k * 3.f;
                    if (cost >= best)
                        break;
                    std::vector<Move> todo;
                    unpack(u, count, k, todo);
                    Move m = todo.empty() ? Move{u, c} : todo.front();
                    if (!valid(m) || (m.b == last.a && last.b == m.a))
                        continue;
                    best = cost;
                    take = m;
                    break;
                }
            }
        }
        if (take.a >= 0)
            choice.offer(take, 90.f);
    }

    // Spend cheap, isolated frontier reinforcements before touching central
    // reserves. Prefer a move which leaves scarce expansion exits available.
    // Extra units on a route from the general to the likely front
    // cost no additional orders to mobilise. Rank other sources first.
    // Use augmenting paths to allow a narrow exit to displace a flexible one.
    bool assignBorders() {
        if (players != 2 || t < 50 || t >= 100 || focus < 0 || !kings.empty() || units.size() > 80 ||
            t % 50 >= expansionBudget())
            return false;
        struct Offer {
            int s;
            float key;
        };
        std::vector<Offer> candidates;
        auto moveScore = [&](int c, int v) {
            if (!open(v) || own(v) || pop(c) <= defense[v] + 1 || threat[v] >= pop(c) - defense[v])
                return -1.e6f;
            int exits = 0;
            for (int u : adj[v])
                exits += open(u) && !own(u);
            return .22f * exits + .13f * std::min(base[v], 14) + 0.4f * (fromGoal[c] - fromGoal[v]) +
                   10.0f * vision[v] + (hostile(v) ? 5.f : 0.f);
        };
        for (int s : units) {
            if (s == home || pop(s) > 5 || threat[s] >= pop(s))
                continue;
            float best = -1.e6f;
            for (int v : adj[s]) {
                if (v >= 0)
                    pairing[v] = -1;
                best = std::max(best, moveScore(s, v));
            }
            if (best < 0)
                continue;
            int detour = std::max(0, base[s] + fromGoal[s] - fromGoal[home]);
            float tax = 0.1f * (1.9f / (1 + detour) + 2.f / (1 + base[s]));
            candidates.push_back({s, best - tax - .3f * (pop(s) - 2)});
        }
        std::sort(candidates.begin(), candidates.end(), [](auto a, auto b) { return a.key > b.key; });
        auto matchFree = [&](auto &&self, int c) -> bool {
            auto opts = adj[c];
            std::sort(opts.begin(), opts.end(),
                      [&](int u, int v) { return moveScore(c, u) > moveScore(c, v); });
            for (int v : opts) {
                if (moveScore(c, v) < 0 || visited[v] == search)
                    continue;
                visited[v] = search;
                if (pairing[v] < 0 || self(self, pairing[v])) {
                    pairing[v] = c;
                    return true;
                }
            }
            return false;
        };
        int left = expansionBudget() + 50 - t;
        for (auto entry : candidates) {
            ++search;
            if (matchFree(matchFree, entry.s) && --left == 0)
                break;
        }
        for (auto entry : candidates)
            for (int v : adj[entry.s])
                if (v >= 0 && pairing[v] == entry.s) {
                    choice.offer({entry.s, v}, 151.f);
                    return true;
                }
        return false;
    }
    void expandBorder() {
        if (t % 50 >= expansionBudget() || t - econ.spending < 12 || assignBorders())
            return;
        Move take;
        float best = 0;
        for (int s : units) {
            if (s == home || threat[s] >= pop(s) || pop(s) > 5)
                continue;
            int options = 0;
            for (int v : adj[s])
                options += open(v) && !own(v) && pop(s) > defense[v] + 1;
            for (int v : adj[s]) {
                if (!open(v) || own(v) || pop(s) <= defense[v] + 1 || threat[v] >= pop(s) - defense[v])
                    continue;
                int compete = 0, future = 0;
                for (int u : adj[v]) {
                    compete += own(u) && pop(u) > 1 && u != home;
                    future += open(u) && !own(u);
                }
                float val = 5.f + hostile(v) * 4 + .4f * std::min(base[v], 14) - .23f * compete -
                            .16f * options + .2f * future + .07f * (fromGoal[s] - fromGoal[v]) +
                            3.f * vision[v] - .4f * (pop(s) - 2);
                if (val > best) {
                    take = {s, v};
                    best = val;
                }
            }
        }
        if (take.a >= 0)
            choice.offer(take, 140.f + best);
    }

    // Project the arrival of mobile blockers along the next few steps. A
    // flanking stack can take a profitable arc even if the shortest route
    // is sealed. Record a blocker once, at its earliest possible contact.
    void flank() {
        if (players != 2 || t < 74 || focus < 0 || choice.value >= 4900 || striker < 0 || pop(striker) < 7 ||
            frontRunner.deficit > 0 || (choice.move.b >= 0 && tile[choice.move.b].kind == 1))
            return;
        int s = striker;
        if (s == home || threat[s] >= pop(s) || base[s] < 5 || enemy[s] > 3 || fromGoal[s] <= 1)
            return;
        constexpr int H = 9;
        struct Enemy {
            int c, force;
        };
        Enemy risk[8]{};
        int cnt = 0;
        for (int e : them)
            if (pop(e) >= 6 && tile[e].seen == t && md(s, e) <= 10 && cnt < 8 && tile[e].kind != 2)
                risk[cnt++] = {e, pop(e)};
        if (cnt == 0 && t % 50 < 30)
            return;
        // Bound branching on open boards. The path must be simple so
        // neither the territory nor the scouting bonus is counted twice.
        int path[H + 1] = {s}, budget = 560;
        Move take;
        float high = 0.f;
        auto dfs = [&](auto &&go, int d, int left, float gain, int met) -> void {
            if (left < 2 || d >= H || --budget < 0)
                return;
            for (int v : adj[path[d]]) {
                if (!open(v) || std::find(path, path + d + 1, v) != path + d + 1 ||
                    (d == 0 && s == last.b && v == last.a && own(v)))
                    continue;
                int forceAtTile = defense[v];
                for (int j = 0; j < cnt; ++j)
                    if (risk[j].c == v && (met & (1 << j)))
                        forceAtTile = 1;
                int power = left - 1 + (own(v) ? pop(v) : -forceAtTile);
                if (power <= 0)
                    continue;
                int next = met, strongest = 0, blocker = -1;
                for (int j = 0; j < cnt; ++j) {
                    if (met >> j & 1)
                        continue;
                    int r = md(risk[j].c, v);
                    if (r == 0)
                        next |= 1 << j;
                    else if (r <= d + 1 && risk[j].force - r > strongest) {
                        strongest = risk[j].force - r;
                        blocker = j;
                    }
                }
                if (blocker >= 0)
                    next |= 1 << blocker;
                float val = hostile(v) ? 2.4f : own(v) ? -.65f : 1.f;
                if (hostile(v) && tile[v].kind == 1)
                    val += 24;
                if (hostile(v) && tile[v].kind == 2)
                    val += 90;
                if (d == 0 && threat[v] >= power)
                    val -= std::min(16, power);
                if (strongest >= power)
                    val -= .45f * std::min(power, 18);
                val += 2.f * newlyVisible(path, d + 1, v);
                float score = gain + val / (1.f + .08f * d);
                float progress = fromGoal[s] - fromGoal[v];
                float grade = (score + progress * 0.25f + .045f * std::min(40, power)) / (d + 2.7f);
                path[d + 1] = v;
                if (grade > high && !own(v)) {
                    high = grade;
                    take = {s, path[1]};
                }
                if (strongest > 0)
                    power -= strongest;
                if (power > 1 && (t % 50 + d < 49))
                    go(go, d + 1, power, score, next);
            }
        };
        dfs(dfs, 0, pop(s), 0, 0);
        if (take.a >= 0 && high > 1.0f)
            choice.offer(take, 135.f + high);
    }

    // Land bonuses are 50 ticks apart. Cities produce on all 25
    // even ticks of the cycle, including the tick of the land bonus.
    int incomeLead() const { return int(ours.size()) - rival.land + 25 * (econ.cities - econ.enemyCities); }
    // A city signals sustained production. Without one, project the next
    // two payouts before changing a plan that is already pulling ahead.
    bool standoff() const {
        if (t < 250)
            return false;
        int projection = econ.army + 2 * incomeLead();
        return econ.enemyCities > 0 || (projection <= 20 && t >= 300);
    }

    struct Purchase {
        int goal = -1, start = -1;
        std::vector<Move> moves;
    } purchase;
    int purchaseReview = -1;
    // The leaves of a gather tree move first. In particular any transfers
    // into the general are present before its optional half move.
    int project(const std::vector<Move> &moves, int city) const {
        // The schedule is a tree followed by a simple path. Each
        // source leaves once, after receiving all of its inbound moves.
        if (moves.empty() || moves.back().b != city)
            return -1;
        Grid<int> balance;
        for (auto m : moves) {
            balance[m.a] = own(m.a) ? pop(m.a) : -defense[m.a];
            balance[m.b] = own(m.b) ? pop(m.b) : -defense[m.b];
        }
        int delay = 0;
        for (auto m : moves) {
            int amount = balance[m.a] + (own(m.a) ? growth(m.a, delay) : 0);
            if (amount <= 1 || tile[m.b].rock)
                return -1;
            balance[m.b] += m.half ? amount / 2 : amount - 1;
            ++delay;
        }
        return balance[city];
    }
    // Residual force of a visible counterattack near the proposed city.
    int nearbyPressure(int c) const {
        int risk = 0;
        for (int e : them)
            if (tile[e].seen == t && md(c, e) <= 5)
                risk = std::max(risk, pop(e) - md(c, e));
        return risk;
    }
    void fundCity(int c, int budget, float &best, bool borrow) {
        routesTo(c);
        std::vector<int> gates;
        for (int s : ours)
            if (route[s] > 0 && route[s] < INF && route[s] <= front[c] + 1 && !own(link[s]) &&
                threat[s] < pop(s) && !hostile(link[s]))
                gates.push_back(s);
        auto key = [&](int a) { return .5f * base[a] + 2 * route[a] - .23f * std::min(pop(a), 60); };
        std::sort(gates.begin(), gates.end(), [&](int a, int b) { return key(a) < key(b); });
        int risk = nearbyPressure(c);
        float price = defense[c] + .5f * base[c] + 3.f * front[c] - .7f * std::min(16, enemy[c]);
        for (int j = 0; j < std::min(3, int(gates.size())); ++j) {
            int s = gates[j], distance = route[s];
            // Try to keep the garrison available, then price the shortest
            // feasible plan using a split or a full transfer from home.
            for (bool avoid : {true, false}) {
                if (avoid && s == home)
                    continue;
                int size = gather(s, budget, avoid);
                auto &row = dp[s];
                for (int k = 0; k <= row.cap; ++k) {
                    if (standoff() && forecast.breach12 < .42f && econ.cities >= econ.enemyCities &&
                        !repaid(c, k + distance))
                        break;
                    if (price + 1.9f * (k + distance) >= best)
                        break;
                    if (!avoid && !row.hasHome[k])
                        continue;
                    // Multiple cities can contribute production while their
                    // branches wait. Project the actual order of transfers.
                    std::vector<Move> todo;
                    unpack(s, size, k, todo);
                    for (int a = s; a != c; a = link[a])
                        todo.push_back({a, link[a]});
                    if (!valid(todo.front()))
                        continue;
                    for (auto &m : todo)
                        m.half = m.a == home;
                    int margin = project(todo, c);
                    float penalty = row.hasHome[k] ? 3.f : 0.f;
                    if (margin <= risk && row.hasHome[k] && borrow) {
                        for (auto &m : todo)
                            m.half = false;
                        margin = project(todo, c);
                        penalty = enemy[home] < 6 ? 16.f : 7.f;
                    }
                    if (margin <= risk)
                        continue;
                    float score = price + 1.9f * (k + distance) + penalty;
                    if (score < best) {
                        best = score;
                        purchase = {c, t, std::move(todo)};
                    }
                    if (penalty < 7)
                        break;
                }
            }
        }
    }
    // Visible columns and the unseen portion of the mobile army compete
    // for the same orders. Size the reserve for the larger immediate risk.
    int coverForBuild() const {
        int visible = 0, near = 0;
        for (int c : them)
            if (tile[c].seen == t) {
                visible += std::max(0, pop(c) - 1);
                if (base[c] <= 14)
                    near = std::max(near, pop(c) - base[c]);
            }
        if (hiddenStack >= 0 && base[hiddenStack] <= 14)
            near = std::max(near, hiddenPower - base[hiddenStack]);
        float alert = unit(.36f + .30f * rival.concentration + .18f * forecast.exposed +
                           .32f * forecast.breach12);
        int hidden = std::max(0, pressure - visible);
        return std::max({near + 5, int(hidden * alert), int(pressure * .40f)});
    }

    // Compare 150 ticks of incremental production with the garrison,
    // foregone border orders and a discount for exposed sites. The city
    // earns production on the capture tick, including a coincident pulse.
    bool repaid(int city, int steps) const {
        int end = t + 150;
        int even = end / 2 - (t + steps - 1) / 2;
        int pulses = end / 50 - (t + steps - 1) / 50;
        int profit = even + pulses - defense[city];
        // Some of the lost border moves would pay on more than one pulse.
        float diversions = steps * (.65f + forecast.gains12 / 12.f);
        float exposed = std::max(0, 7 - enemy[city]) * 3 + forecast.breach12 * 20;
        return profit > diversions + exposed;
    }

    bool invest() {
        if (players != 2 || t < 150 || !own(home))
            return false;
        int available = int(std::clamp<std::int64_t>(o->total_army[me] - o->total_land[me], 0, 1000000));
        bool behind = econ.cities < econ.enemyCities;
        int reserve = int(pressure * (behind ? 0.4f : 0.7f));
        bool longGame = standoff() && forecast.breach12 < .42f;
        if (longGame)
            reserve = coverForBuild();
        // Even a land lead can hide a production deficit. Let the
        // new project displace routine banking, subject to the live
        // defence and capture checks below.
        bool allowed = (longGame && incomeLead() < 45) || behind ||
                       (econ.enemyCities > 0 && incomeLead() < 16 && econ.army > 5);
        auto &line = purchase.moves;
        int c = purchase.goal;
        if (!line.empty() && (!allowed || own(c) || hostile(c) || t - purchase.start > 34 ||
                              !valid(line.front()) || project(line, c) <= nearbyPressure(c)))
            purchase = {};
        if (!allowed || choice.value > 8000 ||
            (!orders.empty() && hostile(target) && tile[target].kind == 1 && orders.size() <= 10) ||
            frontRunner.deficit > 0 || (danger >= 0 && base[danger] < 8 && pop(danger) >= 14))
            return false;
        if (line.empty()) {
            if (t % 50 > 23 || t < purchaseReview || available < 45)
                return false;
            purchaseReview = t + 3;
            std::vector<int> options;
            for (int u : towns) {
                if (hostile(u) || !allowCity(u) || front[u] > 3 || defense[u] > 60 ||
                    defense[u] + 8 >= available || enemy[u] < 2 || available - defense[u] < reserve ||
                    nearbyPressure(u) > 6)
                    continue;
                options.push_back(u);
            }
            auto rank = [&](int u) {
                return defense[u] + .5f * base[u] + 3.f * front[u] - .7f * std::min(16, enemy[u]);
            };
            std::sort(options.begin(), options.end(), [&](int a, int b) { return rank(a) < rank(b); });
            bool borrow = !keepGarrison() && (frontRunner.origin < 0 || frontRunner.steps > 10 ||
                                               pop(frontRunner.origin) < 16);
            float best = 1e9f;
            for (int i = 0; i < std::min(4, int(options.size())); ++i)
                fundCity(options[i], std::min(24, 43 - t % 50), best, borrow);
        }
        if (line.empty())
            return false;
        // The defence estimate assumes the current garrison. Check
        // the actual transfer again after a delay or an enemy approach.
        auto next = line.front();
        int sent = next.half ? pop(next.a) / 2 : pop(next.a) - 1;
        if ((next.a == home && !next.half && keepGarrison()) ||
            (next.a == home && frontRunner.origin >= 0 && frontRunner.deficit + sent > 0) ||
            available - defense[purchase.goal] < reserve || threat[next.a] >= pop(next.a)) {
            purchase = {};
            return false;
        }
        bool sheltered = longGame && enemy[purchase.goal] >= 5 && forecast.breach12 <= .25f;
        if (preferMarch(sheltered)) {
            purchase = {};
            purchaseReview = t + 9;
            return false;
        }
        orders.clear();
        choice = {next, 7850};
        return true;
    }

    // Competing fronts draw from the same clock. A short job can merge
    // support, spread across several tiles, or take an exposed enemy tile.
    // Charge for every order and disallow reusing its source or its route.
    struct Wave {
        std::array<int, 6> path{};
        int turns = 0;
        float gain = 0, rate = 0, urgent = 0;
    };
    std::vector<Wave> waves;
    Grid<std::uint64_t> waveMask{};
    Grid<int> counterForce{}, waveStamp{};
    int waveId = 0;
    // Predict whether the first garrison is likely to survive a reply.
    // The enemy can also spend two orders merging a nearby reinforcement.
    int replyPower(int v) {
        if (waveStamp[v] == waveId)
            return counterForce[v];
        int result = 0;
        for (int u : adj[v])
            if (hostile(u) && tile[u].seen == t) {
                int best = 0;
                for (int z : adj[u])
                    if (z != v && hostile(z) && tile[z].seen == t)
                        best = std::max(best, pop(z) - 1);
                result = std::max(result, pop(u) + best - 1);
            }
        waveStamp[v] = waveId;
        return counterForce[v] = result;
    }

    void coordinate() {
        int phase = t % 50, left = 50 - phase;
        bool banked = choice.value == 7200;
        if (t < 116 || (choice.value >= 5000 && !banked) || focus < 0 || frontRunner.deficit > 0 ||
            t - econ.spending < 17 || (danger >= 0 && base[danger] < 9 && pop(danger) >= 16) ||
            (!orders.empty() && tile[target].kind == 1) ||
            (choice.move.b >= 0 && tile[choice.move.b].kind != 0 && !banked))
            return;
        // A rush with a realistic opportunity to finish has an absolute deadline.
        if (striker >= 0 && fromGoal[striker] <= 6 && pop(striker) >= 19)
            return;
        if (banked && pop(home) < .38f * pressure)
            return;
        if (phase < expansionBudget() && left > 15)
            return;
        if (left > 15 && pace.rate < .34f && rival.expansion < .5f && incomeLead() > -6)
            return;
        bool committed = !orders.empty() && !banked;
        int column = int(orders.size());
        if (committed && (tile[target].kind == 2 || (prep < 4 && column < left + 2)))
            return;
        // Leave the actual supply tree untouched. For banking, the next
        // order is known but the rest is recomputed from scratch each tick.
        Grid<bool> locked{};
        if (committed)
            for (Move m : orders)
                locked[m.a] = locked[m.b] = true;
        if (banked && choice.move.a >= 0)
            locked[choice.move.a] = locked[choice.move.b] = true;
        ++waveId;
        waves.clear();
        // Keep separate one-order and sustained paths from each source.
        // Enemy responses cannot consume the same friendly support twice.
        int horizon = std::min(5, left), budget = 3200;
        for (int s : units) {
            if (s == home || locked[s] || pop(s) > 18 || base[s] <= 2 || tile[s].kind ||
                threat[s] >= pop(s) || budget <= 0)
                continue;
            bool border = false;
            for (int u : adj[s])
                if (open(u) && !own(u))
                    border = true;
            if (!border && (horizon == 1 || enemy[s] > 2))
                continue;
            Wave best[2]{}, path;
            path.path[0] = s;
            int localBudget = 65;
            auto extend = [&](auto &&self, int d, int power, float gain, float urgent) -> void {
                if (power <= 1 || d >= horizon || --localBudget < 0 || --budget < 0)
                    return;
                int c = path.path[d];
                for (int v : adj[c]) {
                    if (!open(v) || locked[v] || tile[v].kind != 0 ||
                        std::find(path.path.begin(), path.path.begin() + d + 1, v) !=
                            path.path.begin() + d + 1)
                        continue;
                    bool ally = own(v), foe = hostile(v);
                    if (ally &&
                        (d != 0 || pop(v) >= 18 || threat[v] >= pop(v) || (last.b == s && last.a == v)))
                        continue;
                    int remain = power - 1 + (ally ? pop(v) : -defense[v]);
                    if (remain < 1)
                        continue;
                    int lag = left - d - 1;
                    if ((lag > 0 || d > 0) && threat[v] > remain)
                        continue;
                    path.path[d + 1] = v;
                    if (ally) {
                        self(self, 1, remain, -.08f, 0);
                        continue;
                    }
                    // Value retained territory, reducing exposed claims
                    // while there is still time to merge a counterattack.
                    float safety = (lag >= 2 && replyPower(v) > remain) ? .65f : 1.f;
                    float payout = foe ? 2.f : 1.f;
                    if (!foe && defense[v])
                        payout -= defense[v];
                    float reward = payout * safety + .055f * (fromGoal[c] - fromGoal[v]);
                    reward += 1.65f * vision[v];
                    reward += .06f * std::min(4, defense[v]) * foe;
                    if (!d) {
                        int extra = 0, support = 0;
                        for (int u : adj[v]) {
                            extra += open(u) && !own(u);
                            support += own(u) && pop(u) > 1;
                        }
                        reward += .042f * extra - .038f * support + .017f * std::min(14, base[v]) -
                                  .026f * std::min(10, pop(s) - 2);
                    }
                    float benefit = gain + reward;
                    float rate = benefit / (d + 1.f);
                    float now = !d ? (foe ? .24f : 0.f) + (threat[s] > 0 ? .18f : 0.f) : urgent;
                    Wave &place = best[d != 0];
                    if (rate > .66f && benefit / (d + 1.6f) > place.gain / (place.turns + .6f)) {
                        place = path;
                        place.turns = d + 1;
                        place.gain = benefit;
                        place.rate = rate;
                        place.urgent = now;
                    }
                    self(self, d + 1, remain, benefit, now);
                }
            };
            extend(extend, 0, pop(s), 0, 0);
            for (auto &job : best)
                if (job.turns)
                    waves.push_back(job);
        }
        if (waves.empty())
            return;
        chooseSchedule(left, banked, committed, column);
    }
    void chooseSchedule(int left, bool banked, bool committed, int column) {
        auto rating = [](const Wave &a, const Wave &b) { return a.rate > b.rate; };
        int count = std::min(int(waves.size()), 48);
        std::partial_sort(waves.begin(), waves.begin() + count, waves.end(), rating);
        // Keep a small set of alternatives per number of orders spent.
        // Same-value schedules can have completely different conflicts.
        std::fill_n(waveMask.begin(), n, 0);
        std::array<std::uint64_t, 48> clash{};
        for (int j = 0; j < count; ++j) {
            auto &job = waves[j];
            for (int i = 0; i <= job.turns; ++i) {
                auto &mask = waveMask[job.path[i]];
                clash[j] |= mask;
                mask |= std::uint64_t{1} << j;
            }
        }
        struct Pack {
            float gain = -1;
            std::uint64_t mask = 0;
        };
        constexpr int K = 16, alternatives = 4;
        Pack table[K + 1][alternatives];
        table[0][0].gain = 0;
        int cap = std::min(K, left);
        for (int j = 0; j < count; ++j) {
            auto &job = waves[j];
            for (int k = cap; k >= job.turns; --k) {
                auto &out = table[k];
                for (auto &p : table[k - job.turns]) {
                    if (p.gain < 0 || p.gain + job.gain <= out[alternatives - 1].gain)
                        break;
                    if (p.mask & clash[j])
                        continue;
                    Pack add{p.gain + job.gain, p.mask | (std::uint64_t{1} << j)};
                    for (auto &place : out)
                        if (place.gain < add.gain)
                            std::swap(place, add);
                }
            }
        }
        // Estimate the cost of diverting attention from the current task.
        // Low-payoff reserve moves can be replaced only if headquarters
        // already has a viable guard. Preserve a column's arrival window.
        float cost = .84f;
        int slack = 0;
        if (banked) {
            cost = pop(home) < .55f * pressure ? 1.5f : 1.06f;
            slack = 6; // Leave 14 of the last 20 orders for the column.
        } else if (committed) {
            slack = std::clamp(left - column - 3, 0, 9);
            cost = quality > 6.f ? 1.7f : 1.11f;
            if (column >= left + 5)
                cost = .86f;
        }
        if (choice.move.b >= 0 && !own(choice.move.b)) {
            if (hostile(choice.move.b) && pop(choice.move.a) > 1 + defense[choice.move.b])
                cost = std::max(cost, left > 6 ? 1.98f : 1.72f);
            else
                cost = std::max(cost, 1.f);
        }
        if (incomeLead() < 0 && t >= 150 && econ.cities >= econ.enemyCities)
            cost -= .11f;
        float high = 0.f;
        std::uint64_t schedule = 0;
        for (int k = 1; k <= cap; ++k) {
            float score = table[k][0].gain - k * cost + .13f * std::min(k, slack);
            if (committed && column <= left && column + k > left)
                score -= 2.8f;
            if (score > high) {
                high = score;
                schedule = table[k][0].mask;
            }
        }
        if (!schedule)
            return;
        // Within the selected schedule resolve urgent border contact first.
        float merit = -1;
        Move take;
        for (int j = 0; j < count; ++j)
            if ((schedule >> j) & 1) {
                auto &job = waves[j];
                float grade = job.rate + job.urgent + .03f * job.turns;
                if (grade > merit) {
                    merit = grade;
                    take = {job.path[0], job.path[1]};
                }
            }
        if (take.a >= 0 && (left <= 12 || high > .75f || merit > 1.7f))
            choice = {take, 160.f};
    }

    // Estimate a minimum starting force along a shortest route to a known
    // enemy city. A friendly tile may have already sent its stack into our
    // supply tree. Only count the one soldier that remains. Exclude the
    // arrival edge from possible replies to avoid charging it twice.
    Grid<int> toTown{}, toHold{};
    bool mapCityRoutes() {
        std::vector<int> goals;
        if (standoff() && econ.enemyCities > 0) {
            for (int c : towns)
                if (hostile(c) && t - tile[c].seen <= 100 && front[c] <= 12)
                    goals.push_back(c);
        }
        if (goals.empty())
            return false;
        int count = flood(toTown, goals);
        for (int i = 0; i < count; ++i) {
            int u = queue[i];
            if (toTown[u] > 14)
                break;
            if (toTown[u] == 0) {
                toHold[u] = 1;
                continue;
            }
            int need = 10000000;
            for (int v : adj[u])
                if (open(v) && toTown[v] == toTown[u] - 1) {
                    int cost = own(v) ? -1 : defense[v];
                    if (toTown[v] == 0) {
                        int reply = 0;
                        for (int warden : adj[v])
                            if (warden != u && hostile(warden) && tile[warden].seen == t)
                                reply = std::max(reply, pop(warden) - 1);
                        cost += reply;
                    }
                    need = std::min(need, 1 + std::max(1, toHold[v] + cost));
                }
            toHold[u] = need;
        }
        return true;
    }
    float cityOpportunity(int u, int army, int delay) const {
        int d = toTown[u];
        if (d == 0 || d > 14)
            return 0;
        int before = t + delay + d - 1;
        int reinforcement = before / 2 - t / 2 + before / 50 - t / 50;
        return std::max(0.f, 19.f - d * 1.4f) * unit((army - toHold[u] - reinforcement + 5) / 18.f);
    }

    // A delivery consists only of friendly transfers. Once it is complete,
    // a separate planner reevaluates captures each tick using fresh vision.
    struct Delivery {
        int cycle = -1, due = -1;
        bool dispatched = false;
        std::vector<Move> route;
    } release;
    // Compare advancing to a staging tile with concentrating the same
    // budget at home. Penalize arrivals too late to make a capture.
    void assemble(int budget, int left) {
        bool attackTown = mapCityRoutes(), holdHome = keepGarrison();
        std::vector<int> gates;
        for (int s : ours) {
            if (base[s] > 12 || enemy[s] > 8 || threat[s] >= pop(s) || fromGoal[s] >= INF)
                continue;
            int exits = 0;
            for (int v : adj[s])
                if (open(v) && !own(v))
                    ++exits;
            if (exits || (fromGoal[s] < fromGoal[home] && enemy[s] <= 3))
                gates.push_back(s);
        }
        auto rank = [&](int c) {
            return fromGoal[c] + .45f * base[c] + .7f * enemy[c] - .15f * std::min(pop(c), 70);
        };
        std::sort(gates.begin(), gates.end(), [&](int x, int y) { return rank(x) < rank(y); });
        if (gates.size() > 9)
            gates.resize(9);
        gates.push_back(home);
        if (striker >= 0 && striker != home && base[striker] < 14)
            gates.push_back(striker);
        float best = -1e9f;
        for (int s : gates) {
            if (s == home && holdHome)
                continue;
            int count = gather(s, budget, holdHome);
            auto &row = dp[s];
            for (int k = 0; k <= row.cap; ++k) {
                int force = 1 + row.value[k];
                if (row.hasHome[k])
                    force += growth(home, k - layer[home]);
                int distance = fromGoal[s];
                int approach = std::min(enemy[s], distance);
                if (force < 18 || approach >= left - k)
                    continue;
                float useful = std::min(95.f, force * .93f) + .1f * force;
                float val = useful - 1.8f * distance - 1.4f * approach - 0.55 * k -
                            2 * std::max(0, k + distance - left + 3);
                if (attackTown && toTown[s] + k <= left)
                    val += cityOpportunity(s, force, k);
                if (row.hasHome[k] && s != home)
                    val -= 2;
                if (val <= best)
                    continue;
                best = val;
                release.dispatched = true;
                release.due = t + k;
                release.route.clear();
                unpack(s, count, k, release.route);
            }
        }
    }

    bool keepGarrison() const {
        bool close = hiddenStack >= 0 && base[hiddenStack] <= 12 && hiddenPower > 2 * base[hiddenStack];
        return standoff() && (forecast.breach12 >= .42f || close);
    }

    void readyWave() {
        if (players != 2 || t < 125 || focus < 0 || (t >= 620 && !standoff()) || !own(home))
            return;
        int phase = t % 50;
        int paid = std::max(econ.firstInvestment, econ.spending);
        bool window = paid >= 0 && t - paid < 23;
        // Keep assembling in a long economic race, even against an
        // opponent who has changed expansion speed after the opening.
        if (!window && !standoff() && (rivalConserves() || (rivalExpandsFast() && t >= 275)))
            return;
        // Avoid committing a large reserve when a slower approach can
        // protect an income lead. A recent neutral payment changes the race.
        if (!window && incomeLead() >= 7 && t >= 250 && (!standoff() || forecast.breach12 >= .35f))
            return;
        if (choice.value >= 5000 && choice.value != 7200)
            return;
        if (choice.move.b >= 0 && tile[choice.move.b].kind == 1 && hostile(choice.move.b) &&
            valid(choice.move) && pop(choice.move.a) > 1 + defense[choice.move.b])
            return;
        if (frontRunner.deficit > 0 || !purchase.moves.empty() ||
            (danger >= 0 && pop(danger) >= 13 && base[danger] < 9))
            return;
        if (!orders.empty() && tile[target].kind != 0 && int(orders.size()) < 13)
            return;
        if (striker >= 0 && pop(striker) > 18 && fromGoal[striker] < 6)
            return;
        int left = 50 - phase;
        constexpr int maxTime = 36;
        if (release.cycle != t / 50) {
            release = {};
            release.cycle = t / 50;
        }
        auto safe = [&](Move m) {
            return valid(m) && own(m.b) && threat[m.a] < pop(m.a) &&
                   (m.a != home || (!keepGarrison() &&
                                    (frontRunner.origin < 0 || frontRunner.deficit + pop(home) - 1 <= 0)));
        };
        // Detect interruptions against the projected completion tick.
        // On a large payment limit remaining assembly to four orders.
        bool repair = !release.route.empty() &&
                      (!safe(release.route.front()) || release.due + 3 < t + int(release.route.size()) ||
                       (window && release.route.size() > 4));
        if (repair) {
            release.route.clear();
            release.dispatched = false;
        }
        if (!release.dispatched && (window || (phase >= 2 && phase < maxTime - 4))) {
            int budget = window ? 4 : maxTime - phase;
            if (repair)
                budget = std::min(7, budget);
            assemble(budget, left);
        }
        if (!release.route.empty()) {
            if (!safe(release.route.front())) {
                release.route.clear();
                release.dispatched = false;
                return;
            }
            choice = {release.route.front(), 7310};
            return;
        }
        if (!release.dispatched && !window)
            return;
        if (!window && (phase >= 48 || phase < 2))
            return;
        advanceColumn(left, window);
    }
    void advanceColumn(int left, bool window) {
        // Attack and scout with the delivered stack. New contacts can
        // change the best branch on every step.
        bool attackTown = mapCityRoutes();
        constexpr int horizonLimit = 14, width = 25;
        struct Flight {
            int path[horizonLimit + 1]{};
            int army = 0, risk = 0;
            float merit = 0, gain = 0;
        };
        std::array<Flight, width> beam{};
        std::array<Flight, 4 * width> generated{};
        auto rank = [](const Flight &a, const Flight &b) { return a.merit > b.merit; };
        int count = 0;
        Move take;
        float high = -1e9f;
        int horizon =
            std::min(horizonLimit, window ? std::max(econ.firstInvestment, econ.spending) + 24 - t : left);
        for (int step = 1; step <= horizon; ++step) {
            int next = 0;
            for (int j = 0; j < (step == 1 ? int(units.size()) : count); ++j) {
                Flight init;
                if (step == 1) {
                    int s = units[j];
                    if (pop(s) < (window ? 10 : 17) || fromGoal[s] >= INF || threat[s] >= pop(s))
                        continue;
                    if (s == home && (keepGarrison() ||
                        (frontRunner.origin >= 0 && frontRunner.deficit + pop(s) - 1 > 0)))
                        continue;
                    init.path[0] = s;
                    init.army = pop(s);
                }
                auto &tail = step == 1 ? init : beam[j];
                int root = tail.path[0], u = tail.path[step - 1];
                for (int v : adj[u]) {
                    if (!open(v) || std::find(tail.path, tail.path + step, v) != tail.path + step ||
                        (step == 1 && root == last.b && v == last.a && own(v)))
                        continue;
                    int guard = defense[v];
                    if (tile[v].side >= 0)
                        guard += growth(v, step - 1);
                    // Include the pulse after landing and before the next departure.
                    int produced = step > 1 ? growth(u, step - 1) - growth(u, step - 2) : 0;
                    int force = tail.army + produced - 1 + (own(v) ? guard : -guard);
                    bool finish = tile[v].kind == 2 && hostile(v);
                    if (force < 1 || (step == 1 && force <= threat[v] && !finish))
                        continue;
                    float progress = std::clamp(fromGoal[u] - fromGoal[v], -1, 1);
                    float value = own(v) ? -.65f : hostile(v) ? 2.7f : 1.f;
                    if (finish)
                        value += 350;
                    else if (tile[v].kind == 1 && hostile(v))
                        value += 35;
                    if (vision[v] > 0)
                        value += 57 * newlyVisible(tail.path, step, v);
                    int risk = std::max(tail.risk, threat[v]);
                    if (risk > tail.risk && !finish) {
                        float amount = std::min(30, risk - tail.risk);
                        value -= amount * (risk >= force ? .48f : .10f);
                    }
                    float gain = tail.gain + (value + 1.5f * progress) / (1 + .09f * (step - 1));
                    float potential = .22f * std::min(95, force) - .85f * std::min(30, fromGoal[v]);
                    if (attackTown && toTown[v] <= 14)
                        potential += cityOpportunity(v, force, step);
                    float merit = gain + potential;
                    float grade = (gain + .88f * potential) / (step + 16);
                    if (!own(v) && grade > high) {
                        high = grade;
                        take = {root, step == 1 ? v : tail.path[1]};
                    }
                    if (force <= 1 || step == horizon || finish)
                        continue;
                    if (next == 4 * width) {
                        std::nth_element(generated.begin(), generated.begin() + width, generated.end(), rank);
                        next = width;
                    }
                    auto &add = generated[next++];
                    add = tail;
                    add.path[step] = v;
                    add.army = force;
                    add.risk = risk;
                    add.gain = gain;
                    add.merit = merit;
                }
            }
            if (next == 0)
                break;
            if (next > width)
                std::nth_element(generated.begin(), generated.begin() + width, generated.begin() + next,
                                 rank);
            count = std::min(next, width);
            std::copy_n(generated.begin(), count, beam.begin());
        }
        if (take.a >= 0 && (high > 0.03f || window))
            choice = {take, 7390};
    }

    // Bid for the first few orders of a pulse before committing the supply tree.
    // Once a tree is funded its downstream transfers reserve their own turns.
    bool claimFrontier() {
        int phase = t % 50;
        if (rivalConserves() || (rivalExpandsFast() && (t < 250 || incomeLead() > 0)))
            return false;
        if (t < 130 || phase >= 12 || expectRush() || (choice.value > 5000 && choice.value != 7200) ||
            frontRunner.deficit > 0 || (!orders.empty() && tile[target].kind != 0) ||
            !purchase.moves.empty() || (danger >= 0 && base[danger] < 10 && pop(danger) >= 10) ||
            t - econ.spending < 20 || t - econ.firstInvestment < 23 || focus < 0 ||
            (striker >= 0 && pop(striker) > 18 && fromGoal[striker] < 6) ||
            (release.cycle == t / 50 && release.dispatched))
            return false;
        ++waveId;
        Move take;
        float best = 0.82f + std::max(0, phase - 3) * .035f;
        for (int s : units) {
            if (pop(s) > 11 || tile[s].kind || base[s] <= 2 || threat[s] >= pop(s))
                continue;
            for (int v : adj[s]) {
                if (!open(v) || own(v) || tile[v].kind)
                    continue;
                int left = pop(s) - 1 - defense[v];
                if (left < 1 || threat[v] > left)
                    continue;
                float gain = hostile(v) ? 2.f : 1.f;
                if (replyPower(v) > left)
                    gain *= .71f;
                int exits = 0;
                float next = 0;
                for (int u : adj[v])
                    if (open(u) && !own(u)) {
                        ++exits;
                        if (left > defense[u] + 1 && threat[u] <= left - defense[u] - 1)
                            next = std::max(next, hostile(u) ? .37f : .13f);
                    }
                gain += next + .05f * exits + .075f * std::clamp(fromGoal[s] - fromGoal[v], -1, 1);
                gain += 4 * vision[v] + .02f * std::min(base[v], 14) - .046f * pop(s);
                if (last.b == s)
                    gain += .15f;
                if (gain > best) {
                    best = gain;
                    take = {s, v};
                }
            }
        }
        if (take.a < 0)
            return false;
        choice = {take, 180};
        return true;
    }
    // Mobile army far from home cannot stop a surprise arrival. A visible
    // enemy concentration committed elsewhere also cannot join that rush.
    int reserveTarget() const {
        if (!rivalConserves() || players != 2 || t < 118 || pressure < 24 || econ.army < -5 ||
            incomeLead() < 6 || t - econ.spending < 10 || !own(home))
            return 0;
        if (striker >= 0 && fromGoal[striker] < 5 && pop(striker) > 18 && !kings.empty())
            return 0;
        int available = pressure;
        for (int e : them)
            if (tile[e].seen == t && base[e] >= 15)
                available -= std::max(0, pop(e) - 1);
        // The land pulse creates mobile soldiers but assembling them still
        // takes orders. Preserve a larger reserve if expansion is slowing.
        float fraction = 0.65f;
        fraction += .24f * (.5f - rival.expansion) + .22f * (rival.concentration - .45f);
        return std::max(0, std::min(130, int(fraction * available) - 6));
    }
    void reinforceReserve() {
        int need = reserveTarget();
        if (need <= 0 || choice.value >= 8000 || frontRunner.deficit > 0 ||
            (danger >= 0 && base[danger] <= 7) || !purchase.moves.empty())
            return;
        if (valid(choice.move) && (hostile(choice.move.b) || tile[choice.move.b].kind == 1))
            return;
        // Count only supplies which can return in the first few orders
        // after spotting their column. Protect the rest by gathering now.
        constexpr int notice = 6;
        int count = gather(home, 18);
        auto &row = dp[home];
        int ready = 1 + row.value[std::min(notice, row.cap)];
        if (ready >= need || row.cap <= notice || row.value[row.cap] + 1 <= ready + 2)
            return;
        int best = notice;
        float rate = 0.f;
        for (int k = notice + 1; k <= row.cap; ++k) {
            float v = float(std::min(need, 1 + row.value[k]) - ready) / (k - notice);
            if (v >= rate) {
                best = k;
                rate = v;
            }
        }
        if (rate < 1.2f && ready * 3 >= need * 2)
            return;
        std::vector<Move> todo;
        unpack(home, count, best, todo);
        for (auto m : todo)
            if (valid(m) && !(m.a == last.b && m.b == last.a)) {
                choice = {m, 8110};
                return;
            }
    }
    // Evaluate complete orders in several possible continuations of the same
    // observation. A script fixes the gathering prefix. The policy after it
    // responds to lost sources, exposed stacks and changes of ownership.
    enum class Intent { Border, Hold, Drive };
    struct Program {
        std::vector<Move> moves;
        Intent intent;
        int leader = -1;
    };
    struct Episode {
        std::vector<Move> orders;
        int tick = -1, home = -1;
    } episode;
    struct Lineup {
        std::array<int, 18> cells{};
        int count = 0;
        void add(int v) {
            for (int j = 0; j < count; ++j)
                if (cells[j] == v)
                    return;
            if (count < int(cells.size()))
                cells[count++] = v;
            else {
                for (int j = 1; j < count; ++j)
                    cells[j - 1] = cells[j];
                cells[count - 1] = v;
            }
        }
    };
    struct World {
        int baseCell = -1;
        Grid<Square> board;
        Lineup teams[2];
        Intent reply;
        float weight;
    };
    std::array<World, 3> worlds;
    std::vector<int> producers;
    std::vector<Program> proposals;
    // Bound the movable army in the fog by public army minus land
    // and all currently visible mobile soldiers. Each scenario spends
    // this same reserve once. Old contacts retain no extra mobile units.
    void imagine() {
        int visible = 0;
        for (int e : them)
            if (tile[e].seen == t)
                visible += std::max(0, pop(e) - 1);
        int reserve = std::max(0, pressure - visible);
        // A stand-alone tactical snapshot may not have a current forecast.
        // Fall back to the observed expansion rate in that case.
        auto reply = forecast.now.tick == t ? response(forecast) : response({12 * rival.expansion, 0});
        for (int i = 0; i < 3; ++i) {
            auto &world = worlds[i];
            world.reply = i == 0 ? Intent::Drive : i == 1 ? Intent::Border : Intent::Hold;
            world.weight = i == 0 ? reply.race : i == 1 ? reply.raid : reply.guard;
            int general = focus;
            if (kings.empty() && i != 0) {
                float best = 0;
                for (int c = 0; c < n; ++c)
                    if (mass[c] > 0 && md(c, focus) >= 3) {
                        float value = vision[c] * (i == 1 ? 1.f / (4 + front[c]) : (4.f + front[c]));
                        if (value > best) {
                            best = value;
                            general = c;
                        }
                    }
            }
            world.baseCell = general;
            for (int c = 0; c < n; ++c) {
                int garrison = defense[c];
                if (hostile(c) && tile[c].seen < t)
                    garrison = std::min(1, garrison);
                world.board[c] = {tile[c].side, garrison};
            }
            int opp = 1 - me;
            if (tile[general].seen != t)
                world.board[general] = {opp, 1 + reserve};
            if (i == 0 && reserve > 10 && tile[general].seen != t) {
                // Place a possible concentration outside vision only if it can
                // have come from their half of the map.
                int head = general;
                float high = 0;
                for (int c = 0; c < n; ++c)
                    if (open(c) && tile[c].seen != t && base[c] < base[general] && fromGoal[c] < 14 &&
                        !own(c) && base[c] + fromGoal[c] <= base[general] + 3) {
                        float score =
                            std::min(base[general] - base[c], 8) - .25f * fromGoal[c] + 1.5f * hostile(c);
                        if (score > high) {
                            high = score;
                            head = c;
                        }
                    }
                if (head != general) {
                    int send = std::max(0, int(reserve * .77f) - fromGoal[head]);
                    world.board[head] = {opp, 1 + send};
                    world.board[general].force -= send;
                }
            }
            for (int p = 0; p < 2; ++p) {
                auto &team = world.teams[p];
                team.count = 0;
                int king = p == me ? home : general;
                std::vector<std::pair<int, int>> ranked;
                for (int c = 0; c < n; ++c)
                    if (world.board[c].side == p && c != king && world.board[c].force > 1) {
                        int d = p == me ? enemy[c] : front[c];
                        int value = std::min(80, world.board[c].force) - 2 * std::min(12, d);
                        ranked.emplace_back(-value, c);
                    }
                int count = std::min(8, int(ranked.size()));
                std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end());
                for (int j = 0; j < count; ++j)
                    team.add(ranked[j].second);
                team.add(king);
            }
        }
    }

    // A compact reactive opponent for rollouts only. Both sides see the
    // hypothetical board at the start of the step and issue one order.
    Move nextOrder(int p, const Lineup &team, int leader, Intent purpose, int general, Move prev) const {
        int king = p == me ? home : general;
        int goal = p == me ? general : home;
        int nearest = p == me ? enemy[home] : front[general];
        // Keep aiming at the estimate we actually have. A different
        // hypothetical location is not revealed to our route planner.
        auto &distance = p == me ? fromGoal : base;
        Move result;
        float highest = 0;
        for (int i = 0; i < team.count; ++i) {
            int s = team.cells[i], force = strength(s);
            if (side(s) != p || force < 2)
                continue;
            bool keep = s == king && (purpose != Intent::Drive || nearest < 5);
            for (int v : adj[s]) {
                if (v < 0 || tile[v].rock)
                    continue;
                int g = strength(v);
                bool ally = side(v) == p, foe = side(v) >= 0 && !ally;
                if (!ally && force <= g + 1)
                    continue;
                float value = ally ? -.65f : foe ? 2.f : 1.f;
                if (!ally && tile[v].kind == 1)
                    value += foe ? 14.f : 3.f;
                if (foe && v == goal)
                    value += 2000;
                int forward = std::clamp(distance[s] - distance[v], -1, 1);
                if (purpose == Intent::Drive) {
                    value += 1.3f * forward;
                    if (s == leader && force >= 5)
                        value += 2.8f;
                    if (force > distance[s] + 6 && forward > 0)
                        value += 1.f;
                    if (ally)
                        value += .12f * std::min(12, g);
                } else {
                    value += .21f * forward;
                    if (purpose == Intent::Hold && ally && v == king)
                        value += .35f * std::min(7, force);
                    if (s == leader && !ally)
                        value += .23f;
                }
                if (foe)
                    value += .16f * std::min(22, g);
                if (prev.a == v && prev.b == s)
                    value -= 4;
                if (keep)
                    value -= 5;
                if (value > highest) {
                    highest = value;
                    result = {s, v};
                }
            }
        }
        return result;
    }

    static constexpr int forecastSteps = 22;
    struct Outcome {
        float value;
        int debt = 0;
        bool terminal = false;
        std::array<Move, forecastSteps> captures;
        float beyond = 0;
        int redirects = 0, broken = 0;
    };
    Outcome simulate(const World &world, const Program &plan, int turns,
                     const std::vector<Move> *replyLine = nullptr, bool strategic = false,
                     bool react = true) {
        int opp = 1 - me, general = world.baseCell;
        std::copy_n(world.board.begin(), n, local.begin());
        Lineup blue = world.teams[me], red = world.teams[opp];
        int oursLead = plan.leader, theirs = -1;
        for (int j = 0; j < red.count; ++j) {
            int c = red.cells[j];
            if (theirs < 0 || strength(c) > strength(theirs))
                theirs = c;
        }
        float land = 0, cities = 0, net = 0, info = 0;
        Move lastOwn = last, lastOther;
        Outcome out{};
        int prefix = int(plan.moves.size()), redPrefix = replyLine ? int(replyLine->size()) : 0;
        int deficit = 0;
        bool challenged = false;
        for (int step = 0; step < turns; ++step) {
            Move a = step < prefix ? plan.moves[step] : Move{};
            if (a.a < 0 || side(a.a) != me || strength(a.a) < 2) {
                out.broken += step < prefix && a.a >= 0;
                prefix = step;
                a = nextOrder(me, blue, oursLead, plan.intent, general, lastOwn);
            }
            // The direct race is the adversarial branch. A border player
            // can switch to defence on the turn AFTER spotting a large force.
            Intent reply =
                challenged && world.reply == Intent::Border && !strategic ? Intent::Hold : world.reply;
            Move b = step < redPrefix ? (*replyLine)[step] : Move{};
            if (b.a < 0 || side(b.a) != opp || strength(b.a) < 2) {
                redPrefix = step;
                b = nextOrder(opp, red, theirs, reply, general, lastOther);
                if (strategic && react && reply != Intent::Drive && b.b != home) {
                    Move backup = answerThreat(blue, red, general, reply, step);
                    if (backup.a >= 0 && !sameOrder(backup, b)) {
                        ++out.redirects;
                        b = backup;
                    }
                }
            }
            bool captured = false;
            auto execute = [&](Move m, int p, Lineup &team, int &head) {
                if (m.a < 0 || side(m.a) != p || strength(m.a) < 2)
                    return;
                int old = side(m.b), cost = strength(m.b);
                float sign = p == me ? 1.f : -1.f;
                if (old < 0)
                    net -= sign * std::min(cost, m.half ? strength(m.a) / 2 : strength(m.a) - 1);
                apply(m, p);
                if (side(m.b) != p)
                    return;
                team.add(m.b);
                if (old != p) {
                    float gain = sign * (old >= 0 ? 2 : 1);
                    land += gain;
                    if (tile[m.b].kind == 1)
                        cities += gain;
                    if (p == me)
                        captured = true;
                }
                if (m.a == head || head < 0 || side(head) != p || strength(m.b) > strength(head))
                    head = m.b;
            };
            // Both choices refer to the pre-move frame. The first transfer
            // may cancel the second one or change the amount it can send.
            // A simultaneous capture exchanges the empires. The strategic
            // search values the inherited position at this boundary.
            auto transfer = [&](Move m) { return m.half ? strength(m.a) / 2 : strength(m.a) - 1; };
            if (a.b == general && b.b == home &&
                transfer(a) > strength(general) - (b.a == general ? transfer(b) : 0) &&
                transfer(b) > strength(home) - (a.a == home ? transfer(a) : 0)) {
                out.value = strategic ? swapValue(a, b, general) : 0;
                out.terminal = true;
                return out;
            }
            if (first(a, b, step, general)) {
                execute(a, me, blue, oursLead);
                execute(b, opp, red, theirs);
            } else {
                execute(b, opp, red, theirs);
                execute(a, me, blue, oursLead);
            }
            if (side(home) != me || side(general) != opp) {
                out.terminal = true;
                out.debt = side(home) != me ? 500 : 0;
                out.value = side(home) != me ? -210 + step : (!kings.empty() ? 205 - step : 42 - step * .5f);
                return out;
            }
            // Vision is sampled after both orders. A cancelled attack or a
            // capture lost on the same step never exposes its neighbourhood.
            if (captured && side(a.b) == me && vision[a.b] > 0) {
                out.captures[step] = a;
                around(a.b, 1, [&](int v) {
                    if (mass[v] <= 0)
                        return;
                    for (int k = 0; k < step; ++k) {
                        int dest = out.captures[k].b;
                        if (dest >= 0 && std::abs(v % w - dest % w) <= 1 && std::abs(v / w - dest / w) <= 1)
                            return;
                    }
                    info += mass[v];
                });
            }
            // A simultaneous hit can cancel the planned move without
            // invalidating a different unit's next order. Charge the lost
            // tempo now, even when the remaining suffix can still execute.
            if (strategic && step < prefix && a.a >= 0 && side(a.a) != me && side(a.b) != me)
                ++out.broken;
            // A player can abandon this schedule upon discovering a threat.
            // Count only nearby reinforcements still capable of arriving.
            if (theirs >= 0 && side(theirs) == opp && base[theirs] <= 8 &&
                strength(theirs) > strength(home)) {
                int eta = base[theirs];
                // Recheck reachable relief on the simulated board, including
                // newly cut connections. The next income step has not run yet.
                int impact = strength(theirs) - eta - strength(home) -
                             (growth(home, step + eta) - growth(home, step));
                if (impact > deficit) {
                    supplyTree(local, home, eta, nullptr);
                    impact -= dp[home].value[dp[home].cap];
                }
                deficit = std::max(deficit, impact);
            }
            int tick = t + step + 1;
            if (tick % 2 == 0) {
                net += cities;
                ++local[home].force;
                ++local[general].force;
                for (int c : producers)
                    if (side(c) >= 0)
                        ++local[c].force;
            }
            if (tick % 50 == 0) {
                net += land;
                for (int c = 0; c < n; ++c)
                    if (side(c) >= 0)
                        ++local[c].force;
            }
            if (a.b >= 0 && side(a.b) == me && strength(a.b) >= 12 && md(a.b, general) <= 8)
                around(a.b, 1, [&](int v) { challenged |= side(v) == opp; });
            lastOwn = a;
            lastOther = b;
        }
        auto leverage = [&](int p, const Lineup &team, int king, const Grid<int> &dist) {
            float peak = 0;
            for (int i = 0; i < team.count; ++i) {
                int c = team.cells[i];
                if (side(c) != p || c == king)
                    continue;
                float surplus = strength(c) - 1.5f * dist[c];
                peak = std::max(peak, std::min(70.f, surplus));
            }
            return peak;
        };
        float attack = leverage(me, blue, home, fromGoal), dangerLevel = leverage(opp, red, general, base);
        float exposure = std::max(0.f, dangerLevel - strength(home));
        float check = std::max(0.f, attack - strength(general));
        out.debt = deficit;
        if (strategic)
            out.beyond = futureValue(blue, red, general, turns, land, cities, info);
        out.value = land + 23.f * cities + .64f * net + 8.f * info + .18f * (attack - dangerLevel) +
                    .50f * check - .68f * exposure + .10f * std::min(75, strength(home));
        return out;
    }

    std::vector<Move> banking;
    void programs(Move suggestion, int turns) {
        proposals.clear();
        // Keep the entire transfer tree and its downstream attack. A different
        // synchronisation can delay the departure but must never spend a
        // soldier twice, nor reserve the same destination for two squads.
        const std::vector<Move> *column = nullptr;
        for (auto path : {&orders, &release.route, &banking}) {
            if (path->empty() || !valid(path->front()))
                continue;
            if (path->front().a == suggestion.a && path->front().b == suggestion.b)
                column = path;
        }
        std::vector<Move> idle;
        if (!column && own(suggestion.b) && choice.value <= 7200 && !tile[suggestion.a].kind) {
            idle = {suggestion};
            column = &idle;
        }
        if (!column && (own(suggestion.b) || pop(suggestion.a) > 9 || tile[suggestion.b].kind))
            return;
        if (!column) {
            for (auto path : {&orders, &release.route, &banking}) {
                if (path->empty() || !valid(path->front()) || !own(path->front().b))
                    continue;
                column = path;
                break;
            }
        }
        if (!column || column->empty() || !own(column->front().b))
            return;
        bool banked = column == &banking;
        Intent intent = banked ? Intent::Hold : Intent::Drive;
        auto supply = *column;
        bool marching = supply.front().a == suggestion.a && supply.front().b == suggestion.b;
        if (marching)
            supply.front() = suggestion;
        Grid<bool> locked{};
        for (auto m : supply)
            locked[m.a] = locked[m.b] = true;
        struct Sortie {
            std::array<Move, 5> line;
            int length;
            float gain;
        };
        std::vector<Sortie> team;
        ++waveId;
        int budget = 950;
        for (int s : units) {
            if (locked[s] || tile[s].kind || pop(s) > 12 || base[s] < 3 || threat[s] >= pop(s) ||
                enemy[s] > 2)
                continue;
            int path[6] = {s};
            Sortie best{};
            auto dfs = [&](auto &&go, int ply, int power, int hits, float score) -> void {
                if (ply == 5 || power < 2 || --budget < 0 || ply >= 50 - t % 50)
                    return;
                int u = path[ply];
                for (int v : adj[u]) {
                    if (!open(v) || locked[v] || tile[v].kind ||
                        std::find(path, path + ply + 1, v) != path + ply + 1)
                        continue;
                    if (own(v) && (ply >= 2 || hits || pop(v) > 8 || threat[v] >= pop(v)))
                        continue;
                    if (!own(v) && !hostile(v) && enemy[v] > 1)
                        continue;
                    int remaining = power - 1 + (own(v) ? pop(v) : -defense[v]);
                    if (remaining <= 0 || threat[v] > remaining)
                        continue;
                    int occupied = hits + hostile(v);
                    float value = score + (hostile(v) ? 2.f : own(v) ? 0.f : 1.f);
                    if (!own(v) && replyPower(v) > remaining && ply + 1 < 50 - t % 50)
                        value -= .65f;
                    path[ply + 1] = v;
                    float profit = value - 1.10f * (ply + 1);
                    if (occupied && profit > best.gain) {
                        best.length = ply + 1;
                        best.gain = profit;
                        for (int j = 0; j <= ply; ++j)
                            best.line[j] = {path[j], path[j + 1]};
                    }
                    go(go, ply + 1, remaining, occupied, value);
                }
            };
            dfs(dfs, 0, pop(s), 0, 0.f);
            if (best.length)
                team.push_back(best);
        }
        if (team.empty())
            return;
        if (!marching && (!hostile(suggestion.b) || locked[suggestion.a] || locked[suggestion.b]))
            return;
        std::sort(team.begin(), team.end(), [](auto &a, auto &b) { return a.gain > b.gain; });
        std::vector<Move> detour;
        auto add = [&]() {
            auto line = detour;
            line.insert(line.end(), supply.begin(), supply.end());
            proposals.push_back({std::move(line), intent, banked ? home : supply.back().b});
        };
        if (!marching) {
            detour.push_back(suggestion);
            add();
            detour.clear();
        }
        add();
        for (auto &entry : team) {
            bool clash = false;
            for (int j = 0; j < entry.length; ++j)
                if (locked[entry.line[j].a] || locked[entry.line[j].b])
                    clash = true;
            if (clash)
                continue;
            for (int j = 0; j < entry.length; ++j) {
                Move m = entry.line[j];
                locked[m.a] = locked[m.b] = true;
                detour.push_back(m);
            }
            add();
            if (proposals.size() >= 4 || detour.size() >= 6)
                break;
        }
        // In the same objective compare spending the time at headquarters
        // when a visible column may still win a direct race.
        if (!banked && danger >= 0 && pop(danger) > 20 && base[danger] < turns) {
            int count = gather(home, std::min(12, std::max(1, base[danger] - 1)));
            std::vector<Move> save;
            unpack(home, count, dp[home].cap, save);
            if (!save.empty() && valid(save.front()))
                proposals.push_back({save, Intent::Hold, home});
        }
    }
    // The full purchase and the field order compete for the same ticks.
    // Longer supply trees are still checked geometrically by project().
    // Never call simulate() with a longer horizon than its capture log.
    bool preferMarch(bool sheltered = false) {
        if (focus < 0 || !valid(choice.move) || !own(home) || n > 800 || purchase.moves.empty() ||
            purchase.start != t || purchase.moves.size() > forecastSteps)
            return false;
        int goal = purchase.goal;
        if (choice.move.b == goal || (!orders.empty() && target == goal))
            return false;
        Program build{purchase.moves, Intent::Hold, goal};
        Program marchOn{{choice.move}, Intent::Drive, choice.move.b};
        for (auto line : {&orders, &release.route, &banking}) {
            if (line->empty() || line->front().a != choice.move.a || line->front().b != choice.move.b)
                continue;
            marchOn.moves = *line;
            marchOn.moves[0] = choice.move;
            marchOn.leader = line->back().b;
            if (line == &banking)
                marchOn.intent = Intent::Hold;
            break;
        }
        imagine();
        float average = 0, worst = 1e9f;
        for (auto &world : worlds) {
            auto fieldPlay = simulate(world, marchOn, forecastSteps);
            bool alreadyHeld = !fieldPlay.terminal && side(goal) == me;
            auto buy = simulate(world, build, forecastSteps);
            if (world.reply == Intent::Drive && buy.debt > fieldPlay.debt)
                return true;
            // The simulation already credited production up to the horizon.
            // Credit future cycles only if we still hold the site. Keep
            // the same emergency veto even for a sheltered investment.
            float future = (sheltered ? 32.f : 16.f) *
                           (int(!buy.terminal && side(goal) == me) - int(alreadyHeld));
            float diff = buy.value + future - fieldPlay.value;
            average += world.weight * diff;
            worst = std::min(worst, diff);
        }
        return .72f * average + .28f * worst <= -2.f;
    }

    bool manage() {
        if (players != 2 || t < 150 || focus < 0 || !own(home) || n > 800 || frontRunner.deficit > 0 ||
            (danger >= 0 && base[danger] <= 6 && pop(danger) > 8) || choice.value > 7350 ||
            !purchase.moves.empty() || !kings.empty()) {
            episode = {};
            return false;
        }
        // Observe again after each move. Newly visible generals, a home
        // emergency or a changed source can interrupt even a short prefix.
        if (episode.tick == t && episode.home == home && !episode.orders.empty()) {
            Move m = episode.orders.front();
            if (valid(m) && (own(m.b) || (m.half ? pop(m.a) / 2 : pop(m.a) - 1) > defense[m.b]) &&
                threat[m.a] < pop(m.a)) {
                choice = {m, 7410};
                return true;
            }
        }
        episode = {};
        int turns = std::min(forecastSteps, std::max(14, 50 - t % 50));
        if (!valid(choice.move))
            return false;
        programs(choice.move, turns);
        if (proposals.size() < 2)
            return false;
        imagine();
        float best = -1e8f;
        int selectedPlan = -1;
        int emergency = 0;
        for (int i = 0; i < int(proposals.size()); ++i) {
            auto &program = proposals[i];
            float total = 0, ws = 0, worst = 1e8f;
            for (auto &world : worlds) {
                auto result = simulate(world, program, turns);
                // A higher land score may not worsen the defence deficit
                // in the direct-rush scenario relative to the reference.
                if (world.reply == Intent::Drive) {
                    if (i == 0)
                        emergency = result.debt;
                    if (result.debt > emergency) {
                        ws = 0;
                        break;
                    }
                }
                total += result.value * world.weight;
                ws += world.weight;
                worst = std::min(worst, result.value);
            }
            if (ws == 0)
                continue;
            float merit = .75f * total / ws + .25f * worst;
            if (i == 0)
                merit += 1;
            if (merit > best) {
                best = merit;
                selectedPlan = i;
            }
        }
        // Do not commit the reference plan on a tie. Its originating
        // planner can keep reacting to new information every turn.
        if (selectedPlan <= 0)
            return false;
        auto &program = proposals[selectedPlan];
        episode.orders = program.moves;
        episode.tick = t;
        episode.home = home;
        if (episode.orders.size() > 3)
            episode.orders.resize(3);
        choice = {episode.orders.front(), 7410};
        return true;
    }

    // A town is worth its income only for the turns that we can keep it.
    // Play a simultaneous two-step game around the most contested town.
    Move holdTown(Move normal) {
        if (players != 2 || t < 200 || frontRunner.deficit > 0 || choice.value > 7900 || !valid(normal) ||
            normal.a == home || tile[normal.b].kind == 2 || !purchase.moves.empty() ||
            (danger >= 0 && base[danger] < 6) || (striker >= 0 && pop(striker) > 18 && fromGoal[striker] < 5))
            return normal;
        int city = -1;
        float high = 0;
        for (int c = 0; c < n; ++c)
            if (tile[c].kind == 1 && tile[c].seen == t && tile[c].side >= 0 && base[c] > 2) {
                bool urgent = own(c) ? threat[c] >= pop(c) : false;
                if (hostile(c))
                    for (int v : adj[c])
                        urgent |= own(v) && pop(v) > pop(c) + 1;
                bool direct = c == normal.a || c == normal.b;
                if (!urgent && !direct)
                    continue;

                float rating = 4.f * urgent + 2 * direct + hostile(c) + std::min(threat[c], 10) * .08f;
                if (rating > high) {
                    high = rating;
                    city = c;
                }
            }
        if (city < 0 || (tile[normal.b].kind == 1 && normal.b != city))
            return normal;
        for (int c = 0; c < n; ++c)
            local[c] = {tile[c].side, defense[c]};
        // Keep six alternatives per side, including the reference action
        // or a pass. Consider directly adjacent orders before local donors.
        using Picks = std::array<Move, 6>;
        auto options = [&](int p, Picks &moves, int firstSlot) {
            int length = firstSlot;
            auto add = [&](int s, int v, bool half = false) {
                if (s < 0 || s == home || v < 0 || tile[s].kind == 2 || tile[v].kind == 2 || side(s) != p ||
                    strength(s) < 2 || tile[s].seen != t || length >= int(moves.size()))
                    return;
                moves[length++] = {s, v, half};
            };
            for (int v : adj[city])
                if (open(v)) {
                    add(v, city);
                    if (side(v) == 1 - p && strength(city) > strength(v) + 1 && side(city) == p) {
                        add(city, v);
                        if (strength(city) / 2 > strength(v))
                            add(city, v, true);
                    }
                }
            for (int v : adj[city])
                if (open(v) && side(v) >= 0) {
                    int best = -1;
                    for (int s : adj[v])
                        if (s != city && side(s) == p && strength(s) > 1 &&
                            (best < 0 || strength(s) > strength(best)))
                            best = s;
                    add(best, v);
                }
            return length;
        };
        // The player with the town may spend one more order reinforcing
        // it. Compare that upper bound to the largest adjacent recapture.
        auto settled = [&]() {
            int p = side(city);
            int defender = strength(city), anti = 0, help = 0;
            float access = 0;
            for (int v : adj[city])
                if (v >= 0 && side(v) >= 0) {
                    if (side(v) != p)
                        anti = std::max(anti, strength(v) - 1);
                    else
                        help = std::max(help, strength(v) - 1);
                    access += (side(v) == me ? 1.f : -1.f) * (1.f + .06f * std::min(strength(v), 20));
                }
            float ownSign = p == me ? 1.f : -1.f;
            return .48f * access +
                   ownSign * (anti > defender + help ? -2.f
                              : anti > defender      ? 2.5f
                                                     : 6.f) +
                   ownSign * .1f * std::clamp(defender + help - anti, -12, 12);
        };
        Move result = normal;
        auto searchTown = [&](auto &&self, int ply) -> float {
            Picks blue{}, red{};
            if (!ply)
                blue[0] = normal;
            int k = options(me, blue, 1), responses = options(1 - me, red, 1);
            if (!ply && normal.a == city && pop(city) >= 4 && k < int(blue.size()))
                blue[k++] = {normal.a, normal.b, true};
            // Minimise over simultaneous replies and allow a fresh choice
            // on the next step. Only the root action can change the plan.
            float picked = -1e8f;
            for (int i = 0; i < k; ++i) {
                auto m = blue[i];
                float total = 0, worst = 1e8f;
                for (int j = 0; j < responses; ++j) {
                    Move reply = red[j];
                    // Save all affected squares before either transfer.
                    // Production outside the local contest is not valued.
                    auto save = local[city];
                    Square prior[4];
                    int cells[] = {m.a, m.b, reply.a, reply.b};
                    for (int z = 0; z < 4; ++z)
                        if (cells[z] >= 0)
                            prior[z] = local[cells[z]];
                    if (first(m, reply, ply)) {
                        apply(m, me);
                        apply(reply, 1 - me);
                    } else {
                        apply(reply, 1 - me);
                        apply(m, me);
                    }
                    int timeNow = t + ply + 1;
                    if (timeNow % 2 == 0)
                        ++local[city].force;
                    if (timeNow % 50 == 0)
                        ++local[city].force;
                    auto production = [&](int direction) {
                        for (int v : adj[city])
                            if (side(v) >= 0)
                                local[v].force += direction * ((timeNow % 50 == 0) +
                                                               (timeNow % 2 == 0 && tile[v].kind != 0));
                    };
                    production(1);
                    float value = (side(city) == me ? 1.f : -1.f) * (timeNow % 2 ? 0.f : 1.f);
                    value += ply ? settled() : self(self, 1);
                    production(-1);
                    total += value;
                    worst = std::min(worst, value);
                    for (int z = 0; z < 4; ++z)
                        if (cells[z] >= 0)
                            local[cells[z]] = prior[z];
                    local[city] = save;
                }
                float score = .78f * worst + .22f * total / responses;
                if (!ply && !i)
                    score += 1.75f;
                else if (m.a >= 0)
                    score -= .48f;
                if (score > picked) {
                    picked = score;
                    if (!ply)
                        result = m;
                }
            }
            return picked;
        };
        searchTown(searchTown, 0);
        return result;
    }
#include "include/candidate/battle.h"
#include "include/candidate/contact.h"
#include "include/candidate/strategy.h"

    Move choose() {
        // One simultaneous order can reinforce the general or weaken our
        // source. Compare visible replies before choosing a column.
        Move finish;
        int surplus = -INF;
        for (int c : kings) {
            for (int v : adj[c]) {
                if (!own(v) || pop(v) <= pop(c) + 1)
                    continue;
                int marginAfterReply = pop(v) - 1 - pop(c) - std::max(threat[c], threat[v]);
                if (finish.a < 0 || marginAfterReply > surplus) {
                    finish = {v, c};
                    surplus = marginAfterReply;
                }
            }
        }
        if (finish.a >= 0)
            return finish;
        if (t < 50 && (enemy[home] <= 2 || !kings.empty()))
            opening = false;
        if (t < 16 && !them.empty())
            opening = false;
        if (opening && t < 50) {
            if (t < 16) {
                if (t == 0 || t == 8 || bookValue < -1e8f)
                    locate();
                if (t == 8) {
                    bookValue = -1e9f;
                    routesHome();
                }
                for (int i = 0; i < (players == 2 ? 390 : 160); ++i)
                    sample();
                return {};
            }
            rerouteSortie();
            Move m = book[t];
            if (m.a < 0 || (valid(m) && open(m.b) && (own(m.b) || pop(m.a) > defense[m.b] + 1)))
                return m;
            if(rebuildOpening())
                return book[t];
            opening = false;
        }
        banking.clear();
        choice = {};
        routeGoal = -1;
        locate();
        pressure = 0;
        for (int p = 0; p < players; ++p)
            if (p != me && o->alive[p])
                pressure = std::max(
                    pressure, int(std::min<std::int64_t>(1000000, o->total_army[p] - o->total_land[p])));
        if (live > 2)
            pressure = std::min(
                pressure, int(std::clamp<std::int64_t>(o->total_army[me] - o->total_land[me], 0, 1000000)));
        fronts();
        trackThreat();
        predictRush();
        assess();
        respond();
        // A visible column that cannot get through need not cancel a march.
        if (players == 2 && t >= 100 && frontRunner.deficit <= 0 && danger >= 0 && base[danger] >= 4 &&
            choice.value >= 5000 && choice.move.b != danger)
            choice = {};
        raceToGeneral();
        reinforceFromMemory();
        counterRush();
        coverWave();
        if (players != 2 || (t % 50 >= expansionBudget() || pace.preparing))
            bank();
        if (choice.value < 5000) {
            field();
            if (t >= 55 || (players == 2 && t >= 52))
                strategy();
            if (live <= 2 || !kings.empty())
                raid();
            harvest();
            scout();
            sweep();
            // Idle support before the next wave can reinforce the general.
            if ((players == 2 ? (t >= dispatch() - 5 && t < dispatch()) : (t > 66 && t <= 71)) &&
                choice.value < 1.35f)
                for (int v : adj[home])
                    if (own(v) && pop(v) > 1)
                        choice.offer({v, home}, 1.66f);
        }
        if (players == 2 && t >= 50 && choice.value < 5000 &&
            (orders.empty() || tile[target].kind != 1 || t < 150))
            expandBorder();
        flank();
        if (players == 2 && t >= 100 && !cutOffColumn() && !invest()) {
            if (!claimFrontier()) {
                if (!expectRush())
                    readyWave();
                if (!rivalConserves() && !rivalExpandsFast())
                    coordinate();
            }
            dividend();
            pinRaider();
            secureCity();
            reinforceReserve();
        }
        // Interrupt optional departures when a surprise attack is likely.
        if (expectRush() && choice.move.a == home && choice.value < 5000 && own(choice.move.b) &&
            (danger < 0 || base[danger] >= 5)) {
            choice = {};
            orders.clear();
            sweep();
            if (choice.move.a < 0)
                coordinate();
            if (choice.move.a == home && own(choice.move.b))
                choice.move.half = true;
        }
        if (choice.move.a == home && own(choice.move.b) && choice.value < 5000 && pop(home) > 8 &&
            reserveTarget() > pop(home) / 3) {
            choice.move.half = true;
        }
        manage();
        updateObjective();
        Move m = holdTown(reserveHome(duel(choice.move)));
        m = contact(tactics(decide(sortie(m))));
        if (!orders.empty()) {
            if (m.a == orders.front().a && m.b == orders.front().b) {
                // A reduced transfer changes the supply assumed by every
                // downstream order. Rebuild the known-target plan next turn.
                if (players == 2 && !kings.empty() && m.half != orders.front().half) {
                    orders.clear();
                    prep = 0;
                    return m;
                }
                orders.erase(orders.begin());
                if (prep > 0)
                    --prep;
            } else if (danger >= 0 || t - entered > 55)
                orders.clear();
        }
        return m;
    }
    std::int64_t act(const ArenaObservation *obs) {
        o = obs;
        if (!o || me < 0 || me >= o->players || o->players < 2 || o->players > 8 || !o->alive[me] ||
            o->width <= 0 || o->height <= 0 || std::int64_t(o->width) * o->height > N || o->general_pos < 0 ||
            o->general_pos >= o->width * o->height)
            return 0;
        if (!w) {
            init();
            home = o->general_pos;
        }
        if (w != o->width || h != o->height || players != o->players)
            return 0;
        read();
        readIncome();
        updateForecast();
        survey();
        Move m = choose();
        if (!sequence.path.empty()) {
            if (sequence.next == t && sameOrder(m, sequence.path.front())) {
                sequence.path.erase(sequence.path.begin());
                ++sequence.next;
            } else
                sequence = {};
        }
        if (!expedition.moves.empty()) {
            if (expedition.next == t && sameOrder(m, expedition.moves.front())) {
                expedition.moves.erase(expedition.moves.begin());
                ++expedition.next;
            } else if (!suspendMarch(m))
                expedition.moves.clear();
        }
        if (!episode.orders.empty()) {
            Move firstOrder = episode.orders.front();
            if (episode.tick == t && m.a == firstOrder.a && m.b == firstOrder.b &&
                m.half == firstOrder.half) {
                episode.orders.erase(episode.orders.begin());
                ++episode.tick;
            } else
                episode = {};
        }
        if (!release.route.empty() && m.a == release.route.front().a && m.b == release.route.front().b &&
            m.half == release.route.front().half)
            release.route.erase(release.route.begin());
        auto &line = purchase.moves;
        if (!line.empty() && m.a == line.front().a && m.b == line.front().b && m.half == line.front().half)
            line.erase(line.begin());
        econ.cityAttack = m.b >= 0 && tile[m.b].kind == 1 && tile[m.b].side < 0;
        o = nullptr;
        reversed = m.a >= 0 && m.a == last.b && m.b == last.a;
        last = m;
        if (valid(m))
            for (int d = 0; d < 4; ++d)
                if (adj[m.a][d] == m.b)
                    return arena_move(m.a, d, m.half);
        return 0;
    }
};
} // namespace oracle
extern "C" void *arena_create(int player, std::uint64_t seed, const char *) {
    return new oracle::Player(player, seed);
}
extern "C" std::int64_t arena_act(void *instance, const ArenaObservation *o) {
    return static_cast<oracle::Player *>(instance)->act(o);
}
extern "C" void arena_destroy(void *instance) { delete static_cast<oracle::Player *>(instance); }
