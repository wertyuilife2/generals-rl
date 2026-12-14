// Long-term intent survives a local detour. Its destination is always
// chosen from the observation, never from a hypothetical enemy board.
struct Objective {
    int target = -1, review = -1, deadline = -1;
    float landPrice = 1, risk = 0;
    Grid<int> distance{};
} objective;

enum class Play { Attack, Defend, Expand, Feint, Pin, Trade, Counter, Count };
struct Sequence {
    Play purpose = Play::Attack;
    int next = -1, review = -1, goal = -1, intruder = -1;
    std::vector<Move> path;
} sequence;

// An exposed column creates an observation opportunity. Use only a
// resolved reply. Missing vision is not evidence that a threat was ignored.
struct Reaction {
    int cell = -1, site = -1, shown = -1, force = 0, observed = -1;
    float met = 0, ignored = 0;
} reaction;

void readReaction() {
    auto &r = reaction;
    if (r.cell >= 0) {
        int u = r.cell;
        bool struck = rival.breach == u || (own(u) && last.a != u && pop(u) < r.force);
        bool seenMove = rivalHeadingTick == t && rivalHeading.a >= 0;
        bool reinforced = seenMove && md(rivalHeading.b, r.site) <= 3 &&
                          md(rivalHeading.b, r.site) < md(rivalHeading.a, r.site);
        bool answered = struck || reinforced;
        bool remote = (rival.breach >= 0 && md(rival.breach, u) > 5 && md(rival.breach, r.site) > 5) ||
                      (seenMove && md(rivalHeading.b, u) > 6 && md(rivalHeading.b, r.site) > 6);
        if (answered || remote) {
            r.met = .90f * r.met + int(answered);
            r.ignored = .90f * r.ignored + int(!answered);
            r.observed = t;
        }
        if (answered || remote || last.a == u || !own(u) || t >= r.shown + 3)
            r.cell = -1;
    }
    int u = last.b;
    if (r.cell >= 0 || !own(u) || pop(u) < 7 || u == home || t < r.observed + 3)
        return;
    int site = objective.target;
    if (site < 0 || !hostile(site) || objective.distance[u] > 7 ||
        pop(u) <= defense[site] + objective.distance[u])
        return;
    bool exposed = false;
    around(u, 1, [&](int v) { exposed |= hostile(v) && tile[v].seen == t; });
    if (!exposed)
        return;
    r.cell = u;
    r.site = site;
    r.shown = t;
    r.force = pop(u);
}

float replyProbability() const {
    float prior = unit(.5f + (forecast.gains12 - forecast.challenge.gains12) / 12.f);
    return (3 * prior + reaction.met) / (3 + reaction.met + reaction.ignored);
}

void updateObjective() {
    if (players != 2 || n > 800 || t < 50 || focus < 0)
        return;
    readReaction();
    auto &goal = objective;
    // Forecast the difference at the second payout without a new capture.
    int horizon = 100 - t % 50;
    int margin = econ.army + 2 * (int(ours.size()) - rival.land) +
                 ((t + horizon) / 2 - t / 2) * (econ.cities - econ.enemyCities);
    goal.landPrice = 1.f + .42f * unit(-margin / 65.f);
    goal.risk = unit(.30f * forecast.exposed + .50f * forecast.breach12 + .35f * unit(margin / 70.f));
    bool lost = goal.target < 0 || !open(goal.target) || own(goal.target) ||
                (!hostile(goal.target) && tile[goal.target].seen >= 0);
    if (!lost && t % 50 != 0 && t < goal.review && t < goal.deadline &&
        (kings.empty() || goal.target == focus) &&
        (tile[goal.target].kind || (mass[goal.target] > 0 && md(goal.target, focus) <= 4)))
        return;

    int dest = focus;
    float best = 15 + 11 * vision[focus] - std::min(16, front[focus]) * .6f;
    if (kings.empty()) {
        for (int c : towns) {
            if (!hostile(c) || front[c] > 16 || t - tile[c].seen > 60)
                continue;
            int eta = INF;
            for (int u : units) {
                int d = md(u, c);
                if (pop(u) > defense[c] + 2 * d + threat[c])
                    eta = std::min(eta, d);
            }
            if (eta > 16)
                continue;
            // Each occupied production step denies the enemy its own
            // income too. Discount stale sightings and slow approaches.
            float yield = .43f * (horizon - eta) - .9f * eta - .35f * (t - tile[c].seen);
            if (yield > best) {
                dest = c;
                best = yield;
            }
        }
    }
    goal.target = dest;
    goal.review = t + 12;
    goal.deadline = t + horizon;
    flood(goal.distance, {dest});
}

// A reactive opponent can see a threat only after it has entered sight.
// Allocate ONE order to hit the source or move support toward the threatened
// production site. The ignore branch rolls out the same board without this.
Move answerThreat(const Lineup &invaders, const Lineup &guards, int king, Intent policy, int ply) {
    const int opp = 1 - me;
    int head = -1, site = -1, best = 0;
    for (int i = 0; i < invaders.count; ++i) {
        int u = invaders.cells[i];
        if (side(u) != me || strength(u) < 5)
            continue;
        int distance = md(u, king);
        if (distance > 7 && producers.empty())
            continue;
        bool seen = false;
        around(u, 1, [&](int v) { seen |= side(v) == opp; });
        if (!seen)
            continue;
        auto inspect = [&](int c, int d) {
            if (d > 7 || side(c) != opp)
                return;
            int need = strength(u) - d - strength(c) - ((t + ply + d - 1) / 2 - (t + ply) / 2);
            if (need <= 0)
                return;
            int urgency = std::min(30, need) + 35 / (d + 1) + (c == king ? 15 : 0);
            if (urgency > best) {
                best = urgency;
                head = u;
                site = c;
            }
        };
        inspect(king, distance);
        for (int c : producers)
            inspect(c, md(u, c));
    }
    if (head < 0)
        return {};
    int left = md(head, site);
    if (policy == Intent::Border && left > 4)
        return {};
    Move answer;
    float high = 0;
    for (int i = 0; i < guards.count; ++i) {
        int u = guards.cells[i];
        if (side(u) != opp || strength(u) < 2 || md(u, site) > left + 1)
            continue;
        for (int v : adj[u]) {
            if (!open(v))
                continue;
            float merit = 0;
            if (v == head && (u != king || strength(u) > strength(v) + 1))
                merit = 80 + std::min(60, strength(u) - 1);
            else if (u != site && u != king && side(v) == opp && md(u, site) <= left &&
                     md(v, site) < md(u, site))
                merit = std::min(60, strength(u) - 1) / (1.f + md(v, site));
            if (merit > high) {
                high = merit;
                answer = {u, v};
            }
        }
    }
    return answer;
}

// A mutual capture swaps the two empires. Armies outside the two
// generals change hands at half strength rounded up (native rules).
float swapValue(Move a, Move b, int general) const {
    auto sent = [&](Move m) { return m.half ? strength(m.a) / 2 : strength(m.a) - 1; };
    int our = sent(a), their = sent(b);
    int balance = our - strength(general) + (b.a == general ? their : 0) - their + strength(home) -
                  (a.a == home ? our : 0);
    int yield = 0;
    for (int c = 0; c < n; ++c) {
        if (c == home || c == general || side(c) < 0)
            continue;
        int sign = side(c) == me ? -1 : 1;
        int g = strength(c) - (c == a.a ? our : 0) - (c == b.a ? their : 0);
        balance += sign * ((g + 1) / 2);
        yield += sign * (1 + 25 * (tile[c].kind == 1));
    }
    return std::clamp(.45f * balance + .65f * yield, -80.f, 80.f);
}

// Score the part of the production horizon not yet settled in simulate().
// Mobile value is based on the best surviving column, not total army.
float futureValue(const Lineup &blue, const Lineup &red, int general, int turns, float land, float cities,
                  float info) const {
    int end = std::max(t + turns, objective.deadline);
    int payouts = end / 50 - (t + turns) / 50;
    int income = end / 2 - (t + turns) / 2;
    float benefit = land * (.38f * payouts * objective.landPrice) + cities * (.52f * income) + 12 * info;
    auto arrivalValue = [&](const Lineup &team, int p, const Grid<int> &dist, int goal) {
        float high = 0;
        for (int j = 0; j < team.count; ++j) {
            int u = team.cells[j], d = dist[u];
            if (side(u) != p || strength(u) < 3 || d > 22)
                continue;
            float edge = strength(u) - 1.5f * d;
            if (side(goal) != p)
                edge -= .55f * strength(goal);
            high = std::max(high, std::min(50.f, edge) / (1 + .13f * d));
        }
        return high;
    };
    float oursAtGoal = arrivalValue(blue, me, objective.distance, objective.target);
    float rivalAtHome = arrivalValue(red, 1 - me, base, home);
    // Enemy hypotheses affect risk, never the chosen target.
    if (general != objective.target && !hostile(objective.target))
        oursAtGoal *= .65f;
    return benefit + .46f * oursAtGoal - (.53f + .35f * objective.risk) * rivalAtHome;
}

// Beam over primitive orders. The lanes protect qualitatively different
// continuations from a single high-scoring rush. A child can move another
// unit or change purpose on *any* step. All branches use one common clock.
static constexpr int kinds = int(Play::Count), shortSteps = 8;
struct BranchPlan {
    std::array<Move, shortSteps> path{};
    int size = 0, pin = -1;
    float land = 0, info = 0, cost = 0, progress = 0, relief = 0, assets = 0;
    bool covered = false, diverted = false, decoy = false;
    float rank = -1e8f;
    std::vector<Move> orders() const { return {path.begin(), path.begin() + size}; }
};
using Alternatives = std::array<BranchPlan, kinds>;

float reveals(const BranchPlan &branch, int v) const {
    if (vision[v] <= 0)
        return 0;
    float gain = 0;
    around(v, 1, [&](int c) {
        if (mass[c] <= 0)
            return;
        for (int i = 0; i < branch.size; ++i) {
            int u = branch.path[i].b;
            if (std::abs(c % w - u % w) <= 1 && std::abs(c / w - u / w) <= 1)
                return;
        }
        gain += mass[c];
    });
    return gain;
}

Alternatives searchOrders(Move normal, const Battle &red, bool alarm) {
    constexpr int width = 2 * kinds;
    std::array<BranchPlan, width> beam{};
    int count = 1;
    Alternatives result{};
    int paid = 50 - t % 50;
    int reach = alarm ? red.route.length : INF;
    int aggressor = alarm ? red.route.cell[0] : danger;
    auto &dist = objective.distance;

    // Root actions include both isolated border units and interior stacks.
    // Once a transfer is made the new source is always eligible to move.
    std::vector<std::pair<float, int>> seeds;
    for (int u : units) {
        float key = std::min(48, pop(u)) - .65f * std::min(20, dist[u]);
        if (aggressor >= 0)
            key += std::max(0, 8 - md(u, aggressor));
        for (int v : adj[u])
            if (open(v) && !own(v) && pop(u) > defense[v] + 1)
                key += hostile(v) ? 6 : 1;
        if (u == normal.a || u == last.b || u == home)
            key += 50;
        seeds.emplace_back(-key, u);
    }
    int keep = std::min(13, int(seeds.size()));
    std::partial_sort(seeds.begin(), seeds.begin() + keep, seeds.end());
    if (!keep)
        return result;
    for (int step = 0; step < shortSteps && count; ++step) {
        std::array<BranchPlan, width> next{};
        for (int i = 0; i < count; ++i) {
            const auto &p = beam[i];
            if (!replayOrders(p.path.data(), p.size))
                continue;
            std::array<int, 13 + shortSteps> active{};
            int sources = 0;
            for (int k = 0; k < keep; ++k)
                active[sources++] = seeds[k].second;
            for (int k = 0; k < p.size; ++k) {
                int c = p.path[k].b;
                if (std::find(active.begin(), active.begin() + sources, c) == active.begin() + sources)
                    active[sources++] = c;
            }
            for (int j = 0; j < sources; ++j) {
                int u = active[j], g = strength(u);
                if (side(u) != me || g < 2)
                    continue;
                for (int v : adj[u]) {
                    if (!open(v) || (p.size == 0 && last.a == v && last.b == u && v != home && own(v)))
                        continue;
                    bool ally = side(v) == me, foe = side(v) == 1 - me, finish = foe && tile[v].kind == 2;
                    if (!ally && g <= strength(v) + 1)
                        continue;
                    bool back = false;
                    for (int k = 0; k < p.size; ++k)
                        if (p.path[k].a == v && p.path[k].b == u)
                            back = true;
                    if (back && v != home)
                        continue;
                    int progress = std::clamp(dist[u] - dist[v], -1, 1);
                    bool reinforce = ally && base[v] < base[u] && (alarm || aggressor >= 0);
                    if (ally && !reinforce && (progress < 0 || (strength(v) == 1 && g < 5)))
                        continue;
                    int risk = 0;
                    for (int c : adj[v])
                        if (c >= 0 && side(c) == 1 - me)
                            risk = std::max(risk, strength(c) - 1);
                    int variants = (g >= 7 && (!ally || u == home) && step < 4) ? 2 : 1;
                    for (int half = 0; half < variants; ++half) {
                        int sent = half ? g / 2 : g - 1;
                        int force = sent + (ally ? strength(v) : -strength(v));
                        if (force < 1 || (step == 0 && risk >= force && !finish && !reinforce && !foe))
                            continue;
                        if (u == home && !finish && (g - sent < threat[u] || (alarm && !foe && !half)))
                            continue;
                        if (!step && u != home && threat[u] >= g && !foe && !reinforce)
                            continue;
                        BranchPlan q = p;
                        q.path[q.size++] = {u, v, bool(half)};
                        const float now = 1.f / (1.f + .06f * step);
                        if (!ally) {
                            q.land += now * (foe ? 2 : 1) * (step < paid ? 1.12f : 1.f);
                            q.info += reveals(p, v);
                            if (foe && tile[v].kind == 1)
                                q.assets += 28 * now;
                            if (finish)
                                q.assets += 240;
                        }
                        q.cost +=
                            now * (.22f + (risk >= force && !finish ? .62f * std::min(force, 18) : 0.f) +
                                   (u == home ? .12f * std::min(30, sent) : 0.f));
                        q.progress += now * progress * unit(force / 13.f);
                        if (reinforce || (foe && v == aggressor)) {
                            float relief = std::min(sent, 40) / (1.f + base[v]);
                            if (v == aggressor)
                                relief = std::min(40, sent) * .9f;
                            q.relief = std::max(q.relief, relief);
                            q.covered |=
                                v == home || v == aggressor || (alarm && step + 1 + base[v] <= reach);
                        }
                        bool seen = foe || enemy[v] <= 1;
                        bool check = seen && force > 5 && dist[v] <= 8 &&
                                     force > dist[v] + std::min(15, defense[objective.target]);
                        if (u == p.pin) {
                            q.pin = -1;
                            q.diverted = q.decoy = false;
                        }
                        if (check && q.pin < 0) {
                            q.pin = v;
                            q.decoy = bool(half);
                        } else if (q.pin >= 0 && md(q.pin, v) >= 3 && side(q.pin) == me &&
                                   strength(q.pin) > 4)
                            q.diverted = true;
                        bool elsewhere = aggressor >= 0 && md(v, aggressor) > 4;
                        bool trade = elsewhere && (alarm || tile[v].kind || base[aggressor] <= 10);

                        float earn = q.land * objective.landPrice + q.assets + 17 * q.info - q.cost;
                        float push =
                            1.35f * q.progress + .14f * std::min(50, force) - .33f * std::min(22, dist[v]);
                        float holding = q.relief * (alarm ? 1.1f : .45f);
                        auto offer = [&](Play role, float score, bool ready) {
                            int lane = int(role), slot = lane * 2;
                            // Keep distinct opening orders in the same lane.
                            if (!finish) {
                                if (next[slot].size && !sameOrder(next[slot].path[0], q.path[0]) &&
                                    score <= next[slot].rank)
                                    ++slot;
                                if (score > next[slot].rank) {
                                    if (slot == lane * 2 && next[slot].size &&
                                        !sameOrder(next[slot].path[0], q.path[0]))
                                        next[slot + 1] = next[slot];
                                    q.rank = score;
                                    next[slot] = q;
                                }
                            }
                            if (!ready)
                                return;
                            float rating = score / (3.f + q.size);
                            if (rating > result[lane].rank) {
                                q.rank = rating;
                                result[lane] = q;
                            }
                        };
                        offer(Play::Attack, .74f * earn + push, !ally && (q.progress > 0 || finish));
                        offer(Play::Expand, earn + .15f * push, !ally);
                        if (aggressor >= 0) {
                            offer(Play::Defend, holding + .3f * earn - .35f * step, q.covered);
                            if (q.covered)
                                offer(Play::Counter, holding + earn + push,
                                      p.covered && !ally && v != aggressor);
                            if (trade)
                                offer(Play::Trade, earn + .65f * push, foe);
                        }
                        if (q.pin >= 0) {
                            float leverage = std::min(25, q.pin == v ? force : strength(q.pin)) * .24f;
                            offer(Play::Pin, earn + leverage + (q.diverted ? 3 : 0), q.diverted && !ally);
                        }
                        if (q.decoy)
                            offer(Play::Feint, earn + .25f * push + (q.diverted ? 4 : 0),
                                  q.diverted && !ally && md(v, q.pin) >= 3);
                    }
                }
            }
        }
        count = 0;
        for (const auto &q : next) {
            if (!q.size)
                continue;
            bool duplicate = false;
            for (int j = 0; j < count; ++j)
                if (std::equal(q.path.begin(), q.path.begin() + q.size, beam[j].path.begin(), sameOrder)) {
                    duplicate = true;
                    break;
                }
            if (!duplicate)
                beam[count++] = q;
        }
    }
    return result;
}

bool canResume() const {
    if (sequence.path.empty() || sequence.next != t || sequence.goal != objective.target)
        return false;
    Move m = sequence.path.front();
    if (!valid(m) || !open(m.b) || threat[m.a] >= pop(m.a))
        return false;
    int amount = m.half ? pop(m.a) / 2 : pop(m.a) - 1;
    if (!own(m.b) && amount <= defense[m.b])
        return false;
    if (m.a == home && frontRunner.origin >= 0 && frontRunner.deficit + amount > 0)
        return false;
    return own(m.b) || amount - defense[m.b] > threat[m.b] || hostile(m.b);
}

// Combine the fast market of individual actions with longer supply lines
// and the shortest lethal continuations. Revisit the whole choice on contact.
Move decide(Move normal) {
    if (players != 2 || n > 800 || t < 50 || !own(home) || objective.target < 0 || focus < 0 ||
        focus == home || !valid(normal))
        return normal;
    if (hostile(normal.b) && tile[normal.b].kind == 2 && pop(normal.a) > pop(normal.b) + 1)
        return normal;
    bool departure = normal.a == home && pop(home) >= 12;
    bool remembered = hiddenStack >= 0 && base[hiddenStack] <= 14 && hiddenPower >= 14;
    bool incoming = frontRunner.deficit > 0 || (danger >= 0 && base[danger] <= 16) || remembered;
    bool clash = !kings.empty() && striker >= 0 && fromGoal[striker] <= 12 && pop(striker) > 9;
    bool learned = reaction.observed == t;
    bool urgency = departure || incoming || clash || learned;
    bool resume = canResume();
    if (!resume)
        sequence.path.clear();
    if (!urgency && t % 50 != 0 && t < sequence.review && sequence.goal == objective.target &&
        sequence.intruder == danger && choice.value < 8000 && purchase.moves.empty())
        return resume ? sequence.path.front() : normal;
    if (!urgency && (t < 75 || !purchase.moves.empty()))
        return normal;
    placeReserve(remembered);
    Battle red, blue;
    if (incoming || departure || clash)
        red.route = breach(worlds[0], home, 1 - me, base);
    bool concrete = red.route.length && tile[red.route.cell[0]].seen == t;
    bool approaching = red.route.length && red.route.length <= 19 &&
                       (concrete || (remembered && red.route.cell[0] == hiddenStack));
    int sent = departure ? (normal.half ? pop(home) / 2 : pop(home) - 1) : 0;
    bool alarm = approaching && red.route.edge + sent > 0;
    ColumnRun detour;
    if (alarm)
        detour = alternativeBreach(worlds[0], red.route, sent);
    if (!kings.empty() && tile[focus].kind == 2 && hostile(focus) && fromGoal[focus] == 0)
        blue.route = breach(worlds[2], focus, me, fromGoal);
    bool race = blue.route.length && blue.route.length <= 16 && blue.route.edge > 0;
    if (!alarm && choice.value >= 24000)
        return normal;
    if (!alarm && !race && (choice.value >= 8000 || !purchase.moves.empty()))
        return normal;
    if (alarm)
        red.support = mobilize(worlds[0], home, red.route);
    if (race)
        blue.support = mobilize(worlds[2], focus, blue.route);

    bool reconsider = alarm || race || learned || sequence.goal != objective.target ||
                      sequence.intruder != danger || t >= sequence.review || t % 50 == 0;
    if (!reconsider)
        return resume ? sequence.path.front() : normal;
    std::vector<Program> menu{committed(normal)};
    std::vector<Play> roles{Play::Attack};
    auto propose = [&](std::vector<Move> path, Play role) {
        if (path.empty() || !valid(path[0]))
            return;
        for (auto &plan : menu) {
            if (plan.moves.size() == path.size() &&
                std::equal(path.begin(), path.end(), plan.moves.begin(), sameOrder))
                return;
        }
        Intent intent = role == Play::Defend                                               ? Intent::Hold
                        : role == Play::Expand || role == Play::Pin || role == Play::Feint ? Intent::Border
                                                                                           : Intent::Drive;
        int leader = path.back().b;
        menu.push_back({std::move(path), intent, leader});
        roles.push_back(role);
    };
    if (resume)
        propose(sequence.path, sequence.purpose);
    if (race)
        propose(pathOrders(blue.route), Play::Attack);
    if (alarm) {
        propose(red.support.moves, Play::Defend);
        propose(intercept(red.route), Play::Defend);
        if (detour.length) {
            propose(intercept(detour), Play::Defend);
            propose(mobilize(worlds[0], home, detour).moves, Play::Defend);
        }
        // A smaller stack can still stop a rush. The hit on its source
        // resolves before a non-reciprocal departure, weakening either fork.
        int head = red.route.cell[0];
        for (int u : adj[head])
            if (own(u) && u != home && pop(u) > 1 && pop(u) <= pop(head) + 1)
                propose({{u, head}}, Play::Trade);
        if (departure && !normal.half)
            propose({{home, normal.b, true}}, Play::Defend);
        if (red.balance() < 0) {
            int count = gather(home, red.route.length);
            std::vector<Move> coverPath;
            int k = dp[home].cap;
            while (k && dp[home].value[k - 1] >= dp[home].value[k])
                --k;
            unpack(home, count, k, coverPath);
            propose(std::move(coverPath), Play::Defend);
        }
    }

    bool funding =
        !expedition.moves.empty() && t < expedition.due && sameOrder(normal, expedition.moves.front());
    bool decisionPoint = urgency || t % 50 >= 43;
    bool compare = alarm || race ||
                   (t >= 75 && decisionPoint && !funding && choice.value < 8000 && purchase.moves.empty());
    if (compare) {
        auto paths = searchOrders(normal, red, alarm);
        for (int i = 0; i < kinds; ++i)
            if (paths[i].size)
                propose(paths[i].orders(), Play(i));
        // Try the same flank orders before, across and after the
        // reinforcement deadline. A lost opening can make the profitable
        // prefix shorter than the available slack.
        if (alarm && !red.support.moves.empty() && red.support.slack >= 0) {
            const auto &relief = red.support.moves;
            auto schedule = [&](Play type, int firstCount) {
                auto &flank = paths[int(type)];
                if (!flank.size)
                    return;
                int cut = std::min(firstCount, flank.size);
                if (cut > red.support.slack)
                    return;
                // Do not strip the approaching column's path or commit
                // the troops on which the computed deadline depends.
                for (int j = 0; j < flank.size; ++j) {
                    Move m = flank.path[j];
                    if (m.a == home || m.b == home)
                        return;
                    for (auto r : relief)
                        if (m.a == r.a || m.a == r.b || m.b == r.a || m.b == r.b)
                            return;
                    for (int k = 0; k < red.route.length; ++k)
                        if (red.route.cell[k] == m.a || red.route.cell[k] == m.b)
                            return;
                }
                std::vector<Move> line(flank.path.begin(), flank.path.begin() + cut);
                line.insert(line.end(), relief.begin(), relief.end());
                line.insert(line.end(), flank.path.begin() + cut, flank.path.begin() + flank.size);
                if (replayOrders(line.data(), int(line.size())))
                    propose(std::move(line), cut == flank.size ? Play::Defend : Play::Counter);
            };
            for (auto type : {Play::Attack, Play::Expand, Play::Trade}) {
                schedule(type, 0);
                if (red.support.slack > 0)
                    schedule(type, red.support.slack);
                if (red.support.slack > 1 && paths[int(type)].size > 1)
                    schedule(type, 1);
            }
        }
    }
    const auto attack = pathOrders(red.route), alternate = pathOrders(detour);
    int turns = std::clamp(std::max(alarm ? red.route.length : 0, race ? blue.route.length : 0) + 3, 12,
                           forecastSteps);
    if (alarm)
        for (auto &plan : menu)
            turns = std::max(turns, std::min(forecastSteps, int(plan.moves.size())));
    float best = -1e9f;
    int selectedPlan = 0;
    bool directLoss = false, detourLoss = false;
    float belief = replyProbability();
    for (int i = 0; i < int(menu.size()); ++i) {
        auto &plan = menu[i];
        float mean = 0, worst = 1e9f;
        bool rejected = false;
        for (auto &world : worlds) {
            const std::vector<Move> *responsePlan = nullptr;
            if (world.reply == Intent::Drive && approaching)
                responsePlan = &attack;
            if (world.reply == Intent::Hold && race)
                responsePlan = &blue.support.moves;
            auto out = simulate(world, plan, turns, responsePlan, true);
            if (world.reply == Intent::Drive) {
                if (!i)
                    directLoss = out.terminal && out.debt > 0;
                // Do not pay for a better projection by conceding a forced loss.
                if (i && !directLoss && out.terminal && out.debt > 0) {
                    rejected = true;
                    break;
                }
            }
            auto worth = [](const Outcome &result) {
                float net =
                    result.value + result.beyond - std::min(24.f, .75f * result.debt) - 4.f * result.broken;
                return result.terminal ? net : std::clamp(net, -170.f, 170.f);
            };
            float value = worth(out);
            if (world.reply == Intent::Drive && !alternate.empty()) {
                auto fork = simulate(world, plan, turns, &alternate, true);
                if (!i)
                    detourLoss = fork.terminal && fork.debt > 0;
                if (i && !detourLoss && fork.terminal && fork.debt > 0) {
                    rejected = true;
                    break;
                }
                worst = std::min(worst, std::min(value, worth(fork)));
                value = .65f * value + .35f * worth(fork);
            }
            if (out.redirects) {
                auto ignore = simulate(world, plan, turns, responsePlan, true, false);
                // Only give credit for a diversion if a real reply changed
                // the outcome. Include the cost when the opponent ignores it.
                worst = std::min(worst, value);
                value = belief * value + (1 - belief) * worth(ignore);
                worst = std::min(worst, worth(ignore));
            }
            mean += world.weight * value;
            worst = std::min(worst, value);
        }
        if (rejected)
            continue;
        float risk = alarm && concrete ? .52f : .22f + .12f * objective.risk;
        float score = (1 - risk) * mean + risk * worst;
        if (!i)
            score += alarm || race ? 7.f : 5.f;
        else if (resume && sameOrder(plan.moves.front(), sequence.path.front()))
            score += 2.f;
        if (score > best) {
            best = score;
            selectedPlan = i;
        }
    }
    Move answer = menu[selectedPlan].moves.front();
    sequence = {};
    sequence.goal = objective.target;
    sequence.next = t;
    sequence.intruder = danger;
    sequence.review = t + (alarm || race ? 1 : 4);
    sequence.purpose = roles[selectedPlan];
    if (selectedPlan > 0) {
        sequence.path = std::move(menu[selectedPlan].moves);
        sequence.review = std::min(sequence.review, t + int(sequence.path.size()));
    }
    if (!sameOrder(normal, answer)) {
        orders.clear();
        prep = 0;
        episode = {};
        release = {};
        purchase = {};
    }
    return answer;
}
