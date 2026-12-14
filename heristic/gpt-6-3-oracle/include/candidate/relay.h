// Grade staging and running pickups in the same units. The first
// contact and the next land payment constrain different parts of a march.
float launchValue(int force, int joined, int extra, int lossesOnPath, int staging, int distance, int contact,
                  int left, float reveal) const {
    int eta = staging + distance;
    float free = std::max(0.f, pressure + .5f * eta - rival.expansion * (staging + contact));
    float required = std::min(75.f, 5.f + free * (.26f + .3f * rival.concentration));
    float payoff = unit((force + joined + extra - lossesOnPath) / required);
    return .42f * payoff + 1.5f * reveal + force + .85f * extra + .4f * joined - .24f * eta - .65f * contact -
           .33f * lossesOnPath - 1.5f * std::max(0, eta - left + 2);
}
// A march pays for every step along its spine. Attach nearby supply
// trees to the first reachable meeting points, never counting any cell
// on the spine as a donor a second time.
Grid<int> rendezvous;
struct Spine {
    std::array<int, 51> cell{};
    int size = 0;
};
int buildSupplyForest(const Spine &path, int budget) {
    std::vector<int> roots;
    for (int i = 0; i < path.size; ++i)
        if (own(path.cell[i]))
            roots.push_back(path.cell[i]);
    int count = std::min(384, flood(layer, roots, true));
    int root = path.cell[0];
    int end = 1;
    auto &r = dp[root];
    r.value[0] = r.cap = r.depth = 0;
    r.hasHome[0] = false;
    for (int i = int(roots.size()); i < count; ++i) {
        int c = queue[i];
        if (layer[c] > budget)
            break;
        auto &a = dp[c];
        a.depth = layer[c];
        a.cap = 0;
        a.value[0] = threat[c] >= pop(c) ? 0 : pop(c) - 1;
        a.hasHome[0] = c == home;
        int merit = -1000000000, best = -1;
        for (int v : adj[c])
            if (own(v) && layer[v] < a.depth) {
                int score = 2 * std::min(200, pop(v)) + (v == home ? 500 : 0) - std::min(100, base[v]);
                if (score > merit) {
                    best = v;
                    merit = score;
                }
            }
        rendezvous[c] = best;
        a.parent = layer[best] ? best : root;
        queue[end++] = c;
    }
    mergeBranches(end, budget);
    return end;
}

bool loadForest(int count, int k, std::vector<Move> &line) {
    for (int i = 0; i < count; ++i)
        selected[queue[i]] = -1;
    selected[queue[0]] = k;
    for (int i = 1; i < count; ++i) {
        int c = queue[i], &cost = selected[dp[c].parent];
        if (cost <= 0)
            continue;
        int used = dp[c].take[cost];
        cost -= used;
        selected[c] = used - 1;
    }
    // A producer can grow while a detached branch is being collected.
    // Send it as late as the dependency order permits.
    for (int i = count - 1; i > 0; --i) {
        int u = queue[i];
        if (selected[u] < 0)
            continue;
        int priority = std::max(selected[u], u == home ? 2 : tile[u].kind ? 1 : 0);
        selected[u] = priority;
        int v = dp[u].parent;
        selected[v] = std::max(selected[v], priority);
    }
    line.clear();
    for (int rank = 0; rank <= 2; ++rank)
        for (int i = count - 1; i > 0; --i) {
            int u = queue[i];
            if (selected[u] == rank)
                line.push_back({u, rendezvous[u]});
        }
    return int(line.size()) == k;
}

// All donors act before the moving column, with visits to the general
// and cities credited at the instant they depart. An exposed edge that
// cannot be crossed makes all support beyond it unavailable.
void timeColumn(const Spine &path, int left, float &high, Expedition &wave) {
    int length = path.size - 1;
    if (length < 1 || length > 50)
        return;
    int leg = 0;
    while (leg < length && own(path.cell[leg + 1]))
        ++leg;
    if (leg == length)
        return;
    int gate = path.cell[leg], goal = path.cell[length], distance = length - leg;
    int until = std::min({40 - leg, 50 - length, left - std::min(distance, 15) + 1 - leg});
    if (until < 0)
        return;
    int contact = std::min(distance, enemy[gate]);
    int count = buildSupplyForest(path, until);
    float reveal = 0;
    int cost = 0, joined = 0;
    for (int j = leg + 1; j <= length; ++j) {
        int v = path.cell[j];
        cost += own(v) ? 0 : 1 + defense[v];
        joined += own(v) ? pop(v) - 1 : 0;
        reveal += discounted(newlyVisible(path.cell.data(), j, v), j - leg);
    }
    int start = path.cell[0];
    const auto &row = dp[start];
    std::vector<Move> schedule;
    Grid<int> balance;
    for (int k = 0; k <= row.cap; ++k) {
        if (k > 0 && row.value[k] <= row.value[k - 1])
            continue;
        if (!loadForest(count, k, schedule))
            continue;
        for (int i = 1; i <= length; ++i)
            schedule.push_back({path.cell[i - 1], path.cell[i]});
        for (auto m : schedule) {
            balance[m.a] = own(m.a) ? pop(m.a) : -defense[m.a];
            balance[m.b] = own(m.b) ? pop(m.b) : -defense[m.b];
        }
        int departure = k + leg;
        int power = 0, extra = 0;
        bool passed = true;
        for (int i = 0; i < k + length; ++i) {
            Move m = schedule[i];
            int force = balance[m.a] + (own(m.a) ? growth(m.a, i) : 0);
            if (i == departure)
                power = force;
            if (force <= 1) {
                passed = false;
                break;
            }
            if (i >= departure && i < k + length - 1 && own(m.b))
                extra += balance[m.b] - pop(m.b);
            balance[m.b] += force - 1;
        }
        if (!passed || power < 14 || power <= contact + 5)
            continue;
        float grade = launchValue(power, joined, extra, cost, departure, distance, contact, left, reveal);
        if (grade <= high || !valid(schedule.front()))
            continue;
        high = grade;
        wave.due = t + departure;
        wave.next = t;
        wave.goal = goal;
        wave.moves = schedule;
    }
}

void relayOptions(const std::vector<int> &gates, int goal, int left, float &high, Expedition &wave) {
    Grid<int> friendly;
    flood(friendly, {home}, true);
    for (int s : gates) {
        Spine p;
        int distance = friendly[s];
        if (distance > 24 || distance + route[s] > 50)
            continue;
        p.size = distance + 1;
        p.cell[distance] = s;
        for (int j = distance; j > 0; --j) {
            int best = -1000000000;
            for (int v : adj[p.cell[j]])
                if (own(v) && friendly[v] == j - 1) {
                    int score = std::min(pop(v), 500) - threat[v];
                    if (score > best) {
                        best = score;
                        p.cell[j - 1] = v;
                    }
                }
        }
        bool cycle = false;
        for (int c = link[s]; c >= 0; c = link[c]) {
            if (own(c) && std::find(p.cell.begin(), p.cell.begin() + p.size, c) != p.cell.begin() + p.size) {
                cycle = true;
                break;
            }
            p.cell[p.size++] = c;
        }
        if (!cycle && p.cell[p.size - 1] == goal)
            timeColumn(p, left, high, wave);
    }
    std::vector<int> starts;
    for (int c : units)
        if (c != home && pop(c) > 5 && threat[c] < pop(c) && route[c] < 49)
            starts.push_back(c);
    auto merit = [&](int c) { return pop(c) - route[c]; };
    std::sort(starts.begin(), starts.end(), [&](int a, int b) { return merit(a) > merit(b); });
    if (starts.size() > 4)
        starts.resize(4);
    if (route[home] <= 50)
        starts.push_back(home);
    for (int c : starts) {
        Spine p;
        for (int v = c; v >= 0; v = link[v])
            p.cell[p.size++] = v;
        timeColumn(p, left, high, wave);
    }
}
