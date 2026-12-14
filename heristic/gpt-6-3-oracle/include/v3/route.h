// Check a proposed schedule against the observed board and production
// clock. Enemy interference is assessed separately by the joint rollout.
bool replayOrders(const Move *line, int count) {
    for (int c = 0; c < n; ++c)
        local[c] = {tile[c].side, defense[c]};
    for (int i = 0; i < count; ++i) {
        Move m = line[i];
        if (side(m.a) != me || strength(m.a) < 2)
            return false;
        apply(m, me);
        if (side(m.b) != me)
            return false;
        if ((t + i + 1) % 2 == 0) {
            ++local[home].force;
            for (int c : kings)
                ++local[c].force;
            for (int c : producers)
                if (side(c) >= 0)
                    ++local[c].force;
        }
        if ((t + i + 1) % 50 == 0)
            for (int c = 0; c < n; ++c)
                if (side(c) >= 0)
                    ++local[c].force;
    }
    return true;
}

// Optimise the number of orders required to deliver the column. Compare
// launching now, launching during the rally and waiting for every transfer.
// We replay each prefix on its own board. Nodes along the march cannot be
// revisited and a stack sent in the prefix cannot be collected a second time.
void shortenExpedition(Expedition &wave) {
    constexpr int limit = 24, width = 22;
    int k = wave.due - t, goal = wave.goal;
    if (k < 1 || goal < 0 || wave.moves.empty() || wave.moves.back().b != goal || objective.target != goal ||
        int(wave.moves.size()) > 48)
        return;
    const auto &dist = objective.distance;
    const auto initial = wave.moves;
    int deadline = int(initial.size());
    bool succeeds = replayOrders(initial.data(), deadline);
    // Require comparable strength on arrival. Arriving with less than the
    // defender can mobilise is an expensive way to save a single order.
    int goalForce = std::min(95, 5 + int((.26f + .3f * rival.concentration) * pressure));
    int need = succeeds ? std::max(1, std::min(goalForce, strength(goal))) : 5;
    struct March {
        std::array<int, limit + 1> cells{};
        int force = 0;
        float gain = 0, score = 0;
    };
    auto better = [](const March &a, const March &b) { return a.score > b.score; };
    int best = deadline + int(!succeeds);
    float pathValue = -1e9f;
    int priorCut = -1;
    for (int cut : {0, k / 2, k}) {
        if (cut == priorCut || best <= cut + 1 || !replayOrders(initial.data(), cut))
            continue;
        priorCut = cut;
        std::array<March, width> paths{};
        std::array<March, 4 * width> next{};
        int count = 0;
        for (int j = 1; j <= limit && cut + j <= (succeeds ? deadline - 1 : deadline) && cut + j <= best;
             ++j) {
            int generated = 0;
            for (int i = 0; i < (j == 1 ? int(ours.size()) : count); ++i) {
                March start;
                if (j == 1) {
                    int u = ours[i];
                    if (strength(u) < 3 || dist[u] >= best - cut + 1 || threat[u] >= strength(u))
                        continue;
                    if (u == home && (keepGarrison() || frontRunner.deficit + strength(home) - 1 > 0))
                        continue;
                    start.cells[0] = u;
                    start.force = strength(u);
                }
                const auto &path = j == 1 ? start : paths[i];
                int root = path.cells[0], u = path.cells[j - 1];
                for (int v : adj[u]) {
                    if (!open(v) || v == home || dist[v] + j + cut > best || dist[v] + j > dist[root] + 4 ||
                        std::find(path.cells.begin(), path.cells.begin() + j, v) != path.cells.begin() + j)
                        continue;
                    bool ally = side(v) == me;
                    int guard = strength(v) + (side(v) < 0 ? 0 : growth(v, cut + j - 1) - growth(v, cut));
                    int force = path.force - 1 + (ally ? guard : -guard);
                    if (force < 1 || (j == 1 && force <= threat[v]))
                        continue;
                    float gain = path.gain +
                                 (ally         ? 0
                                  : hostile(v) ? 2
                                               : 1) +
                                 10 * newlyVisible(path.cells.data(), j, v);
                    if (v == goal) {
                        float score = gain + .3f * std::min(force, 90);
                        if (force < need || (cut + j == best && score <= pathValue))
                            continue;
                        // An early launch must actually pick up every
                        // branch it paid to assemble. Trace dependencies
                        // backwards from the proposed departure route.
                        bool useful = true;
                        for (int x = cut - 1; x >= 0 && useful; --x) {
                            int dest = initial[x].b;
                            useful = std::find(path.cells.begin(), path.cells.begin() + j, dest) !=
                                     path.cells.begin() + j;
                            for (int y = x + 1; y < cut && !useful; ++y)
                                useful = initial[y].a == dest;
                        }
                        if (!useful)
                            continue;
                        best = cut + j;
                        pathValue = score;
                        wave.moves.assign(initial.begin(), initial.begin() + cut);
                        for (int r = 1; r < j; ++r)
                            wave.moves.push_back({path.cells[r - 1], path.cells[r]});
                        wave.moves.push_back({u, v});
                        wave.due = t + cut;
                        continue;
                    }
                    force += growth(v, cut + j) - growth(v, cut + j - 1);
                    if (force <= 1 || j == limit)
                        continue;
                    if (generated == int(next.size())) {
                        std::nth_element(next.begin(), next.begin() + width, next.end(), better);
                        generated = width;
                    }
                    auto &candidate = next[generated++];
                    candidate = path;
                    candidate.cells[j] = v;
                    candidate.force = force;
                    candidate.gain = gain;
                    candidate.score = std::min(90, force) * .65f + gain - 2.f * dist[v];
                }
            }
            if (!generated)
                break;
            count = std::min(generated, width);
            if (generated > width)
                std::nth_element(next.begin(), next.begin() + width, next.begin() + generated, better);
            std::copy_n(next.begin(), count, paths.begin());
        }
    }
}
