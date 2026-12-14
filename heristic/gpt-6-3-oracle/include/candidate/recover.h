// If early contact cuts a branch, solve the remaining orders to the
// very first payout. No neutral purchases or fog redistributions occur
// here. Each node represents the cells we would own after its orders.
bool rebuildOpening() {
    if (players != 2 || n > 800 || t < 20 || t >= 50 || !own(home) || !kings.empty() || ours.size() > 25)
        return false;
    for (int e : them)
        if (tile[e].seen == t && base[e] <= pop(e) + 1 && pop(e) >= 4)
            return false;
    constexpr int width = 28;
    struct Prefix {
        std::array<int, 26> pos{}, count{};
        std::array<Move, 30> line{};
        int size = 0;
        float gain = 0, rank = 0;
        std::uint64_t key = 0;
    };
    Prefix initial{};
    initial.size = 1;
    initial.pos[0] = home;
    initial.count[0] = pop(home);
    for (int c : ours)
        if (c != home) {
            initial.pos[initial.size] = c;
            initial.count[initial.size++] = pop(c);
        }
    std::array<Prefix, width> beam{}, next{};
    beam[0] = initial;
    int count = 1;
    Grid<int> index;
    std::fill_n(index.begin(), n, -1);
    auto hash = [](int c, int g) {
        std::uint64_t key = std::uint64_t(c) * 97 + g + 1;
        key *= 0x9e3779b97f4a7c15ull;
        key = (key ^ (key >> 29)) * 0xbf58476d1ce4e5b9ull;
        return key ^ (key >> 31);
    };
    for (int i = 0; i < 50 - t; ++i) {
        int filled = 0;
        for (int j = 0; j < count; ++j) {
            const auto &p = beam[j];
            for (int z = 0; z < p.size; ++z)
                index[p.pos[z]] = z;
            auto place = [&](int origin, int into, int at, int left, float gain, float rank) {
                int u = origin < 0 ? -1 : p.pos[origin];
                if (filled == width && rank <= next.back().rank)
                    return;
                std::uint64_t key = p.key;
                if (u >= 0) {
                    key ^= hash(u, p.count[origin]) ^ hash(u, 1) ^ hash(into, left);
                    if (at >= 0)
                        key ^= hash(into, p.count[at]);
                }
                if ((t + i + 1) % 2 == 0) {
                    int g = u == home ? 1 : into == home ? left : p.count[0];
                    key ^= hash(home, g) ^ hash(home, g + 1);
                }
                int spot = -1;
                for (int z = 0; z < filled; ++z)
                    if (next[z].key == key) {
                        if (rank <= next[z].rank)
                            return;
                        spot = z;
                        break;
                    }
                if (spot < 0)
                    spot = filled < width ? filled++ : width - 1;
                while (spot > 0 && next[spot - 1].rank < rank) {
                    next[spot] = next[spot - 1];
                    --spot;
                }
                auto &q = next[spot];
                q = p;
                if (u >= 0) {
                    if (at < 0) {
                        at = q.size++;
                        q.pos[at] = into;
                    }
                    q.count[origin] = 1;
                    q.count[at] = left;
                }
                q.count[0] += (t + i + 1) % 2 == 0;
                q.line[i] = {u, into};
                q.rank = rank;
                q.gain = gain;
                q.key = key;
            };
            place(-1, -1, -1, 0, p.gain, p.gain);
            for (int z = 0; z < p.size; ++z) {
                int u = p.pos[z], g = p.count[z];
                if (g <= 1)
                    continue;
                for (int v : adj[u])
                    if (open(v)) {
                        int at = index[v];
                        bool ally = at >= 0;
                        if (!ally && p.size == 26)
                            continue;
                        if (ally && (t + i == 49 || (i && p.line[i - 1].a == v && p.line[i - 1].b == u)))
                            continue;
                        int left = g - 1 + (ally ? p.count[at] : -defense[v]);
                        if (left <= 0)
                            continue;
                        int exits = 0;
                        for (int e : adj[v])
                            exits += open(e) && index[e] < 0 && left > defense[e] + 1;
                        float gain = ally ? 0 : hostile(v) ? 1.94f : 1.f;
                        if (!ally)
                            gain += .022f * std::clamp(fromGoal[u] - fromGoal[v], -1, 1);
                        if (!i && threat[u] > 0 && !hostile(v))
                            gain -= 1.4f;
                        if (t + i < 49 && threat[v] > left)
                            gain -= .6f;
                        if (i && p.line[i - 1].b == u && !ally)
                            gain += .012f;
                        float future = .09f * std::min(3, exits);
                        if (!exits && left > 1 && t + i < 48)
                            future -= .4f;
                        if (!ally && v == book[t + i].b)
                            gain += .02f;
                        place(z, v, at, left, p.gain + gain, p.gain + gain + (t + i < 49 ? future : 0));
                    }
            }
            for (int z = 0; z < p.size; ++z)
                index[p.pos[z]] = -1;
        }
        if (!filled)
            return false;
        count = filled;
        std::copy_n(next.begin(), count, beam.begin());
    }
    const auto &best = beam[0];
    if (best.gain <= 0)
        return false;
    for (int k = t; k < 50; ++k)
        book[k] = best.line[k - t];
    return true;
}
