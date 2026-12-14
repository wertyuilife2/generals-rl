// From the initial belief, sample shortest approaches to our general.
// A future attacker is revealed as soon as any of our holdings touches
// the 3x3 neighbourhood of its path. Compare complete openings by the
// warning they provide, including approaches away from the modal start.
static constexpr int corridors = 16;
using Marks = std::array<unsigned char, corridors>;
Grid<Marks> alertSpan{}, exitGain{};
bool sampledLanes = false;
void routesHome() {
    sampledLanes = players == 2 && n <= 800 && cursor == n && !origins.empty();
    if (!sampledLanes)
        return;
    std::fill_n(alertSpan.begin(), n, Marks{});
    std::fill_n(exitGain.begin(), n, Marks{});
    float cumulative = 0.f;
    int sampleId = 0;
    for (const auto &origin : origins) {
        cumulative += mass[origin.c];
        while (sampleId < corridors && cumulative >= (sampleId + .5f) / corridors) {
            int s = origin.c;
            if (base[s] >= INF) {
                sampledLanes = false;
                return;
            }
            for (int c = 0; c < n; ++c)
                exitGain[c][sampleId] =
                    static_cast<unsigned char>(std::clamp(base[s] - int(origin.dist[c]), 0, 13));
            int u = s, heading = 0;
            while (u != home) {
                around(u, 1, [&](int c) {
                    alertSpan[c][sampleId] =
                        std::max(alertSpan[c][sampleId], static_cast<unsigned char>(std::min(base[u], 13)));
                });
                int v = -1;
                for (int j = 0; j < 4; ++j) {
                    int z = adj[u][(sampleId + j + (u % 7)) % 4];
                    if (open(z) && base[z] == base[u] - 1) {
                        if (v < 0)
                            v = z;
                        if (z - u == heading && sampleId % 4 != 3) {
                            v = z;
                            break;
                        }
                    }
                }
                if (v < 0) {
                    sampledLanes = false;
                    return;
                }
                heading = v - u;
                u = v;
            }
            ++sampleId;
        }
    }
    sampledLanes = sampleId == corridors;
}
float laneScore(const std::array<int, 26> &land, int size) const {
    Marks spans{}, progress{};
    for (int i = 0; i < size; ++i) {
        int c = land[i];
        for (int j = 0; j < corridors; ++j) {
            spans[j] = std::max(spans[j], alertSpan[c][j]);
            progress[j] = std::max(progress[j], exitGain[c][j]);
        }
    }
    float result = 0;
    for (int j = 0; j < corridors; ++j)
        result += std::min(9, int(spans[j])) * 4.5f + progress[j] * 5.5f;
    return result / corridors;
}
