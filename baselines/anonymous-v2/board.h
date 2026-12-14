// Observation model for EklipZ's Human.exe. See LICENSE.txt.
#pragma once
#include "arena_policy.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace human {
using Ids = std::vector<int>;
// Bound each search by work performed. A process suspension must not change
// the decision for the same map, input history and seed. Related searches
// receive the same counter by reference, independent stages own their budget.
struct Work {
    int left = 0;
    bool empty() const { return left <= 0; }
    bool spend(int amount = 1) {
        if (left < amount) {
            left = 0;
            return false;
        }
        left -= amount;
        return true;
    }
};
constexpr int unreachable = 1000;
constexpr int maxPlayers = 8;
constexpr int cycle = 50;
inline int income(int start, int end) {
    return end / 2 - start / 2;
}

// The original map shuffles its adjacency lists with random.Random(seed).
// Use the integer-seeded MT19937 stream, including getrandbits rejection,
// so equal paths are visited in the same order on every C++ standard library.
class Random {
    std::array<uint32_t, 624> words{};
    int pos = 624;
    uint32_t next() {
        if (pos == 624) {
            for (int i = 0; i < 624; ++i) {
                uint32_t y = (words[i] & 0x80000000u) | (words[(i + 1) % 624] & 0x7fffffffu);
                words[i] = words[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
            }
            pos = 0;
        }
        uint32_t y = words[pos++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }

  public:
    explicit Random(uint64_t seed) {
        uint32_t key[] = {uint32_t(seed), uint32_t(seed >> 32)};
        words[0] = 19650218;
        for (int i = 1; i < 624; ++i)
            words[i] = 1812433253u * (words[i - 1] ^ (words[i - 1] >> 30)) + i;
        int i = 1, j = 0;
        auto increment = [&] {
            if (++i == 624) {
                words[0] = words[623];
                i = 1;
            }
        };
        for (int k = 0; k < 624; ++k) {
            words[i] = (words[i] ^ ((words[i - 1] ^ (words[i - 1] >> 30)) * 1664525u)) + key[j] + j;
            increment();
            if (++j == (key[1] ? 2 : 1))
                j = 0;
        }
        for (int k = 0; k < 623; ++k) {
            words[i] = (words[i] ^ ((words[i - 1] ^ (words[i - 1] >> 30)) * 1566083941u)) - i;
            increment();
        }
        words[0] = 0x80000000u;
    }
    int below(int bound) {
        int bits = 1;
        while ((1u << bits) <= unsigned(bound))
            ++bits;
        int value;
        do
            value = int(next() >> (32 - bits));
        while (value >= bound);
        return value;
    }
    template <class List> void shuffle(List &list) {
        for (int i = int(list.size()) - 1; i > 0; --i)
            std::swap(list[i], list[below(i + 1)]);
    }
    uint64_t bits64() {
        uint64_t low = next();
        return low | (uint64_t(next()) << 32);
    }
};

template <int N> struct Neighbors {
    std::array<int, N> ids{};
    int count = 0;
    int operator[](int i) const { return ids[i]; }
    int &operator[](int i) { return ids[i]; }
    const int *begin() const { return ids.data(); }
    const int *end() const { return begin() + count; }
    int size() const { return count; }
    void push_back(int v) { ids[count++] = v; }
};
struct Cell {
    Neighbors<4> neighbors;
    Neighbors<8> adjacent;
    int owner = -1, army = 0, seen = -1, firstSeen = -1, oldOwner = -1, oldArmy = 0;
    bool general = false, city = false, wall = false, obstacle = false, visible = false;
    bool seenEnemy = false;
    bool producer() const { return city || general; }
    bool openNeutral() const { return owner < 0 && !obstacle && !city; }
};
struct Move {
    int from = -1, to = -1;
    bool half = false;
    explicit operator bool() const { return from >= 0; }
    bool operator==(const Move &other) const {
        return from == other.from && to == other.to && half == other.half;
    }
};

struct Score {
    int army = 0, tiles = 0, cities = 0, prevArmy = 0, prevTiles = 0;
    bool alive = false;
    int standing() const { return army - tiles; }
    int producers() const { return cities + int(alive); }
    int revenue() const { return tiles + 25 * producers(); }
};
class Board {
    void geometry() {
        cells.resize(n);
        // init_grid_movable walks columns first. visibleTo is still being
        // constructed at this point, so only preceding tiles have added edges.
        for (int x = 0; x < w; ++x)
            for (int y = 0; y < h; ++y) {
                int c = y * w + x;
                auto &t = cells[c];
                int predecessors = 0;
                auto add = [&](int u, int v, bool diagonal = false) {
                    if (u < 0 || u >= w || v < 0 || v >= h)
                        return;
                    int dest = v * w + u;
                    t.adjacent.push_back(dest);
                    if (!diagonal)
                        t.neighbors.push_back(dest);
                    if (u < x || (u == x && v < y))
                        ++predecessors;
                };
                add(x - 1, y);
                add(x + 1, y);
                add(x, y - 1);
                add(x, y + 1);
                add(x - 1, y - 1, true);
                add(x + 1, y - 1, true);
                add(x - 1, y + 1, true);
                add(x + 1, y + 1, true);
                random.shuffle(t.adjacent);
                for (int j = predecessors; j > 1; --j)
                    random.below(j);
                random.shuffle(t.neighbors);
            }
        queue.resize(n);
    }

  public:
    int me, w = 0, h = 0, n = 0, players = 0, live = 0, tick = -1, home = -1;
    Random random;
    std::vector<Cell> cells;
    std::array<Score, maxPlayers> scores{};
    std::array<int, maxPlayers> generals{};
    Ids owned, mobile, hostiles, producers, neutralCities, homeDist, ownDist;
    mutable Ids queue;
    explicit Board(int seat, uint64_t seed) : me(seat), random(seed) { generals.fill(-1); }
    int manhattan(int a, int b) const { return std::abs(a % w - b % w) + std::abs(a / w - b / w); }
    bool mine(int i) const { return cells[i].owner == me; }
    bool enemy(int i) const { return cells[i].owner >= 0 && !mine(i); }
    bool ffa() const {
        int teams = 0;
        for (int p = 0; p < players; ++p)
            teams += scores[p].alive && scores[p].tiles > 3;
        return teams > 2;
    }
    int sent(Move m) const { return m.half ? cells[m.from].army / 2 : cells[m.from].army - 1; }
    bool legal(Move m) const {
        return m.from >= 0 && m.from < n && m.to >= 0 && m.to < n && mine(m.from) && cells[m.from].army > 1 &&
               manhattan(m.from, m.to) == 1 && !cells[m.to].wall;
    }
    int64_t encode(Move m) const {
        if (!legal(m))
            return 0;
        int dir;
        if (m.to / w != m.from / w)
            dir = m.to < m.from ? 0 : 2;
        else
            dir = m.to < m.from ? 3 : 1;
        return arena_move(m.from, dir, m.half);
    }
    // DistanceMapperImpl assigns a distance at the obstacle but does not expand it.
    void distances(const Ids &sources, Ids &dist, int radius = unreachable) const {
        dist.assign(n, unreachable);
        int tail = 0;
        for (int source : sources)
            if (source >= 0 && source < n && dist[source] != 0) {
                dist[source] = 0;
                queue[tail++] = source;
            }
        for (int head = 0; head < tail; ++head) {
            int c = queue[head], d = dist[c] + 1;
            if (d > radius)
                break;
            for (int v : cells[c].neighbors)
                if (dist[v] == unreachable) {
                    dist[v] = d;
                    if (!cells[v].obstacle)
                        queue[tail++] = v;
                }
        }
    }
    Ids distances(int source, int radius = unreachable) const {
        Ids dist;
        distances({source}, dist, radius);
        return dist;
    }
    int projected(int c, int steps) const {
        auto &t = cells[c];
        if (t.owner < 0)
            return t.army;
        return t.army + (tick + steps) / cycle - tick / cycle +
               (t.producer() ? income(tick, tick + steps) : 0);
    }
    void update(const ArenaObservation &o) {
        if (!n) {
            w = o.width;
            h = o.height;
            players = o.players;
            n = w * h;
            geometry();
        }
        int last = tick;
        bool topology = home != o.general_pos;
        home = o.general_pos;
        tick = int(o.tick);
        live = 0;
        for (int p = 0; p < players; p++) {
            auto &s = scores[p];
            s.prevArmy = s.army;
            s.prevTiles = s.tiles;
            s.army = int(o.total_army[p]);
            s.tiles = int(o.total_land[p]);
            if (o.total_cities[p] >= 0)
                s.cities = int(o.total_cities[p]);
            s.alive = o.alive[p] != 0;
            live += int(s.alive);
            if (!s.alive || (generals[p] >= 0 && o.visible[generals[p]] &&
                             (o.structure[generals[p]] != 2 || o.owner[generals[p]] != p)))
                generals[p] = -1;
        }
        owned.clear();
        mobile.clear();
        producers.clear();
        neutralCities.clear();
        hostiles.clear();
        std::array<int, maxPlayers> knownCities{}, active{}, fog{};
        for (int c = 0; c < n; c++) {
            Cell &t = cells[c];
            t.oldArmy = t.army;
            t.oldOwner = t.owner;
            bool oldObstacle = t.obstacle;
            bool revealedWall = t.firstSeen < 0 && o.visible[c] && o.terrain[c] == 1;
            t.visible = o.visible[c];
            if (t.visible) {
                t.owner = std::max(-1, int(o.owner[c]));
                t.army = std::max(0, int(o.army[c]));
                t.general = o.structure[c] == 2;
                t.city = o.structure[c] == 1;
                t.wall = o.terrain[c] == 1;
                t.seen = tick;
                if (t.firstSeen < 0)
                    t.firstSeen = tick;
                if (t.general && t.owner >= 0)
                    generals[t.owner] = c;
            } else if (t.seen < 0) {
                t.wall = o.fog_obstacles[c];
            } else if (t.owner >= 0) {
                if (t.owner == me || !scores[t.owner].alive) {
                    t.owner = -1;
                    t.army = 0;
                    if (t.general) {
                        t.general = false;
                        t.city = true;
                    }
                } else if (last >= 0) {
                    t.army += tick / cycle - last / cycle + (t.producer() ? income(last, tick) : 0);
                }
            }
            t.obstacle = t.wall || (t.city && t.owner < 0 && t.army > 0);
            topology |= oldObstacle != t.obstacle || revealedWall;
            if (t.city && t.owner >= 0)
                ++knownCities[t.owner];
            if (mine(c)) {
                owned.push_back(c);
                if (t.army > 1)
                    mobile.push_back(c);
                if (t.producer())
                    producers.push_back(c);
            } else if (enemy(c)) {
                t.seenEnemy = true;
                hostiles.push_back(c);
                (t.visible ? active : fog)[t.owner] += std::max(0, t.army - 1);
            } else if (t.city)
                neutralCities.push_back(c);
        }
        // Enemy city counts are normally hidden (-1). In a duel both sides
        // lose the same number in combat. Subtract the land tick and the
        // known loss on our side to isolate the opponent's producer income.
        for (int p = 0; p < players; p++)
            if (o.total_cities[p] < 0 && scores[p].alive) {
                auto &score = scores[p];
                if (tick > 0 && last == tick - 1 && tick % 2 == 0) {
                    auto delta = [&](const Score &s) {
                        return s.army - s.prevArmy - (tick % cycle ? 0 : s.tiles);
                    };
                    int growth = delta(score);
                    if (live == 2 && p != me)
                        growth += scores[me].producers() - delta(scores[me]);
                    if (growth > 0 && growth <= score.producers() + 1 && growth <= score.tiles)
                        score.cities = growth - 1;
                }
                score.cities = std::max(score.cities, knownCities[p]);
            }
        // A stack arriving from the fog may have emptied its old square.
        // Do not count both copies or credit an unseen producer with more
        // troops than the public totals leave unaccounted for.
        for (int c : hostiles) {
            auto &t = cells[c];
            if (t.visible || t.army <= 1)
                continue;
            int p = t.owner;
            int free = std::max(0, scores[p].standing() - active[p]);
            if (free < fog[p])
                t.army = 1 + int(int64_t(t.army - 1) * free / fog[p]);
        }
        if (generals[me] >= 0 && generals[me] != home)
            cells[generals[me]].general = false;
        generals[me] = home;
        // Revealed mountains leave the map client's movement graph. Fog
        // obstacle hints stay in the graph and can be revealed as cities.
        if (topology) {
            for (Cell &t : cells) {
                auto &list = t.neighbors;
                int count = 0;
                for (int v : list)
                    if (!(cells[v].visible && cells[v].wall))
                        list[count++] = v;
                list.count = count;
            }
            distances({home}, homeDist);
        }
        distances(owned, ownDist);
    }
};
} // namespace human
