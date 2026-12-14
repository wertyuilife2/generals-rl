#pragma once
#include "board.h"
#include <bitset>
#include <unordered_map>

namespace human {
struct Plan {
    std::vector<Move> moves;
    int delay = 0, force = 0, enemy = 0, neutral = 0;
    double economy = 0.;
    int duration() const { return delay + int(moves.size()); }
    Move first() const { return moves.empty() || delay > 0 ? Move{} : moves.front(); }
    // FlowExpansion passes ITERATIVE_EXPANSION_EN_CAP_VAL as the solver's
    // multiplier. Its auxiliary integer scores are for the MKCP fallback.
    // Match Python's round-to-nearest-even without depending on the host's
    // current floating point rounding mode.
    int value() const {
        double scaled=2.05*economy;
        int base=int(std::floor(scaled));
        double part=scaled-base;
        return base+int(part>.5 || (part==.5 && base%2!=0));
    }
};

// GatherCaptureGroupKnapsacker: maximize integer utility within the turn
// budget with at most one plan using each tile. A grouped knapsack relaxes
// cross-group conflicts. Branch on retaining or excluding a contested plan.
// The objective and conflicts follow the CP-SAT formulation. Multiple
// optimal solutions can still be returned in a different order by CP-SAT.
class PlanSolver {
    struct Option {
        int index, turns, value;
        Ids tiles;
    };
    std::vector<Option> options;
    std::vector<Ids> groups;
    Ids marks, order, disabled, selection, incumbent, values, choices;
    int capacity = 0, score = 0;
    Work stop;
    // The overlap graph is usually several separate border regions. For
    // each component keep the best score at each attainable duration,
    // combining independent components by knapsack convolution. Branching
    // on a shared tile can separate more components deeper in the search.
    static constexpr int limit=256;
    using Mask=std::bitset<limit>;
    struct Choice {
        int value=0;
        Mask items;
    };
    using Curve=std::vector<Choice>;
    std::vector<Mask> conflict;
    std::unordered_map<Mask,Curve> cache;
    int left=0;
    bool complete=true;
    Curve combine(const Curve &a,const Curve &b) const {
        int last=std::min(capacity,int(a.size()+b.size())-2);
        Curve result(last+1);
        for(int i=0;i<int(a.size());++i) {
            if(i && !a[i].value)continue;
            for(int j=0;j<int(b.size()) && i+j<=last;++j) {
                if(j && !b[j].value)continue;
                int score=a[i].value+b[j].value;
                if(score>result[i+j].value)
                    result[i+j]={score,a[i].items|b[j].items};
            }
        }
        return result;
    }
    // A replacement consuming no more time and blocking no additional
    // option is safe. For interchangeable variables keep the later index.
    void prune(Mask &pool) const {
        for(int i=0;i<int(options.size());++i) {
            if(!pool[i])continue;
            const auto &x=options[i];
            auto domain=conflict[i]&pool;
            for(int j=int(options.size())-1;j>=0;--j) {
                if(i==j || !domain[j])continue;
                const auto &y=options[j];
                if(y.turns>x.turns || y.value<x.value)continue;
                auto other=conflict[j]&pool;
                if((other & ~domain).any())continue;
                if(domain==other && x.turns==y.turns && x.value==y.value && j<i)continue;
                pool.reset(i);
                break;
            }
        }
    }
    Curve resolve(Mask pool) {
        if(pool.none())return Curve(1);
        if(auto it=cache.find(pool);it!=cache.end())return it->second;
        if(left--<=0) {
            complete=false;
            return Curve(1);
        }
        int branch=-1,degree=-1;
        for(int i=0;i<int(options.size());++i)if(pool[i]) {
            int k=int((conflict[i]&pool).count());
            if(k>=degree) {
                degree=k;
                branch=i;
            }
        }
        Mask group,frontier;
        frontier.set(branch);
        while(frontier.any()) {
            group|=frontier;
            Mask next;
            for(int i=0;i<int(options.size());++i)
                if(frontier[i])next|=conflict[i];
            frontier=next&pool&~group;
        }
        Curve best;
        if(group!=pool) {
            auto a=resolve(group);
            if(!complete)return Curve(1);
            auto d=resolve(pool&~group);
            if(!complete)return Curve(1);
            best=combine(a,d);
        } else {
            auto remaining=resolve(pool&~conflict[branch]);
            if(!complete)return Curve(1);
            auto absent=pool;
            absent.reset(branch);
            best=resolve(absent);
            if(!complete)return Curve(1);
            const auto &pick=options[branch];
            int count=std::min(int(remaining.size()),capacity-pick.turns+1);
            if(int(best.size())<count+pick.turns)best.resize(count+pick.turns);
            for(int i=0;i<count;++i) {
                if(i && remaining[i].value==0)continue;
                auto &cur=best[i+pick.turns];
                if(cur.value<=remaining[i].value+pick.value) {
                    cur={remaining[i].value+pick.value,remaining[i].items};
                    cur.items.set(branch);
                }
            }
        }
        cache.emplace(pool,best);
        return best;
    }
    bool components(int tiles) {
        if(options.size()>limit)return false;
        int n=int(options.size());
        Mask pool;
        std::vector<Mask> owners(tiles);
        for(int i=0;i<n;++i) {
            pool.set(i);
            for(int c:options[i].tiles)owners[c].set(i);
        }
        conflict.assign(n,Mask{});
        for(int i=0;i<n;++i)
            for(int c:options[i].tiles)conflict[i]|=owners[c];
        prune(pool);
        cache.clear();
        complete=true;
        left=std::min(8192,stop.left*16);
        auto curve=resolve(pool);
        cache.clear();
        if(!complete)return false;
        auto best=std::max_element(curve.begin(),curve.end(),[](auto &a,auto &b){return a.value<b.value;});
        for(int i=0;i<n;++i)
            if(best->items[i])incumbent.push_back(options[i].index);
        return true;
    }

    // Bounded fallback for dense graphs that exceed the component budget.
    bool disjoint(int item) const {
        for (int tile : options[item].tiles)
            if (marks[tile] != -1)
                return false;
        return true;
    }
    void include(int item) {
        for (int tile : options[item].tiles)
            marks[tile] = item;
        selection.push_back(item);
    }
    void seed() {
        std::fill(marks.begin(), marks.end(), -1);
        selection.clear();
        int weight = 0, total = 0;
        for (int i : order) {
            auto &o = options[i];
            if (weight + o.turns > capacity || !disjoint(i))
                continue;
            include(i);
            weight += o.turns;
            total += o.value;
        }
        if (total > score) {
            score = total;
            incumbent = selection;
        }
    }
    int relax() {
        std::fill(values.begin(), values.end(), 0);
        std::fill(choices.begin(), choices.end(), -1);
        // All choices within a group read the previous group's row.
        for (int g = 0; g < int(groups.size()); g++) {
            int pos = g * (capacity + 1);
            int next = pos + capacity + 1;
            std::copy_n(values.data() + pos, capacity + 1, values.data() + next);
            for (int i : groups[g]) {
                if (disabled[i])
                    continue;
                const auto &o = options[i];
                for (int k = o.turns; k <= capacity; k++) {
                    int value = values[pos + k - o.turns] + o.value;
                    if (value > values[next + k]) {
                        values[next + k] = value;
                        choices[pos + k] = i;
                    }
                }
            }
        }
        return values.back();
    }
    void search() {
        if (!stop.spend())
            return;
        int bound = relax();
        if (bound <= score)
            return;
        int weight = capacity;
        std::fill(marks.begin(), marks.end(), -1);
        selection.clear();
        for (int g = int(groups.size()) - 1; g >= 0; --g) {
            int item = choices[g * (capacity + 1) + weight];
            if (item < 0)
                continue;
            for (int tile : options[item].tiles)
                if (marks[tile] >= 0) {
                    int other = marks[tile];
                    int keep = options[item].value > options[other].value ? item : other;
                    // Every solution that uses 'keep' forbids all its neighbors.
                    // This removes an entire clique at once at a busy junction.
                    std::fill(marks.begin(), marks.end(), -1);
                    for (int v : options[keep].tiles)
                        marks[v] = keep;
                    Ids blocked;
                    for (int i : order)
                        if (i != keep && !disabled[i] && !disjoint(i)) {
                            disabled[i] = 1;
                            blocked.push_back(i);
                        }
                    search();
                    for (int i : blocked)
                        disabled[i] = 0;
                    if (score >= bound)
                        return;
                    disabled[keep] = 1;
                    search();
                    disabled[keep] = 0;
                    return;
                }
            include(item);
            weight -= options[item].turns;
        }
        score = bound;
        incumbent = selection;
    }

  public:
    Ids solve(const std::vector<Plan> &plans, int tiles, int budget, Work end) {
        stop = end;
        capacity = budget;
        score = 0;
        options.clear();
        groups.clear();
        order.clear();
        incumbent.clear();
        if (budget <= 0)
            return {};
        marks.assign(tiles, -1);
        Ids groupOf(tiles, -1);
        for (int i = 0; i < int(plans.size()); i++) {
            const auto &p = plans[i];
            if (p.moves.empty() || p.duration() > budget || p.value() <= 0)
                continue;
            int root = p.moves.front().from;
            if (groupOf[root] < 0) {
                groupOf[root] = int(groups.size());
                groups.emplace_back();
            }
            Option o{i, p.duration(), p.value(), {}};
            for (auto move : p.moves)
                for (int c : {move.from, move.to})
                    if (marks[c] != i) {
                        marks[c] = i;
                        o.tiles.push_back(c);
                    }
            groups[groupOf[root]].push_back(int(options.size()));
            order.push_back(int(options.size()));
            options.push_back(std::move(o));
        }
        if (options.empty())
            return {};
        if(components(tiles))return incumbent;
        std::stable_sort(order.begin(), order.end(), [&](int a, int d) {
            auto &x = options[a], &y = options[d];
            return int64_t(x.value) * y.turns > int64_t(y.value) * x.turns;
        });
        seed();
        disabled.assign(options.size(), 0);
        values.resize((groups.size() + 1) * (budget + 1));
        choices.resize(groups.size() * (budget + 1));
        search();
        for (int &i : incumbent)
            i = options[i].index;
        std::sort(incumbent.begin(),incumbent.end());
        return incumbent;
    }
};

// A node supplies its surplus only if its edge and every intervening edge
// are selected. Recover a literal postorder schedule, with city production
// delivered after the ordinary branches. All indices are local to one seat.
class Gather {
    const Board &b;
    struct State {
        std::array<int, cycle + 1> army{};
        std::array<unsigned char, cycle + 1> cost{};
        int capacity = 0;
    };
    std::vector<State> table;
    Ids order, parent, depth, hasProducer, pathArmy, sumX, sumY;
    int root = -1, budget = 0;
    void append(int c, int steps, std::vector<Move> &moves) const {
        std::array<int, 4> count{};
        auto &edges = b.cells[c].neighbors;
        for (int j = edges.size() - 1; j >= 0; --j) {
            int v = edges[j];
            if (parent[v] != c)
                continue;
            count[j] = table[v].cost[steps];
            steps -= count[j];
        }
        for (int last = 0; last <= 1; ++last)
            for (int j = 0; j < edges.size(); ++j) {
                int v = edges[j];
                if (!count[j] || hasProducer[v] != last)
                    continue;
                append(v, count[j] - 1, moves);
                moves.push_back({v, c});
            }
    }

  public:
    explicit Gather(const Board &map) : b(map) {}
    bool build(int anchor, int limit, int reserve, Work &stop, const Ids *forbidden = nullptr,
               const Ids *anchors = nullptr) {
        root = anchor;
        budget = std::min(cycle, std::max(0, limit));
        table.resize(b.n);
        parent.assign(b.n, -2);
        depth.resize(b.n);
        hasProducer.resize(b.n);
        order.clear();
        pathArmy.resize(b.n);
        sumX.resize(b.n);
        sumY.resize(b.n);
        auto start = [&](int c) {
            if (parent[c] != -2)
                return;
            order.push_back(c);
            parent[c] = -1;
            depth[c] = 0;
            pathArmy[c] = 0;
            sumX[c] = c % b.w;
            sumY[c] = c / b.w;
        };
        start(root);
        if (anchors)
            for (int c : *anchors)
                start(c);
        for (size_t i = 0; i < order.size(); i++) {
            int c = order[i];
            if (depth[c] >= budget)
                break;
            if (c == b.home && reserve > 1 && root != b.home)
                continue;
            for (int v : b.cells[c].neighbors) {
                if (!b.mine(v) || (v == b.home && reserve > 1))
                    continue;
                if (forbidden && (*forbidden)[v])
                    continue;
                // BotGatherOps.build_mst resolves a shortest-path tie by
                // maximum surplus followed by the coordinate sums. All
                // parents at depth d are processed before any depth d+1.
                int amount = pathArmy[c] + b.cells[v].army - 1;
                int x = sumX[c] + v % b.w, y = sumY[c] + v / b.w;
                if (parent[v] != -2) {
                    if (depth[v] != depth[c] + 1 ||
                        std::tuple{-amount, x, y} >= std::tuple{-pathArmy[v], sumX[v], sumY[v]})
                        continue;
                } else
                    order.push_back(v);
                depth[v] = depth[c] + 1;
                parent[v] = c;
                pathArmy[v] = amount;
                sumX[v] = x;
                sumY[v] = y;
            }
        }
        for (int i = int(order.size()) - 1; i >= 0; i--) {
            if ((i & 31) == 0 && !stop.spend())
                return false;
            int c = order[i], cap = budget - depth[c];
            State &s = table[c];
            hasProducer[c] = b.cells[c].producer();
            std::fill_n(s.army.begin(), cap + 1, -1);
            s.army[0] = std::max(0, b.cells[c].army - 1);
            s.capacity = 0;
            for (int v : b.cells[c].neighbors)
                if (parent[v] == c) {
                    auto &child = table[v];
                    hasProducer[c] |= hasProducer[v];
                    int maximum = std::min(cap, child.capacity + s.capacity + 1);
                    std::fill_n(child.cost.begin(), cap + 1, 0);
                    for (int k = maximum; k > 0; --k) {
                        int first = std::max(0, k - 1 - s.capacity);
                        int last = std::min(k - 1, child.capacity);
                        for (int j = first; j <= last; ++j) {
                            if (child.army[j] < 1 || s.army[k - 1 - j] < 0)
                                continue;
                            int result = s.army[k - 1 - j] + child.army[j];
                            if (result > s.army[k]) {
                                s.army[k] = result;
                                child.cost[k] = static_cast<unsigned char>(j + 1);
                            }
                        }
                    }
                    s.capacity = maximum;
                }
        }
        return true;
    }
    // All anchors have disjoint donor subtrees. Allocate the remaining
    // commands among them, then pick the most distant productive leaf.
    Move forest(const Ids &anchors, int turns, int reserve, const Ids &outside, Work stop) {
        if (anchors.empty() || turns <= 0 || !build(anchors.front(), turns, reserve, stop, nullptr, &anchors))
            return {};
        int width = budget + 1;
        Ids allocation(anchors.size() * width);
        Ids best(width, 0);
        for (int i = 0; i < int(anchors.size()); ++i) {
            root = anchors[i];
            for (int k = budget; k > 0; --k) {
                for (int j = 1; j <= std::min(k, capacity()); j++) {
                    int amount = force(j) - b.cells[root].army;
                    if (amount <= 0 || amount + best[k - j] <= best[k])
                        continue;
                    best[k] = amount + best[k - j];
                    allocation[i * width + k] = j;
                }
            }
        }
        int left = budget;
        Move selected;
        std::tuple<bool, int, int> high{};
        Ids pending(b.n, 0);
        for (int i = int(anchors.size()) - 1; i >= 0; --i) {
            root = anchors[i];
            int steps = allocation[i * width + left];
            if (!steps)
                continue;
            left -= steps;
            auto plan = materialize(steps);
            for (auto move : plan.moves) {
                pending[move.to] = 1;
                if (pending[move.from] || !b.legal(move))
                    continue;
                int v = move.from;
                int army = pathArmy[v];
                auto value = std::tuple{!b.cells[v].producer(), army + 5 * outside[v], army};
                if (!selected || value > high) {
                    selected = move;
                    high = value;
                }
            }
        }
        return selected;
    }
    int capacity() const { return table[root].capacity; }
    int force(int steps) const {
        return steps > capacity() || table[root].army[steps] < 0 ? 0 : table[root].army[steps] + 1;
    }
    Plan materialize(int steps) const {
        Plan plan;
        if (!force(steps))
            return plan;
        append(root, steps, plan.moves);
        // Project production until each contributing tile actually sends.
        int total = force(steps);
        int i = 0;
        for (auto m : plan.moves) {
            if (b.cells[m.from].producer())
                total += income(b.tick, b.tick + i);
            total += (b.tick + i) / cycle - b.tick / cycle;
            ++i;
        }
        if (b.cells[root].producer())
            total += income(b.tick, b.tick + steps);
        plan.force = total + (b.tick + steps) / cycle - b.tick / cycle;
        return plan;
    }
};
} // namespace human
