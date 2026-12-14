#pragma once
#include "flow.h"
#include "plans.h"
#include "valuation.h"
#include <queue>

namespace human {
// Expansion paths are charged for every donor edge as well as every
// capture. Occupancy conflicts are checked over the entire path, including
// the gather, before spending any of the current cycle's commands.
class Expansion {
    const Board &b;
    const Tracker &tracker;
    Valuation values;
    IslandFlow flow;
    PlanSolver solver;
    Gather gather;
    std::vector<double> weight;
    std::vector<Plan> plans;
    Ids used, excluded, routeDistance, selected;
    Move lead;
    struct Potential {
        double economy=0., targets=0., cities=0.;
    };
    std::vector<Potential> potential;
    int turns = 0, reserve = 1;
    struct Exit {
        int root, to;
        double priority;
    };
    std::vector<Exit> exits;
    std::vector<Exit> singles,pairs;
    void distanceToPath() {
        int length=tracker.focus>=0?b.homeDist[tracker.focus]:unreachable;
        Ids path;
        for(int i=0;i<b.n;++i)
            if(!b.cells[i].obstacle && length<unreachable && b.homeDist[i]+tracker.goalDist[i]==length)
                path.push_back(i);
        if(path.empty())path.push_back(b.home);
        b.distances(path,routeDistance);
    }
    bool available(int c) const { return !b.mine(c) && !b.cells[c].obstacle && tracker.canAttack(c); }
    double priority(int root, int dest) const {
        double score = 5 * (weight[dest] - (b.enemy(dest) ? 2.05 : 1.));
        int inward=0,outward=0;
        for(int d:b.cells[dest].neighbors) {
            inward+=b.homeDist[dest]==b.homeDist[d]+1;
            outward+=b.homeDist[dest]+1==b.homeDist[d];
        }
        if(inward==1)score+=.1;
        if(outward!=1)score+=.05;
        if(values.choke(dest))score+=.15;
        score += b.cells[dest].owner==tracker.target ? 1.5 : 0.;
        score += routeDistance[root] > routeDistance[dest] ? .2 : 0.;
        score += b.homeDist[root] < b.homeDist[dest] ? .1 : 0.;
        score += (b.homeDist[dest] + 1.) / (routeDistance[dest] + 1.) / 3.;
        return score;
    }
    int cost(int c, int elapsed) const { return 1 + b.projected(c, elapsed); }
    bool safe(Move &move) const {
        if (move.from != b.home || reserve <= 1)
            return true;
        move.half = true;
        return b.cells[b.home].army - b.sent(move) >= reserve;
    }
    void capture(Plan &plan, int from, int to) {
        Move move{from, to};
        if (!safe(move)) {
            plan.force = 0;
            return;
        }
        int send = move.half ? plan.force / 2 : plan.force - 1;
        plan.force = send - b.projected(to, plan.duration());
        if (plan.force <= 0)
            return;
        plan.moves.push_back(move);
        plan.enemy += b.enemy(to);
        plan.neutral += !b.enemy(to);
        plan.economy += weight[to];
        if (b.cells[to].city) {
            int remaining = turns - plan.duration();
            plan.economy += remaining * .5;
        }
    }
    // A one-step extension is kept even if it is only a prefix of a
    // longer path. This lets the packing solver stop at a contested tile.
    void leaves(int root, int to) {
        Plan p;
        p.force = b.cells[root].army;
        capture(p, root, to);
        if (p.force <= 0)
            return;
        plans.push_back(std::move(p));
    }
    // ExpandUtils.find_all_two_move_edge_cap_combinations. If a lone
    // boundary stack falls short, a donor can either join it first or hit
    // the same destination from the other side. The two attacks must be
    // evaluated together, including the army left on both sources.
    void combinations(int root,int to) {
        int deficit = b.cells[to].army-b.cells[root].army+2;
        if (turns<2 || deficit<=0 || (b.enemy(to) && b.cells[to].owner!=tracker.target))return;
        auto offer=[&](Move first,Move second,int remaining,bool extendOnly=false) {
            if(!b.legal(first) || !safe(first) || !safe(second) || first.half || second.half)return;
            Plan p;
            p.moves={first,second};
            p.force=remaining;
            p.enemy=b.enemy(to);
            p.neutral=!p.enemy;
            p.economy=weight[to];
            if(!extendOnly)plans.push_back(p);
            if(remaining<3 || turns<3)return;
            for(int d:b.cells[to].neighbors) {
                if(b.cells[d].owner!=tracker.target || !available(d))continue;
                auto tail=p;
                capture(tail,to,d);
                if(tracker.target==-1)tail.economy+=1.05;
                if(tail.force>0)plans.push_back(std::move(tail));
            }
        };
        for(int d:b.cells[root].neighbors) {
            if(!b.mine(d))continue;
            int remaining=b.cells[d].army-deficit;
            if(remaining>0)offer({d,root},{root,to},remaining);
        }
        if(b.cells[root].army<2)return;
        for(int d:b.cells[to].neighbors) {
            if(!b.mine(d) || d==root || b.cells[d].army<2)continue;
            int remaining=b.cells[d].army-deficit;
            if(remaining<=0 || b.cells[d].army<b.cells[root].army)continue;
            offer({root,to},{d,to},remaining,b.cells[d].army-1>b.cells[to].army);
        }
    }
    // Accumulate downstream capture values once in reverse topological
    // order. The target search then has constant-time access to the value
    // of the routed continuation beyond each adjacent cell.
    void downstream() {
        potential.assign(b.n,{});
        Ids out(b.n);
        int tail=0;
        for(int i=0;i<b.n;++i) {
            if(b.cells[i].obstacle)continue;
            for(int d:b.cells[i].neighbors)out[i]+=flow.across(i,d)>0;
            if(!out[i])b.queue[tail++]=i;
        }
        for(int head=0;head<tail;++head) {
            int c=b.queue[head];
            Potential &here=potential[c];
            int owner=tracker.projectedOwner[c];
            if(owner==tracker.target || owner<0)here.economy+=weight[c];
            if(owner==tracker.target) {
                here.targets+=1;
                here.cities+=b.cells[c].producer();
            }
            for(int d:b.cells[c].neighbors) {
                if(!flow.across(d,c))continue;
                auto &parent=potential[d];
                parent.economy+=here.economy;
                parent.targets+=here.targets;
                parent.cities+=here.cities;
                if(--out[d]==0)b.queue[tail++]=d;
            }
        }
    }
    double frontierValue(int from,int c) const {
        int amount=flow.across(from,c);
        const auto &p=potential[c];
        if(amount>0)return amount*1000.+10*p.economy+250*p.cities+p.targets;
        return weight[c]/std::max(1,tracker.projectedArmy[c])+p.economy+100*p.cities+.5*p.targets;
    }
    void paths(const Exit &exit, Work &stop) {
        int root=exit.root,to=exit.to;
        if(root==b.home && reserve>1)return;
        flow.upstream(b,root,excluded);
        if(!gather.build(root,turns-1,reserve,stop,&excluded))return;
        int largest=0;
        for(int k=0;k<=gather.capacity();++k)largest=std::max(largest,gather.force(k));
        if(largest<=1+tracker.projectedArmy[to])return;
        // A prefix describes a connected capture tree, not necessarily
        // a straight line. The first edge is always the border crossing.
        // Price support for the whole prefix before offering its first
        // command, then recompute after the next observation.
        std::priority_queue<std::tuple<double,int,int>> frontier;
        frontier.emplace(0.,-to,root);
        std::vector<Move> route;
        int need=1,minimum=0,enemy=0,enemyCities=0;
        double economy=0.;
        while(!frontier.empty() && int(route.size())<turns) {
            auto [score,negDest,from]=frontier.top();
            frontier.pop();
            int v=-negDest;
            if(used[v])continue;
            used[v]=1;
            route.push_back({from,v});
            int owner=tracker.projectedOwner[v];
            need+=tracker.projectedArmy[v]+1;
            economy+=weight[v];
            // With no target the legacy flow solver uses -1 as the
            // target team. A neutral in this stream receives 2.05 plus
            // its matrix bonus. Direct leaf options still receive 1.
            if(owner<0 && tracker.target<0)economy+=1.05;
            enemy+=owner>=0;
            enemyCities+=owner>=0 && b.cells[v].producer();
            int steps=int(route.size());
            while(minimum<=gather.capacity() &&
                  gather.force(minimum)<need+enemyCities*(minimum/2))++minimum;
            if(minimum>gather.capacity() || minimum+steps>turns)break;
            Plan plan=gather.materialize(minimum);
            plan.force-=need-1+enemyCities*(minimum/2);
            plan.moves.insert(plan.moves.end(),route.begin(),route.end());
            plan.enemy=enemy;
            plan.neutral=steps-enemy;
            plan.economy=economy;
            plans.push_back(std::move(plan));
            if(largest<=need || !stop.spend())break;
            for(int d:b.cells[v].neighbors) {
                if(used[d] || !available(d))continue;
                int player=tracker.projectedOwner[d];
                if(player>=0 && player!=tracker.target)continue;
                frontier.emplace(frontierValue(v,d),-d,v);
            }
        }
        for(auto m:route)used[m.to]=0;
    }
    // ExpandUtils._get_uncertainty_capture_rating. A producer which
    // launches now loses the opportunity to include future income.
    // Count each donor or destination only once in a branched gather.
    struct Rating {
        int city = 0;
        bool producer=false;
        double uncertainty = 0.;
    };
    Rating rate(const Plan &p) const {
        Rating result;
        int root = p.moves.front().from;
        if (b.cells[root].producer()) {
            result.producer=true;
            result.uncertainty -= 30. + 1. / (b.cells[root].army + 1) + .1 * p.duration();
        }
        std::array<int, 2 * cycle + 1> touched{};
        int count = 1;
        touched[0] = root;
        for (auto m : p.moves)
            for (int c : {m.from, m.to}) {
                if (std::find(touched.begin(), touched.begin() + count, c) != touched.begin() + count)
                    continue;
                touched[count++] = c;
                const auto &t = b.cells[c];
                if (b.mine(c)) {
                    if (t.producer()) {
                        result.producer=true;
                        result.uncertainty -= 2.;
                    }
                    if (t.army == 1)
                        result.uncertainty -= .3;
                } else if (t.city) {
                    result.city = 1;
                    result.uncertainty += 50.;
                } else if (!t.visible) {
                    if (tracker.projectedOwner[c]>=0)
                        result.uncertainty += t.seen < 0 ? .35 : .05;
                    else
                        result.uncertainty += t.seen < 0 ? .2 : .1;
                }
            }
        return result;
    }
    Move choose(const Ids &selection, bool second, int reserved) const {
        // Select the leading option by uncertainty plus capture value per
        // command, then order the rest by density alone. The second cycle
        // reserves the best immediate general capture for later.
        std::tuple<int,double> best{},deferredRank{};
        int chosen=-1;
        int deferred=-1,waiting=0;
        double otherValue=-std::numeric_limits<double>::infinity();
        Move other;
        for (int i : selection) {
            const Plan &p = plans[i];
            auto first = p.first();
            if (!b.legal(first))
                continue;
            if (second && reserved >= 0 &&
                std::any_of(p.moves.begin(),p.moves.end(),[&](Move m){return m.to==reserved || m.from==reserved;}))continue;
            auto rating = rate(p);
            double density=p.economy/p.duration();
            auto rank=std::tuple{rating.city,density+rating.uncertainty/(p.duration()+1)};
            if(rating.producer)waiting+=p.duration();
            if(deferred<0 || rank>deferredRank) {
                deferredRank=rank;
                deferred=i;
            }
            if (!rating.producer && (chosen<0 || rank > best)) {
                best = rank;
                chosen=i;
            }
            if(first.from!=b.home && density>otherValue) {
                other=first;
                otherValue=density;
            }
        }
        if(chosen<0 || waiting>=turns)chosen=deferred;
        if(chosen<0)return {};
        Move first=plans[chosen].first();
        if(first.from==b.home && other && (second || b.tick%cycle<launchTiming))return other;
        return first;
    }

  public:
    const Ids &pathDistance() const {return routeDistance;}
    const std::vector<double> &captureWeights() const {return weight;}
    // BotGatherOps.get_gather_tiebreak_matrix. Preserve stacks designated
    // for captures and prefer moving idle armies back into the play area.
    void gatherWeights(std::vector<double> &tie) const {
        tie.assign(b.n,0.);
        int length=tracker.focus>=0?b.homeDist[tracker.focus]:0;
        bool ffa=b.ffa() && !tracker.forced();
        for(int c:b.owned) {
            int army=b.cells[c].army;
            if(tracker.goalDist[c]+routeDistance[c]>length)
                tie[c]+=army>2?.45:army>1?.25:0.;
            if(!ffa && b.tick>200) {
                if(!routeDistance[c])tie[c]-=.25;
                if(army<=1)tie[c]-=.5;
            }
            auto &near=b.cells[c].neighbors;
            bool interior=std::all_of(near.begin(),near.end(),[&](int v){return b.cells[v].obstacle || b.mine(v);});
            if(interior && tracker.contact[c]>3)tie[c]+=std::min(.49,.04*tracker.contact[c]);
            if(!interior && !ffa)tie[c]-=.25;
            if(army>1 && routeDistance[c]<unreachable &&
                b.homeDist[c]+tracker.goalDist[c]>int((length+2)*1.2))
                tie[c]+=std::min(.49,.03*routeDistance[c]);
        }
        Ids marked(b.n,-1);
        for(int i:selected) {
            double cost=plans[i].first()==lead?.25:.05;
            for(auto m:plans[i].moves)
                for(int c:{m.from,m.to})if(marked[c]!=i) {
                    marked[c]=i;
                    tie[c]-=cost;
                }
        }
        for(int i=0;i<std::min(20,int(singles.size()));++i) {
            int c=singles[i].root;
            tie[c]-=1./b.cells[c].army;
        }
    }
    int captured = 0, stolen = 0, spent = 0;
    int launchTiming = 0;
    bool secondDone = false;
    Expansion(const Board &map, const Tracker &t, const SpawnMap &s)
        : b(map), tracker(t), values(map,t,s), gather(map) {}
    Move next(int guard, int remaining, Work stop) {
        reserve = guard;
        turns = remaining;
        captured = stolen = spent = 0;
        plans.clear();
        selected.clear();
        lead={};
        exits.clear();
        singles.clear();
        pairs.clear();
        used.assign(b.n, 0);
        values.build(weight);
        distanceToPath();
        bool second = !secondDone && b.players == 2 && b.tick >= 50 && b.tick <= 67;
        int reserved = -1;
        // Build flow entries before external candidates, preserving the
        // input order used by the grouped solver for equal-score choices.
        for (int c : b.owned) {
            for (int v : b.cells[c].neighbors)
                if (available(v)) {
                    exits.push_back({c, v, priority(c, v)});
                    if (b.cells[c].army <= cost(v, 0)) {
                        pairs.push_back(exits.back());
                        continue;
                    }
                    if(!(b.cells[v].city && !b.enemy(v) && b.cells[v].army>25))
                        singles.push_back(exits.back());
                }
        }
        if (exits.empty())
            return {};
        if (stop.spend() && turns > 0) {
            flow.solve(b, tracker, reserve, Work{512});
            downstream();
            exits.erase(std::remove_if(exits.begin(),exits.end(),[&](const Exit &e){
                return flow.across(e.root,e.to)==0;
            }),exits.end());
            for (auto &e : exits) {
                e.priority +=
                    std::min(5, flow.across(e.root, e.to)) + .2 * std::min(10, b.cells[e.root].army - 1);
                if (b.cells[e.to].city)
                    e.priority += 4;
            }
            std::stable_sort(exits.begin(),exits.end(),[](auto &a,auto &d){return a.priority>d.priority;});
            for (auto &e:exits) {
                if(!stop.spend())break;
                paths(e,stop);
            }
        }
        std::stable_sort(singles.begin(),singles.end(),[](auto &a,auto &d){return a.priority>d.priority;});
        for(auto &e:singles) {
            leaves(e.root,e.to);
            if(e.root==b.home && (reserved<0 || weight[e.to]>weight[reserved]))reserved=e.to;
        }
        for(auto &e:pairs)combinations(e.root,e.to);
        selected = solver.solve(plans, b.n, turns, Work{96});
        for (int i : selected) {
            const auto &p = plans[i];
            captured += p.neutral + p.enemy;
            stolen += p.enemy;
            spent += p.duration();
        }
        if (second) {
            lead = choose(selected, true, reserved);
            if (lead)
                return lead;
            secondDone = true;
            return {};
        }
        lead=choose(selected, false, -1);
        return lead;
    }
};
} // namespace human
