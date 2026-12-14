#pragma once
#include "launch.h"
#include "tracking.h"
#include <map>
#include <unordered_map>

namespace human {
// EarlyExpandUtils and BotExpansionOps use a list of paths. An empty
// element waits one turn. Re-scoring a retained plan and executing it use
// different rules for these waits, so keep them until execution.
class Opening {
    using Paths = std::vector<Ids>;
    using Rank = std::tuple<double, int, double, double>;
    struct Plan {
        Rank rank{};
        Paths paths;
        int launch = -1;
    };
    Board &b;
    const Tracker &tracker;
    LaunchSearch search;
    std::vector<std::vector<double>> weights;
    Plan active;
    Move previous;
    int previousTurn = -2;
    Ids forbidden;
    Work nodes;
    bool shuffle = false;
    bool unchanged = false;
    // The comparison build charges one unit per planner time query. Native
    // path searches have their own node budget. Keep this local to a seat.
    int queries = 0;
    double now() { return ++queries; }
    bool done() const { return nodes.empty() || queries > 80000; }

    struct Launch {
        int army, waste;
    };
    struct CachedPath {
        Ids path;
        int iterations = 0;
    };
    using Key = std::tuple<int,int,int,int,Ids,Ids>;
    std::map<Key,CachedPath> segments;
    struct KeyHash {
        size_t operator()(const Ids &key) const noexcept {
            size_t result=0;
            for(int i:key)result=result*65537u+unsigned(i);
            return result;
        }
    };
    std::unordered_map<Ids,Rank,KeyHash> ranks;
    const std::vector<double> &priority(int stage) const {
        return weights[std::min(stage, int(weights.size()) - 1)];
    }
    Ids segment(int turn, int army, int force, int stage, const Ids &owned,
                const Ids &exclude, double cutoff) {
        const int room = int(std::clamp((cutoff-now())*50.,0.,1000000.));
        stage = std::min(stage, int(weights.size()) - 1);
        Key key{turn,army,force,stage,owned,exclude};
        auto it=segments.find(key);
        if(it!=segments.end() && it->second.iterations<=room)
            return it->second.path;
        int count;
        Ids path=search.segment(b.home,army,cycle-turn,force,b.homeDist,priority(stage),owned,exclude,room,count,nodes);
        if(count>=0 && segments.size()<4096)
            segments.emplace(std::move(key),CachedPath{path,count});
        return path;
    }
    Rank evaluate(const Paths &plans,const Ids &owned,int turn,int stage,
                  int launch=-1,const Ids *dist=nullptr) {
        if(plans.empty())return {};
        // Different waste allowances often yield the same path suffix.
        // Cache its exact rank, including all wait boundaries. This does
        // not suppress clock queries, tie decisions or random draws.
        Ids key;
        if(!dist && launch<0) {
            key.reserve(2*cycle+4);
            key.push_back(std::min(stage, int(weights.size())-1));
            key.push_back(turn);
            key.insert(key.end(),owned.begin(),owned.end());
            for(auto &path:plans) {
                key.push_back(-1);
                key.insert(key.end(),path.begin(),path.end());
            }
            auto it=ranks.find(key);
            if(it!=ranks.end())return it->second;
        }
        Ids distinct;
        for (auto &path : plans)
            for (int c : path)
                if (std::find(distinct.begin(), distinct.end(), c) == distinct.end())
                    distinct.push_back(c);
        if(b.ffa())LaunchSearch::tileSetOrder(distinct);
        auto rank=search.evaluate(turn,launch,plans,distinct,owned,owned,dist?*dist:b.homeDist,priority(stage));
        if(!key.empty() && ranks.size()<4096)ranks.emplace(std::move(key),rank);
        return rank;
    }
    // A segment may move immediately, or wait until the general produces
    // once more. Resolve exact ties in favor of waiting, as in the original.
    Plan attempt(int turn,int army,int force,int allowed,double prune,double cutoff,
                 const Ids &visited,int stage,bool resume,const Ids &extra) {
        Plan result;
        if(now()>cutoff || done())return result;
        Ids owned=visited;
        if(!resume) {
            if(army<=1)return result;
            Ids skip=forbidden;
            skip.insert(skip.end(),extra.begin(),extra.end());
            auto path=segment(turn,army,force,stage,owned,skip,cutoff);
            if(path.empty()) {
                result.paths.emplace_back();
                return result;
            }
            int next=turn+int(path.size())-1;
            for(int c:path) {
                if(c==b.home)continue;
                if(std::find(owned.begin(),owned.end(),c)!=owned.end())--allowed;
                else{
                    if(b.cells[c].owner>=0)++allowed;
                    owned.push_back(c);
                }
            }
            result.paths.push_back(std::move(path));
            if(next>=cycle) {
                result.rank=evaluate(result.paths,visited,turn,stage);
                return result;
            }
            army=1+income(turn,next);
            turn=next;
        }
        allowed=std::max(0,allowed);
        auto tail=optimize(turn,army,allowed,prune,cutoff,owned,stage+1);
        result.rank=evaluate(tail,owned,turn,stage);
        if(turn<=47) {
            int wait=2-turn%2;
            auto delayed=optimize(turn+wait,army+1,allowed-wait,std::max(prune,std::get<0>(result.rank)),
                                  cutoff,owned,stage+1);
            auto later=evaluate(delayed,owned,turn+wait,stage);
            if(later>=result.rank) {
                tail=std::move(delayed);
                result.rank=later;
                result.paths.resize(result.paths.size()+wait);
            }
        }
        if(std::get<0>(result.rank)==0) {
            result.paths=Paths(1);
            return result;
        }
        result.paths.insert(result.paths.end(),std::make_move_iterator(tail.begin()),std::make_move_iterator(tail.end()));
        return result;
    }
    Paths optimize(int turn,int army,int allowed,double prune,double cutoff,const Ids &owned,int stage,
                   bool resume=false) {
        int wait=!resume && army==1 ? 2-turn%2:0;
        if(wait) {
            army=2;
            turn+=wait;
            allowed-=wait;
        }
        if(turn>=cycle || done())return {};
        int low=std::max(0,allowed/2-2),high=allowed+4;
        if(owned.size()>6)high=std::min(high,int(owned.size())-1);
        int over=std::clamp(allowed-1,0,5),under=over-1;
        Ids forced;
        int bestPossible=int(owned.size())+cycle-turn;
        auto add=[&](int count){if(bestPossible-count>=prune)forced.push_back(count);};
        while(over<high || under>=low) {
            if(over<high)add(over++);
            if(under>=low)add(under--);
        }
        if(forced.empty())return Paths(1);
        if(shuffle)b.random.shuffle(forced);
        double start=now(),total=cutoff-start;
        int divisions=stage==0?2:1;
        double each=(total/forced.size())/divisions*std::max(3,int(forced.size())-5);
        double reduce=total/((forced.size()+4)*divisions);
        Plan best;
        best.paths.emplace_back();
        auto run=[&](int force,const Ids &exclude) {
            double limit=std::min(cutoff,start+each);
            each=std::max(60.,each-reduce);
            auto result=attempt(turn,army,force,allowed,prune,limit,owned,stage,resume,exclude);
            start=now();
            return result;
        };
        auto consider=[&](Plan &&p){
            if(p.rank>best.rank){
                prune=std::max(prune,std::get<0>(p.rank));
                best=std::move(p);
            }
        };
        for(int count:forced) {
            if(bestPossible-count<prune)continue;
            if(now()>cutoff || done())break;
            auto current=run(count,{});
            Ids skip;
            if(stage==0 && current.paths.size()>1)
                for(auto &path:current.paths)
                    if(!path.empty()) {skip=path;break;}
            consider(std::move(current));
            if(!skip.empty())consider(run(count,skip));
        }
        best.paths.insert(best.paths.begin(),wait,Ids{});
        return std::move(best.paths);
    }

    int initialCramped=-1;
    bool cramped() {
        if(initialCramped>=0)return initialCramped;
        std::array<int,9> reachable{};
        for(int c=0;c<b.n;++c)
            if(!b.cells[c].obstacle && b.homeDist[c]<=8)
                ++reachable[b.homeDist[c]];
        std::partial_sum(reachable.begin(),reachable.end(),reachable.begin());
        double half=tracker.focus>=0 && b.homeDist[tracker.focus]<unreachable?
            .5*b.homeDist[tracker.focus]:6.;
        double offset=half-10.;
        int cities=b.scores[b.me].cities;
        initialCramped=reachable[8]<68-9*cities+offset || reachable[6]<42-6*cities+offset ||
            reachable[4]<21-3*cities+offset;
        return initialCramped;
    }
    Plan plan(double prune, bool first) {
        Ids owned;
        for(int c:b.owned)
            if(b.cells[c].producer() || b.cells[c].army<=1)owned.push_back(c);
        int tick=b.tick;
        // A recheck has a smaller search window as departure approaches.
        // Work is deterministic even when several seats share the process.
        // The reference grants 0.20 s for a fresh plan, 0.28 s for a
        // recheck and an extra 0.40 s per turn until turn 12. Account for
        // pre-planning work using a fixed allowance, with less work before
        // a target is selected in FFA.
        constexpr int perSecond=20000;
        int prep=b.players>2?300:1600;
        double cutoff=first ? perSecond*.20-prep:
            std::min(2.*perSecond,perSecond*(.28+.40*std::max(0,12-tick))-prep);
        if(first && tick<7)cutoff=perSecond*(b.n>1000?.75:3.75);
        shuffle=!first;
        queries=0;
        std::vector<Launch> starts;
        if(first && cramped())
            starts={{0,0},{11,8},{10,10},{13,2},{0,0},{0,0},{8,10},{0,0},{7,14},{0,0},{0,0},{9,10},{14,0},{15,0}};
        else starts={{13,2},{11,6},{10,8},{0,0},{9,10},{12,4},{14,0}};
        if(shuffle)b.random.shuffle(starts);
        Plan best;
        if(owned.size()>1) {
            best.launch=tick;
            int allowance=cycle-tick-(25-int(b.owned.size()));
            best.paths=optimize(tick,b.cells[b.home].army,allowance,prune,cutoff,owned,0,true);
            best.rank=evaluate(best.paths,owned,tick,0);
            return best;
        }
        // optimize_first_25 shuffles launch sizes only. The recursive waste
        // list is shuffled by optimize_city_expand after the first capture.
        shuffle=false;
        double left=cutoff-now(),start=now();
        for(size_t i=0;i<starts.size();++i) {
            auto combo=starts[i];
            int turn=(combo.army-1)*2;
            if(turn<tick || done())continue;
            double end=!first?start+left:start+(left/starts.size())*(i+1);
            auto paths=optimize(turn,combo.army,combo.waste+3,prune,end,owned,0);
            paths.insert(paths.begin(),turn-tick,Ids{});
            auto rank=evaluate(paths,owned,tick,0);
            if(best.launch<0 || rank>best.rank) {
                best={rank,std::move(paths),turn};
                prune=std::get<0>(rank);
                if(combo.army<=8)break;
            }
        }
        best.launch=tick;
        for(const auto &p:best.paths) {
            if(!p.empty())return best;
            ++best.launch;
        }
        return {};
    }
    bool canContinue() const {
        for(int c:b.mobile)
            if(c!=b.home)
                for(int d:b.cells[c].neighbors)
                    if(!b.cells[d].obstacle && !b.mine(d) && b.cells[c].army-1>b.cells[d].army)return true;
        return false;
    }
    void discardWaits() {
        auto first=std::find_if(active.paths.begin(),active.paths.end(),[](auto &p){return !p.empty();});
        active.paths.erase(active.paths.begin(),first);
    }
    void refresh(const SpawnMap &spawns) {
        bool first=active.paths.empty();
        if(!first && (b.tick==active.launch || (b.tick>active.launch && canContinue())))return;
        // While the general is the only owned tile, the general's increasing
        // army cannot affect segment traversal. Never retain a segment after
        // the surrounding visibility or the ranking grid changes.
        bool single=b.owned.size()==1 && b.hostiles.empty();
        auto grids=spawns.priorities(tracker.projectedOwner);
        if(!single || !unchanged || grids!=weights) {
            segments.clear();
            ranks.clear();
        }
        unchanged=single;
        weights=std::move(grids);
        forbidden.clear();
        if(b.live>2)for(int c=0;c<b.n;++c) {
            int p=tracker.projectedOwner[c];
            if(p>=0 && p!=b.me && p!=tracker.target)forbidden.push_back(c);
        }
        if(first) {
            active=plan(-1,true);
            if(!forbidden.empty() && std::get<0>(active.rank)+b.owned.size()<17) {
                forbidden.clear();
                active=plan(-1,true);
            }
            discardWaits();
            return;
        }
        double prune=std::get<0>(evaluate(active.paths,b.owned,b.tick,0,active.launch));
        Plan other=plan(prune,false);
        Ids visited=b.owned;
        visited.insert(visited.end(),forbidden.begin(),forbidden.end());
        Ids dist;
        b.distances(tracker.openingTargets(),dist);
        active.rank=evaluate(active.paths,visited,b.tick,0,-1,&dist);
        other.rank=evaluate(other.paths,visited,b.tick,0,-1,&dist);
        if(other.rank>active.rank)active=std::move(other);
    }
  public:
    bool finished=false;
    Opening(Board &board,const Tracker &tr):b(board),tracker(tr),search(board){}
    Move next(const SpawnMap &spawns, Work end) {
        Move move=step(spawns,end);
        previous=move;
        previousTurn=b.tick;
        return move;
    }
  private:
    Move step(const SpawnMap &spawns, Work end) {
        if(b.tick>=cycle || finished || b.tick<2 || !spawns.ready())return {};
        nodes=end;
        if(b.tick==2)b.random.below(5); // first timing split
        b.random.below(8000001); // round planner's tie-breaking seed
        // BotRepetition.dropped_move checks the source, accounting for
        // production after a full move. Retry a field move. A general
        // that did not depart must build a plan from its current army.
        if(previous && previousTurn+1==b.tick && b.mine(previous.from)) {
            const auto &source=b.cells[previous.from];
            int expected=1+int(source.producer() && b.tick%2==0);
            if(source.army>expected) {
                if(previous.from!=b.home)return previous;
                active={};
            }
        }
        refresh(spawns);
        if(b.tick<active.launch)return {};
        if(b.tick==active.launch)discardWaits();
        if(active.paths.empty())return {};
        auto &path=active.paths.front();
        if(path.size()<2) {
            active.paths.erase(active.paths.begin());
            return {};
        }
        Move move{path[0],path[1]};
        if(b.live>2 && b.enemy(move.to)) {
            active.paths.erase(active.paths.begin());
            return {};
        }
        path.erase(path.begin());
        if(path.size()==1)active.paths.erase(active.paths.begin());
        // Upstream pops the next move even if the corresponding stack
        // never arrived. The host then emits a wait for an invalid source.
        if(!b.legal(move))return {};
        const Cell &dest=b.cells[move.to];
        if((b.enemy(move.to)||dest.city) && !b.mine(move.to) && b.sent(move)<=dest.army &&
            !(b.cells[move.from].army==dest.army && dest.army>2)) {
            double low=std::numeric_limits<double>::infinity();
            Move alternative;
            for(int v:b.cells[move.from].neighbors) {
                if(!b.cells[v].openNeutral() || b.cells[v].army>=b.sent(move))continue;
                if(priority(0)[v]<low) {
                    low=priority(0)[v];
                    alternative={move.from,v};
                }
            }
            return alternative;
        }
        return move;
    }
};
} // namespace human
