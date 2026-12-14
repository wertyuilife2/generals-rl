#pragma once
#include "spawn.h"

namespace human {
// Keep FFA position guesses separate from observed cells. Neither the
// territory estimates nor simulated armies are evidence of actual contact.
class Placement {
    struct Evidence {
        double x = 0, y = 0, weight = 0;
        Ids events;
        void add(const Board &b,int p,int c) {
            double w=1./std::max(1,b.scores[p].tiles);
            x+=w*(c%b.w); y+=w*(c/b.w); weight+=w;
        }
    };
    Board &b;
    std::array<Evidence,maxPlayers> evidence{};
    std::array<int,maxPlayers> roots{};
    Ids recorded;
    int alive=0;
    int lastTarget=-1;
    bool retainedFog=false;
    bool legal(int c,const Ids &placed) const {
        return std::none_of(placed.begin(),placed.end(),[&](int other){return b.manhattan(c,other)<9;});
    }
    int informed(int p,const Ids &pool,const Ids &placed) const {
        const auto &ev=evidence[p];
        std::vector<double> proximity(b.n);
        Ids distanceSum(b.n);
        int expected=unreachable;
        for(int c:ev.events)expected=std::min(expected,b.manhattan(b.home,c));
        expected=std::max(9,expected);
        for(int c:ev.events) {
            auto dist=b.distances(c);
            for(int v:pool) {
                proximity[v]+=1./(1+b.manhattan(v,c));
                distanceSum[v]+=dist[v]>=unreachable?expected:dist[v];
            }
        }
        int best=-1;
        double high=0;
        for(int c:pool) {
            if(!legal(c,placed))continue;
            double score=100*proximity[c]+std::sqrt(std::max(0,expected*int(ev.events.size())-distanceSum[c]));
            if(ev.weight>0)
                score-=std::abs(c%b.w-ev.x/ev.weight)+std::abs(c/b.w-ev.y/ev.weight);
            if(best<0 || score>high) {
                best=c;
                high=score;
            }
        }
        return best;
    }
    // A one-cell pocket cannot support an unknown start. A larger area
    // that cannot hold a player's entire reported land remains a last resort.
    Ids fillCapacity() const {
        Ids size(b.n,0);
        for(int i=0;i<b.n;++i) {
            const auto &c=b.cells[i];
            if(c.visible || c.seen>=0 || c.obstacle || c.owner>=0)size[i]=-1;
        }
        for(int i=0;i<b.n;++i) {
            if(size[i]!=0)continue;
            int tail=1;
            b.queue[0]=i;
            size[i]=1;
            for(int j=0;j<tail;++j)
                for(int d:b.cells[b.queue[j]].neighbors)
                    if(!size[d]) {
                        size[d]=1;
                        b.queue[tail++]=d;
                    }
            for(int j=0;j<tail;++j)size[b.queue[j]]=tail;
        }
        return size;
    }

    void pack(const Ids &unseen,const Ids &pool,const Ids &fixed,
              const std::array<int,maxPlayers> &prior) {
        if(unseen.empty())return;
        auto capacity=fillCapacity();
        Ids available;
        for(int c:pool)
            if(capacity[c]>=2 && legal(c,fixed))available.push_back(c);
        Random orderRng(b.random.bits64());
        auto best=roots;
        int nBest=0;
        auto soft=[&](int p,int c){return capacity[c]<b.scores[p].tiles;};
        for(int attempt=0;attempt<3;attempt++) {
            Ids order=unseen,placed=fixed;
            if(attempt)orderRng.shuffle(order);
            Random rng(b.random.bits64());
            auto sample=roots;
            int count=0;
            // Reserve all surviving prior guesses before filling holes.
            // One newly visible tile must not relocate every opponent.
            for(int p:order) {
                int c=prior[p];
                if(c<0 || !std::binary_search(available.begin(),available.end(),c) || !legal(c,placed))continue;
                if(soft(p,c) && std::any_of(available.begin(),available.end(),[&](int v){
                    return !soft(p,v) && legal(v,placed);
                }))continue;
                sample[p]=c;
                placed.push_back(c);
                ++count;
            }
            for(int p:order) {
                if(sample[p]>=0)continue;
                Ids choices,fallback;
                for(int c:available)
                    if(legal(c,placed))(soft(p,c)?fallback:choices).push_back(c);
                if(choices.empty())choices.swap(fallback);
                if(choices.empty())continue;
                int c=choices[rng.below(int(choices.size()))];
                sample[p]=c;
                placed.push_back(c);
                ++count;
            }
            if(count>nBest) {
                nBest=count;
                best=sample;
            }
            if(count==int(unseen.size())) {
                roots=best;
                return;
            }
        }
        Random retry(b.random.bits64());
        std::array<Ids,maxPlayers> order;
        for(int p:unseen) {
            Ids &cells=order[p];
            for(int c:available)if(c!=prior[p])cells.push_back(c);
            retry.shuffle(cells);
            if(cells.size()!=available.size())cells.insert(cells.begin(),prior[p]);
            std::stable_partition(cells.begin(),cells.end(),[&](int c){return !soft(p,c);});
        }
        Work nodes{4096};
        Ids placed=fixed;
        auto search=[&](auto &recurse,size_t i)->bool {
            if(i==unseen.size())return true;
            int p=unseen[i];
            for(int c:order[p]) {
                if(!nodes.spend())return false;
                if(!legal(c,placed))continue;
                roots[p]=c;
                placed.push_back(c);
                if(recurse(recurse,i+1))return true;
                placed.pop_back();
                roots[p]=-1;
            }
            return false;
        };
        if(!search(search,0))roots=best;
    }
  public:
    explicit Placement(Board &board):b(board){roots.fill(-1);}
    int guess(int p) const {return p>=0?roots[p]:-1;}
    void update(int target) {
        if(b.players<=2 || b.tick<=0)return;
        if(recorded.empty())recorded.resize(b.n);
        bool changed=alive!=b.live || target!=lastTarget;
        lastTarget=target;
        alive=b.live;
        bool revealed=false;
        for(const auto &c:b.cells) {
            if(c.firstSeen!=b.tick)continue;
            revealed=true;
            changed|=!c.wall;
        }
        // ArmyTracker counts prior temporary land as seen on the first
        // scan that keeps the fog prediction instead of rebuilding it.
        // This affects the placement signature, never actual contact.
        if(b.tick>26 && !revealed && !retainedFog) {
            retainedFog=true;
            changed=true;
        }
        for(int c:b.hostiles) {
            const Cell &tile=b.cells[c];
            int p=tile.owner;
            if(!tile.visible)continue;
            auto &e=evidence[p];
            if(!(recorded[c]&(1<<p))) {
                recorded[c]|=1<<p;
                if(tile.oldOwner<0 || b.scores[tile.oldOwner].alive)
                    e.add(b,p,c);
                changed=true;
            }
            if(tile.oldOwner==p || tile.army<2)continue;
            bool fromFog=true;
            for(int d:tile.neighbors)
                if(b.cells[d].oldOwner==p && b.cells[d].oldArmy>tile.army)fromFog=false;
            if(fromFog && std::find(e.events.begin(),e.events.end(),c)==e.events.end()){
                if(e.events.size()==12)e.events.erase(e.events.begin());
                e.events.push_back(c);
                changed=true;
            }
        }
        if(!changed)return;
        Ids placed{b.home},known,unseen,pool;
        auto prior=roots;
        roots.fill(-1);
        for(int p=0;p<b.players;p++) {
            if(p==b.me || !b.scores[p].alive)continue;
            if(b.generals[p]>=0) {
                roots[p]=b.generals[p];
                placed.push_back(roots[p]);
            } else if(evidence[p].weight || !evidence[p].events.empty())known.push_back(p);
            else unseen.push_back(p);
        }
        for(int c=0;c<b.n;c++) {
            const auto &v=b.cells[c];
            if(v.seen>=0 || v.obstacle || v.city || b.homeDist[c]>=unreachable || !legal(c,placed))continue;
            pool.push_back(c);
        }
        std::stable_sort(known.begin(),known.end(),[&](int a,int d) {
            return std::tuple{a==target,evidence[a].events.size()} > std::tuple{d==target,evidence[d].events.size()};
        });
        for(int p:known) {
            roots[p]=informed(p,pool,placed);
            if(roots[p]>=0)placed.push_back(roots[p]);
        }
        pack(unseen,pool,placed,prior);
    }
};
} // namespace human
