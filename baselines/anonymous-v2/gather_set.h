#pragma once
#include "tracking.h"
#include <deque>
#include <queue>

namespace human {

// GatherMaxIterativeSet: search outwards from a set of destination tiles.
// Reward and actual army are separate. A path through an empty gap can
// reach another stack, but the gap costs a unit when the stacks combine.
class SetGather {
    const Board &b;
    const Tracker &tr;
    struct Step {
        int c,from,root,depth;
        double reward,army;
        auto priority() const {
            return std::tuple{depth?depth-reward/depth:-1.e11,depth,-reward,-army};
        }
        bool operator<(const Step &other) const {return priority()>other.priority();}
    };
    struct Path {
        int end=-1;
        double reward=0,army=0;
        bool better(double r,double a) const {return end<0 || std::tie(r,a)>std::tie(reward,army);}
    };
    std::vector<double> reward, balance;
    Ids parent, order, children, distance, included;
    std::vector<Path> paths;
    std::vector<int> choice,score;
    std::vector<Step> heap;
    bool passable(int c) const {
        if(b.cells[c].obstacle)return false;
        int player=tr.projectedOwner[c];
        return b.live<=2 || player<0 || player==b.me || player==tr.target;
    }
    void propose(const Step &step) {
        heap.push_back(step);
        std::push_heap(heap.begin(),heap.end());
    }
    bool extend(Ids &starts,int turns,Work &work) {
        int width=turns+1;
        int groups=int(starts.size())<turns/10 ? 1:int(starts.size());
        paths.assign(groups*width,{});
        parent.assign(b.n,-2);
        heap.clear();
        for(int i=0;i<int(starts.size());++i)
            propose({starts[i],-1,groups==1?0:i,0,0.,0.});
        int pops=0;
        while(!heap.empty()) {
            if((pops++%128)==0 && !work.spend())break;
            std::pop_heap(heap.begin(),heap.end());
            auto step=heap.back();
            heap.pop_back();
            int c=step.c;
            if(parent[c]!=-2)continue;
            parent[c]=step.from;
            if(step.depth>0 && step.army>0 && step.reward>0 && b.mine(c) && b.cells[c].army>1) {
                int slot=step.root*width+step.depth;
                if(paths[slot].better(step.reward,step.army) &&
                   paths[slot-1].better(step.reward,step.army))
                    paths[slot]={c,step.reward,step.army};
            }
            if(step.depth==turns)continue;
            for(int d:b.cells[c].neighbors)
                if(parent[d]==-2 && passable(d))
                    propose({d,c,step.root,step.depth+1,step.reward+reward[d],step.army+balance[d]});
        }
        // At most one path per seed in this iteration. Reverse capacity
        // order ensures every alternative reads the previous group.
        choice.assign(groups*width,0);
        score.assign(width,0);
        for(int g=0;g<groups;++g) {
            int row=g*width;
            for(int k=turns;k>0;--k)
                for(int d=1;d<=k;++d) {
                    const auto &p=paths[row+d];
                    if(p.end<0)continue;
                    int gain=int(1000.*p.reward)+score[k-d];
                    if(gain>score[k]) {
                        score[k]=gain;
                        choice[row+k]=d;
                    }
                }
        }
        int remaining=turns;
        for(int g=groups-1;g>=0;--g) {
            int d=choice[g*width+remaining];
            if(!d)continue;
            for(int c=paths[g*width+d].end;c>=0 && !included[c];c=parent[c]) {
                included[c]=1;
                starts.push_back(c);
            }
            remaining-=d;
        }
        return remaining!=turns;
    }
    // Same root-first traversal as build_mst_from_root_and_contiguous_tiles.
    // Once the first layer has been enqueued, non-owned connectors are
    // processed before ordinary friendly children.
    void rebuild(const Ids &anchors) {
        std::deque<std::pair<int,int>> q;
        parent.assign(b.n,-2);
        children.assign(b.n,0);
        order.clear();
        for(int c:anchors) {
            parent[c]=-1;
            for(int d:b.cells[c].neighbors)if(included[d])q.emplace_back(c,d);
        }
        while(!q.empty()) {
            auto [p,c]=q.front();q.pop_front();
            if(parent[c]!=-2)continue;
            parent[c]=p;
            ++children[p];
            order.push_back(c);
            for(int d:b.cells[c].neighbors) {
                if(!included[d] || parent[d]!=-2)continue;
                if(b.mine(d))q.emplace_back(c,d);
                else q.emplace_front(c,d);
            }
        }
    }
    void prune(const Ids &anchors,Ids &starts,int limit) {
        rebuild(anchors);
        int size=int(order.size());
        while(size>limit) {
            int worst=-1;
            for(int c:order) {
                if(!included[c] || children[c])continue;
                if(worst<0 || reward[c]<reward[worst])worst=c;
            }
            if(worst<0)break;
            included[worst]=0;
            --children[parent[worst]];
            --size;
        }
        starts.erase(std::remove_if(starts.begin(),starts.end(),[&](int c){return !included[c];}),starts.end());
    }
    Move select(const Ids &anchors,const Ids &offRoute,bool delayCities) {
        rebuild(anchors);
        distance.assign(b.n,0);
        Move best;
        std::tuple<bool,int,int,bool,int> high{};
        for(int c:order) {
            int d=parent[c];
            distance[c]=distance[d]+(b.mine(c)?b.cells[c].army-1:-1-tr.projectedArmy[c]);
            if(children[c] || !b.legal({c,d}))continue;
            int base=distance[c];
            auto rank=std::tuple{!delayCities || !b.cells[c].producer(),base+5*offRoute[c],base,
                                 !b.cells[d].city || b.mine(d),-offRoute[c]};
            if(!best || rank>high) {
                high=rank;
                best={c,d};
            }
        }
        return best;
    }
  public:
    SetGather(const Board &board,const Tracker &tracker):b(board),tr(tracker){}
    Move next(const Ids &anchors,int turns,bool defend,const Ids &offRoute,const std::vector<double> &tie,
              const std::vector<double> &bonus,Work work) {
        if(anchors.empty() || turns<=0)return {};
        turns=std::min(cycle,turns);
        reward.resize(b.n);
        balance.resize(b.n);
        for(int i=0;i<b.n;++i) {
            if(b.mine(i))reward[i]=balance[i]=b.cells[i].army-1+tie[i];
            else {
                double offset=bonus[i]-(tr.projectedOwner[i]<0?1.:2.05);
                balance[i]=offset-tr.projectedArmy[i]-1.;
                reward[i]=defend?balance[i]:offset;
            }
        }
        included.assign(b.n,0);
        for(int c:anchors)included[c]=1;
        Ids starts=anchors,best=included;
        double high=-std::numeric_limits<double>::infinity();
        int per=std::max(std::min(7,3*turns/5-1),turns/2),last=0;
        for(int iter=1;last<turns && !work.empty();++iter) {
            int left=turns-int(starts.size()-anchors.size());
            if(left<=0 || !extend(starts,left,work))break;
            double sum=0;
            for(int c:starts)sum+=reward[c];
            if(sum>high) {
                best=included;
                high=sum;
            }
            if(iter>1 && per>1)per=5*per/7+1;
            if(per>1 && turns-last-per<=per/2)per=per/2+1;
            last=std::min(turns,last+std::max(1,per));
            if(last==turns)break;
            prune(anchors,starts,last);
        }
        included.swap(best);
        return select(anchors,offRoute,!defend);
    }
};
} // namespace human
