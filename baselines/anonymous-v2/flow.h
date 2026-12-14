#pragma once
#include "tracking.h"
#include <deque>

namespace human {

// Integer min-cost transshipment. The shortest residual paths may use
// reverse arcs to undo an earlier assignment. All paths of the current
// price are served together, so a large neutral front doesn't require a
// separate shortest path search for each point of demand.
class MinCostFlow {
    struct Edge {
        int to, back, capacity, cost;
        bool original;
    };
    std::vector<std::vector<Edge>> graph;
    std::vector<int64_t> distance;
    Ids marks, layer, cursor, fifo;
    std::deque<int> pending;
    int source=0,sink=0,total=0;
    static constexpr int64_t inf=std::numeric_limits<int64_t>::max()/4;
    bool shortest(Work &work) {
        distance.assign(graph.size(),inf);
        marks.assign(graph.size(),0);
        pending.clear();
        pending.push_back(source);
        distance[source]=0;
        int visits=0;
        while(!pending.empty()) {
            if((visits++%128)==0 && !work.spend())return false;
            int c=pending.front();
            pending.pop_front();
            marks[c]=0;
            for(const auto &e:graph[c]) {
                if(!e.capacity || distance[e.to]<=distance[c]+e.cost)continue;
                distance[e.to]=distance[c]+e.cost;
                if(e.to==sink || marks[e.to])continue;
                marks[e.to]=1;
                if(!pending.empty() && distance[e.to]<distance[pending.front()])
                    pending.push_front(e.to);
                else pending.push_back(e.to);
            }
        }
        return distance[sink]<inf;
    }
    bool admissible(int c,const Edge &e) const {
        return e.capacity>0 && distance[c]+e.cost==distance[e.to];
    }
    bool levels() {
        layer.assign(graph.size(),-1);
        layer[source]=0;
        fifo.clear();
        fifo.push_back(source);
        for(size_t head=0;head<fifo.size();++head) {
            int c=fifo[head];
            if(layer[sink]>=0 && layer[c]>=layer[sink])break;
            for(const Edge &e:graph[c]) {
                if(layer[e.to]>=0 || !admissible(c,e))continue;
                layer[e.to]=layer[c]+1;
                fifo.push_back(e.to);
            }
        }
        return layer[sink]>=0;
    }
    int push(int c,int amount) {
        if(c==sink)return amount;
        int sent=0;
        for(int &i=cursor[c];i<int(graph[c].size());++i) {
            Edge &e=graph[c][i];
            if(layer[e.to]!=layer[c]+1 || !admissible(c,e))continue;
            int q=push(e.to,std::min(amount-sent,e.capacity));
            e.capacity-=q;
            graph[e.to][e.back].capacity+=q;
            sent+=q;
            if(sent==amount)break;
        }
        return sent;
    }

  public:
    void reset(int nodes) {
        source=nodes;
        sink=nodes+1;
        total=0;
        graph.resize(nodes+2);
        for(auto &row:graph)row.clear();
    }
    void add(int from,int to,int units,int cost) {
        if(from==to || units<=0)return;
        int l=int(graph[from].size()),r=int(graph[to].size());
        graph[from].push_back({to,r,units,cost,true});
        graph[to].push_back({from,l,0,-cost,false});
    }
    void demand(int c,int amount) {
        if(amount>0) {
            total+=amount;
            add(c,sink,amount,0);
        } else if(amount<0)add(source,c,-amount,0);
    }
    bool solve(Work &work) {
        while(total>0 && shortest(work)) {
            while(total>0 && levels()) {
                if(!work.spend())return false;
                cursor.assign(graph.size(),0);
                int units=push(source,total);
                if(!units)return false;
                total-=units;
            }
        }
        return total==0;
    }
    int across(int a,int d) const {
        for(const auto &e:graph[a])
            if(e.original && e.to==d)return graph[d][e.back].capacity;
        return 0;
    }
};

// TileIslandBuilder defaults to one tile per island. Each island has a
// zero-cost input/output edge, so those two vertices can be contracted.
// As in FlowExpansion, the default pass ignores remote neutral sinks but
// retains neutral demand near producers, mobile stacks and boundaries.
class IslandFlow {
    MinCostFlow flow;
    Ids active, nearby, pressure;
    static int cost(int from,int to,int army,int me,int target) {
        if(to==me) {
            if(from==me)return 100/std::max(1,army);
            if(from<0)return 30+20/std::max(1,army);
            if(from==target)return 30+20000/std::max(1,army);
        }
        if(target>=0 && to==target && (from<0 || from==me || from==target))return army;
        return from>=0 && from==target && to<0?40:30;
    }

  public:
    void solve(const Board &b,const Tracker &tr,int reserve,Work work) {
        const auto &land=tr.projectedOwner;
        const auto &army=tr.projectedArmy;
        int n=b.n, balance=n;
        flow.reset(n+1);
        int enemy=tr.focus>=0 && !b.cells[tr.focus].obstacle && b.homeDist[tr.focus]<unreachable?
            tr.focus:b.home;
        auto central=[&](int c){return b.homeDist[c]+tr.goalDist[c]==b.homeDist[enemy];};
        active.clear();
        pressure.clear();
        for(int c:b.owned) {
            if(army[c]>1 || central(c))active.push_back(c);
            if(army[c]>=6 && c!=b.home)pressure.push_back(c);
        }
        b.distances(active,nearby,2);
        int shortage=0;
        constexpr int capacity=100000;
        for(int c=0;c<n;++c) {
            const auto &cell=b.cells[c];
            if(cell.obstacle || b.homeDist[c]>=unreachable)continue;
            bool border=false;
            for(int d:cell.neighbors) {
                if(b.cells[d].obstacle || b.homeDist[d]>=unreachable)continue;
                border|=land[d]==b.me || (tr.target>=0 && land[d]==tr.target);
                flow.add(c,d,capacity,cost(land[c],land[d],army[d],b.me,tr.target));
            }
            int need=0;
            if(land[c]==b.me) {
                need=1-army[c];
                if(c==b.home)need+=std::min(army[c]-1,std::max(0,reserve-1));
            } else if(land[c]==tr.target)need=1+army[c];
            else if(land[c]<0 && (border || b.homeDist[c]<=8 || (nearby[c]<=2 && !central(c))))
                need=1-army[c];
            shortage+=need;
            flow.demand(c,need);
        }
        flow.demand(balance,-shortage);
        // A balancing node accounts for unsatisfied demand. Incoming
        // synthetic supply can identify routes, but it never becomes a
        // movable army. Gather reconstructs each route from real stacks.
        flow.add(b.home,balance,capacity,0);
        flow.add(enemy,balance,capacity,10000);
        int unfilled=std::max(0,shortage);
        int far=unfilled*35/100;
        flow.add(balance,enemy,far,10000);
        int count=std::min(10,int(pressure.size()));
        std::partial_sort(pressure.begin(),pressure.begin()+count,pressure.end(),[&](int a,int d) {
            return army[a]==army[d]?a<d:army[a]>army[d];
        });
        int per=(unfilled-far)/(count+1);
        flow.add(balance,b.home,unfilled-far-per*count,0);
        for(int i=0;i<count;++i)flow.add(balance,pressure[i],per,0);
        flow.add(balance,enemy,capacity,100000);
        flow.add(balance,b.home,capacity,100000);
        flow.solve(work);
    }
    int across(int a,int d) const {return flow.across(a,d);}
    void upstream(const Board &b,int root,Ids &excluded) const {
        excluded.assign(b.n,1);
        excluded[root]=0;
        b.queue[0]=root;
        int n=1;
        for(int k=0;k<n;k++) {
            int c=b.queue[k];
            for(int d:b.cells[c].neighbors)
                if(b.mine(d) && excluded[d] && across(d,c)>0) {
                    excluded[d]=0;
                    b.queue[n++]=d;
                }
        }
    }
};
} // namespace human
