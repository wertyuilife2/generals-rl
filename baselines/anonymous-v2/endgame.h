#pragma once
#include "tracking.h"

namespace human {
// BotFfaEndgame's forward fallback. Keep a committed route separate from
// the expansion queue. A newly exposed non-target territory blocks it.
class ForwardRoute {
    const Board &b;
    const Tracker &tr;
    Ids path, distance;
    int target=-1, nextTick=-1;
    size_t cursor=0;
    bool blocked(int c) const {
        const auto &v=b.cells[c];
        return v.obstacle || (v.city && v.owner<0) || (b.enemy(c) && v.owner!=target);
    }
    void flood(const Ids &roots) {
        distance.assign(b.n,unreachable);
        int tail=0;
        for(int c:roots) {
            if(c<0 || blocked(c) || b.mine(c) || distance[c]==0)continue;
            distance[c]=0;
            b.queue[tail++]=c;
        }
        for(int head=0;head<tail;++head) {
            int c=b.queue[head];
            if(distance[c]>=120)break;
            for(int d:b.cells[c].neighbors)
                if(!blocked(d) && distance[d]==unreachable) {
                    distance[d]=distance[c]+1;
                    b.queue[tail++]=d;
                }
        }
    }
    bool canTake(int army,int d) const {return b.mine(d) || army-1>b.cells[d].army;}
    std::pair<Ids,int> forward(int start,bool general) const {
        Ids route{start};
        int army=b.cells[start].army;
        for(int steps=0;steps<80;++steps) {
            int c=route.back(),best=-1;
            auto rank=[&](int v){return std::tuple{distance[v],!b.mine(v),b.mine(v)?-b.cells[v].army:b.cells[v].army};};
            for(int d:b.cells[c].neighbors) {
                if(distance[d]>=distance[c] || (d==b.home&&!general) || !canTake(army,d))continue;
                if(best<0 || rank(d)<rank(best))best=d;
            }
            if(best<0)break;
            army=army-1+(b.mine(best)?b.cells[best].army:-b.cells[best].army);
            if(army<2)break;
            route.push_back(best);
            if(!distance[best])break;
        }
        return {std::move(route),army};
    }
    Move advance(int reserve) {
        if(cursor+1>=path.size())return {};
        Move m{path[cursor],path[cursor+1]};
        if(!b.legal(m) || blocked(m.to) || !canTake(b.cells[m.from].army,m.to))return {};
        if(m.from==b.home && reserve>1) {
            m.half=true;
            if(b.cells[m.from].army-b.sent(m)<reserve || (!b.mine(m.to)&&b.sent(m)<=b.cells[m.to].army))return {};
        }
        ++cursor;
        nextTick=b.tick+1;
        return m;
    }
    Move tryRoots(const Ids &roots,int reserve) {
        if(roots.empty())return {};
        flood(roots);
        int minDist=unreachable;
        Ids sources;
        for(int c:b.mobile)
            if(c!=b.home && distance[c]<unreachable) {
                sources.push_back(c);
                minDist=std::min(minDist,distance[c]);
            }
        auto rank=[&](int c){return std::tuple{-b.cells[c].army,distance[c],c};};
        size_t count=std::min<size_t>(4,sources.size());
        std::partial_sort(sources.begin(),sources.begin()+count,sources.end(),[&](int a,int d){return rank(a)<rank(d);});
        const bool general=distance[b.home]<unreachable && b.cells[b.home].army>=std::max(2,reserve);
        if(general) {
            sources.insert(sources.begin()+count,b.home);
            ++count;
        }
        int best=-1;
        for(size_t i=0;i<count;++i) {
            auto [route,army]=forward(sources[i],general);
            if(route.size()<2 || distance[route.back()])continue;
            if(best<0 || std::tuple{-army,route.size(),route.front()}<std::tuple{-best,path.size(),path.front()}) {
                path=std::move(route);
                best=army;
            }
        }
        if(best>=0) {
            cursor=0;
            if(auto m=advance(reserve))return m;
            path.clear();
        }
        // A short probe first uses the largest non-general stack within
        // four steps of the leading front. Only then consider the general.
        int stack=-1;
        for(int c:sources) {
            if(c==b.home && sources.size()>1)continue;
            if(distance[c]<=minDist+4 && (stack<0 || rank(c)<rank(stack)))stack=c;
        }
        if(stack<0)return {};
        bool half=stack==b.home && reserve>1;
        for(int d:b.cells[stack].neighbors) {
            Move m{stack,d,half};
            if(distance[d]>=distance[stack] || (!b.mine(d) && b.sent(m)<=b.cells[d].army))continue;
            if(half && b.cells[stack].army-b.sent(m)<reserve)continue;
            return m;
        }
        return {};
    }
  public:
    ForwardRoute(const Board &board,const Tracker &tracker):b(board),tr(tracker){}
    Move next(int reserve) {
        if(!tr.forced() || tr.target<0 || b.live!=3)return {};
        if(target==tr.target && nextTick==b.tick)
            if(auto m=advance(reserve))return m;
        path.clear();
        cursor=0;
        target=tr.target;
        int goal=b.generals[target]>=0?b.generals[target]:tr.focus;
        if(goal>=0 && goal!=b.home)
            if(auto m=tryRoots({goal},reserve))return m;
        if(tr.hypotheses.size()>1)
            if(auto m=tryRoots(tr.hypotheses,reserve))return m;
        Ids frontier;
        for(int c:b.hostiles)if(b.cells[c].owner==target)frontier.push_back(c);
        return tryRoots(frontier,reserve);
    }
};
} // namespace human
