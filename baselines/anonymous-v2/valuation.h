#pragma once
#include "tracking.h"

namespace human {
// BoardAnalyzer.rescan_useful_fog and the standard expansion matrix.
// A pocket of unseen tiles cut off from every possible enemy spawn
// carries no flank bonus, even when it touches one of our border tiles.
class Valuation {
    const Board &b;
    const Tracker &tr;
    const SpawnMap &spawns;
    Ids fog,dist,goals,nearGoal,width;
    void flood(const Ids &sources,int radius,int visibleDepth) {
        dist.assign(b.n,unreachable);
        int tail=0;
        for(int c:sources)
            if(c>=0 && dist[c]) {
                dist[c]=0;
                b.queue[tail++]=c;
            }
        for(int i=0;i<tail;i++) {
            int c=b.queue[i];
            if(b.cells[c].obstacle || (b.cells[c].visible && dist[c]>=visibleDepth))continue;
            fog[c]=1;
            if(dist[c]>=radius)continue;
            for(int d:b.cells[c].neighbors)
                if(dist[d]==unreachable) {
                    dist[d]=dist[c]+1;
                    b.queue[tail++]=d;
                }
        }
    }
    void goalsAndFog(int length) {
        fog.assign(b.n,0);
        Ids possible;
        for(int c=0;c<b.n;c++)
            if(spawns.possible(c))possible.push_back(c);
        flood({tr.focus},int(length*1.4),int(length*.35));
        flood(possible,int(length*1.2),0);
        goals=tr.hypotheses;
        if(goals.empty() && tr.focus>=0)goals.push_back(tr.focus);
        if(goals.size()>5) {
            double mean=0;
            for(int g:goals)mean+=b.homeDist[g];
            mean/=goals.size();
            goals.erase(std::remove_if(goals.begin(),goals.end(),[&](int g){return b.homeDist[g]<mean;}),goals.end());
        }
        b.distances(goals,nearGoal);
        width.assign(b.n,0);
        for(int c=0;c<b.n;c++)
            if(!b.cells[c].obstacle && b.homeDist[c]+tr.goalDist[c]==length && b.homeDist[c]<b.n)
                ++width[b.homeDist[c]];
    }
  public:
    bool choke(int c) const {
        return tr.focus>=0 && b.homeDist[c]<b.n && b.homeDist[c]+tr.goalDist[c]==b.homeDist[tr.focus] &&
               width[b.homeDist[c]]==1;
    }
    Valuation(const Board &board,const Tracker &tracker,const SpawnMap &initial) : b(board),tr(tracker),spawns(initial) {}
    void build(std::vector<double> &value) {
        int length=tr.focus>=0?b.homeDist[tr.focus]:0;
        goalsAndFog(length);
        if(b.ffa() && !tr.forced() && tr.mode!=Endgame::economy) {
            value=spawns.avoidance(tr.projectedOwner);
            for(int i=0;i<b.n;++i) {
                if(tr.target>=0 && tr.projectedOwner[i]==tr.target && b.homeDist[i]+tr.goalDist[i]==length)
                    value[i]=0.;
                value[i]+=tr.projectedOwner[i]>=0 && tr.projectedOwner[i]!=b.me?2.05:1.;
            }
            return;
        }
        bool finding=tr.target>=0 && tr.opponents[tr.target].emergence.size()<2;
        bool first=tr.target>=0 && !tr.opponents[tr.target].seen();
        const int extended=int((length+2)*1.2),flank=int((length+3)*1.4);
        int furthest=0;
        for(int d:nearGoal)if(d<unreachable)furthest=std::max(furthest,d);
        value.assign(b.n,0.);
        for(int c=0;c<b.n;c++) {
            auto &t=b.cells[c];
            if(!t.city)continue;
            for(int d:t.adjacent)
                if(!b.cells[d].obstacle && !b.mine(d) &&
                   (nearGoal[c]<b.homeDist[c]*.8 || nearGoal[c]<=nearGoal[d]))value[d]+=.05;
        }
        for(int c=0;c<b.n;c++) {
            auto &t=b.cells[c];
            if(t.obstacle || b.mine(c))continue;
            bool target=tr.projectedOwner[c]>=0 && tr.projectedOwner[c]==tr.target;
            int gd=b.homeDist[c],ed=nearGoal[c],pathLen=gd+tr.goalDist[c];
            int inner=0,liberties=0;
            for(int d:t.neighbors) {
                inner+=gd==b.homeDist[d]+1;
                if(!b.cells[d].obstacle && (b.cells[d].owner>=0 || b.cells[d].army<=1))++liberties;
            }
            double bonus=value[c];
            if(inner==1)bonus+=.002;
            if(choke(c))bonus+=.01;
            bool seesFlank=std::any_of(t.adjacent.begin(),t.adjacent.end(),[&](int d){return fog[d]!=0;});
            if(seesFlank)bonus+=.02;
            if(t.owner<0 && tr.contact[c]<2)bonus+=.02;
            if(finding && (t.owner<0 || target)) {
                if(t.seen<0)bonus+=.05;
                if(spawns.possible(c))bonus+=.18;
                if(ed<gd)bonus+=std::min(.25,.2*(gd-ed)/std::max(1,length));
                if(seesFlank)bonus+=.05;
            }
            if(target) {
                if(t.army>1)bonus+=.02+.02*std::min(50,t.army);
                if(gd<ed)bonus+=.05;
            }
            if(liberties==1)bonus+=target?.4:.1;
            if(pathLen>=unreachable)bonus-=10.;
            else if(pathLen>extended && !(seesFlank && pathLen<=flank && gd<(tr.goalDist[c]+1)*.7))
                bonus-=(target?(t.seen<0?.15:.25):.4)/std::max(4,15-(pathLen-extended));
            if(cycle-b.tick%cycle>8 && !first && b.tick>150) {
                double ratio=std::max(1.1,(gd+5.)/std::max(1,ed+int(goals.size())/3)*.8);
                bonus+=target?.06-.03*ratio:.10-.05*ratio;
            }
            int excess=std::min(furthest,ed)-length-int(goals.size());
            if(excess>0)bonus-=.1*excess/std::max(2,int(goals.size()));
            value[c]=(target?2.05:1.)+bonus;
        }
    }
};
} // namespace human
