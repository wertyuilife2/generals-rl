"""Derived leaderboard statistics; never change match results or Elo history."""
from collections import defaultdict
from copy import deepcopy
import math
import json
import re
import threading

from generals_arena.util import digest
from generals_arena.competitions.batch_ratings import compact_result, joint_ranking
from generals_arena.competitions.rating import validate_mode, ranks


class WinMatrix:
    """Empirical pair outcomes: average copies within a game, then games."""
    def __init__(self):
        self.pairs = {}

    def add(self, result):
        seats = defaultdict(list)
        places = ranks(result)
        for seat,key in enumerate(result['entrant_ids']):
            seats[key].append(seat)
        keys = sorted(seats)
        for index,left in enumerate(keys):
            for right in keys[index+1:]:
                outcomes = [(places[i],places[j]) for i in seats[left] for j in seats[right]]
                total = self.pairs.setdefault((left,right),[0,0.,0.])
                total[0] += 1
                total[1] += sum(a < b for a,b in outcomes)/len(outcomes)
                total[2] += sum(a == b for a,b in outcomes)/len(outcomes)

    def report(self, rows):
        ids = [row['entrant_id'] for row in rows]
        def cell(left,right):
            values = self.pairs.get(tuple(sorted((left,right)))) if left != right else None
            if values is None:
                return None
            games,wins,draws = values
            if left > right:
                wins = games-wins-draws
            return dict(games=games,win_rate=wins/games,draw_rate=draws/games)
        return dict(entrant_ids=ids,cells=[[cell(left,right) for right in ids] for left in ids])



class DuelStatistics:
    """Result mix, winning duration and per-game mean decision cost."""
    def __init__(self):
        self.totals = {}

    def add(self, result):
        ids = result['entrant_ids']
        if len(ids) != 2 or ids[0] == ids[1]:
            return  # Self-play cannot describe strength against another policy.
        timings = {record.get('seat'):record for record in result.get('decision_timing', [])}
        for seat,key in enumerate(ids):
            total = self.totals.setdefault(key, dict(games=0,wins=0,draws=0,win_ticks=0,
                                                    decision_ms=0.,timed_games=0))
            total['games'] += 1
            total['draws'] += result['winner_seat'] is None
            if result['winner_seat'] == seat:
                total['wins'] += 1
                total['win_ticks'] += result['ticks']
            timing = timings.get(seat)
            if timing and timing.get('calls',0) > 0 and timing.get('total_ns',-1) >= 0:
                mean = timing['total_ns']/timing['calls']/1e6
                if math.isfinite(mean):
                    total['decision_ms'] += mean
                    total['timed_games'] += 1

    def annotate(self, rows):
        for row in rows:
            total = self.totals.get(row['entrant_id'])
            row.update(duel_games=total['games'] if total else 0,
                       duel_wins=total['wins'] if total else 0,
                       timed_games=total['timed_games'] if total else 0,
                       duel_win_rate=total['wins']/total['games'] if total else None,
                       draw_rate=total['draws']/total['games'] if total else None,
                       mean_win_ticks=total['win_ticks']/total['wins'] if total and total['wins'] else None,
                       mean_decision_ms=total['decision_ms']/total['timed_games'] if total and total['timed_games'] else None)



def match_statistics(result, kills):
    """Each strategy has one sample per game, regardless of its seat count."""
    ids = result['entrant_ids']
    # AFK and departures eliminate a player without necessarily crediting a
    # capture. Only attributed captures count as kills under the official rules.
    eliminated = sum(t is not None for t in result['elimination_ticks'])
    if (len(kills) != len(ids) or
            any(type(k) is not int or not 0 <= k < len(ids) for k in kills) or
            sum(kills) > eliminated):
        raise ValueError('invalid kill counts')
    seats = defaultdict(list)
    for seat, entrant in enumerate(ids):
        seats[entrant].append(seat)
    winner = result['winner_seat']
    # Use the environment's official placements, including kill priority and ties.
    survival = [(len(ids) - rank) / (len(ids) - 1) for rank in ranks(result)]
    return {entrant: {
        'win_rate': float(winner in group),
        'survival_index': sum(survival[seat] for seat in group) / len(group),
        'kill_index': sum(kills[seat] / (len(ids) - 1) for seat in group) / len(group),
    } for entrant, group in seats.items()}


def version_deltas(rows):
    """Compare current ratings of adjacent registered name-vN versions."""
    series = defaultdict(list)
    for row in rows:
        row.update(elo_delta=None, previous_version=None)
        match = re.fullmatch(r'(.+)-v(0|[1-9][0-9]*)', row['name'])
        if match and row['kind'] != 'human':
            series[row['kind'], match[1]].append((int(match[2]), row))
    for versions in series.values():
        versions.sort(key=lambda item: item[0])
        for (_, previous), (_, current) in zip(versions, versions[1:]):
            current['previous_version'] = previous['name']
            if (current['games'] and previous['games']
                    and current['elo'] is not None and previous['elo'] is not None):
                current['elo_delta'] = current['elo'] - previous['elo']


class LeaderboardStatistics:
    """Incremental in-memory aggregates over the current recorded match results."""

    def __init__(self, store, mode=None):
        self.store = store
        self.mode = validate_mode(mode or store.default_mode())
        self.lock = threading.Lock()
        self._reset(None)

    def _reset(self, revision):
        self.sequence = -1
        self.completed = 0
        self.totals = {}
        self.evidence = []
        self.revision = revision
        self.matrix, self.duels = WinMatrix(), DuelStatistics()
        self.report_key = self.report = None

    def leaderboard(self, progress=None):
        with self.lock:
            # Read the full roster (including retired IDs) and game suffix from
            # one snapshot, then release the reader before the joint fit.
            with self.store.connect() as db:
                report = self.store._online_leaderboard(db, self.mode)
                count = report['completed_games']
                row = db.execute("SELECT value FROM meta WHERE key='rating_revision'").fetchone()
                revision = row[0] if row else None
                report_key = digest([report, revision])
                if self.report_key == report_key:
                    return deepcopy(self.report)
                # An ID migration can reassign earlier games while the global
                # sequence keeps growing. Cached games must be a prefix for
                # every entrant, or the matrix would strand the old ID's games.
                games = {r['entrant_id']: r['games'] for r in report['ranking']}
                if (count < self.completed or revision != self.revision or
                        any(t['games'] > games.get(k, 0) for k, t in self.totals.items())):
                    self._reset(revision)
                pending = db.execute("SELECT sequence,result FROM games WHERE status='complete' AND "
                                     + self.store._mode_predicate(self.mode) + ' AND sequence>? ORDER BY sequence',
                                     (self.sequence,)).fetchall()
            for row in pending:
                result = json.loads(row['result'])
                samples = match_statistics(result, result["kills"])
                self.evidence.append(compact_result(result))
                self.matrix.add(result)
                if self.mode == '1v1':
                    self.duels.add(result)
                for entrant, sample in samples.items():
                    total = self.totals.setdefault(entrant, dict(games=0, win_rate=0.,
                                                               survival_index=0., kill_index=0.))
                    total['games'] += 1
                    for key, value in sample.items():
                        total[key] += value
                self.sequence = row['sequence']
                self.completed += 1
                if progress:
                    progress(self.completed, count)
            report = joint_ranking(report, self.evidence)
            for row in report['ranking']:
                total = self.totals.get(row['entrant_id'])
                for key in ('win_rate', 'survival_index', 'kill_index'):
                    row[key] = total[key] / total['games'] if total else None
            version_deltas(report['ranking'])
            if self.mode == '1v1':
                self.duels.annotate(report['ranking'])
            report['win_matrix'] = self.matrix.report([row for row in report['ranking'] if row['kind'] != 'human'])
            self.report_key, self.report = report_key, deepcopy(report)
            return report
