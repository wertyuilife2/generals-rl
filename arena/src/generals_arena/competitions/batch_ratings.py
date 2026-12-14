"""Read-only, map-weighted joint ratings for an Arena league snapshot."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
import json
import math
import sqlite3

import numpy as np

from generals_arena.competitions.rating import (CF_SCALE, FFA_MEAN, PROVISIONAL_GAMES,
                                                rating_mode, validate_mode)
from generals_arena.competitions.rating import rating_title
from generals_arena.util import canonical

# The same zero-centred prior for every log strength prevents separation
# (e.g. an undefeated entrant). The display origin is applied after fitting.
PRIOR_SD = 2.
POINTS = CF_SCALE / math.log(10)
RANKING_POLICY = 'map-joint-bt-pl-v1'
DEFAULT_RESAMPLES = 500


def map_key(result):
    """Keep seat rotations and different rosters on one map in the same block."""
    if result.get('initial_digest'):
        return result['initial_digest']
    if 'map_seed' in result:
        return canonical([result['map_seed'], result.get('map')])
    return result['game_id']


def compact_result(result):
    """Keep only ranking inputs in the long-lived HTTP statistics cache."""
    return dict(initial_digest=map_key(result), entrant_ids=result['entrant_ids'],
                placements=result['placements'])


def _choices(seats):
    """Emit (remaining alternatives, winner, weight) for one game's likelihood."""
    places = defaultdict(list)
    for key, rank in seats:
        places[key].append(rank)
    n = len(places)
    if n == len(seats) == len({rank for _, rank in seats}):
        # Plackett-Luce reduces to Bradley-Terry for two participants.
        order = sorted(places, key=lambda key: places[key][0])
        for i, key in enumerate(order[:-1]):
            yield tuple(sorted(order[i:])), key, 1 / (n - 1)
    else:
        # Never break ties by ID or let copies play each other. Average
        # cross-copy comparisons before giving distinct pairs equal shares.
        for a, b in combinations(sorted(places), 2):
            share = sum((x < y) + .5 * (x == y) for x in places[a] for y in places[b])
            share /= len(places[a]) * len(places[b])
            yield (a, b), a, share / math.comb(n, 2)
            yield (a, b), b, (1 - share) / math.comb(n, 2)


def _component(graph, anchor):
    """Keep only comparable players. Never let a prior bridge isolated pools."""
    if anchor is not None and anchor not in graph:
        return set()
    seen, largest = set(), set()
    for first in sorted(graph) if anchor is None else [anchor]:
        if first in seen:
            continue
        component, pending = {first}, [first]
        while pending:
            neighbours = graph[pending.pop()] - component
            component.update(neighbours)
            pending.extend(neighbours)
        seen.update(component)
        if len(component) > len(largest):
            largest = component
    return largest


class _Likelihood:
    """Aggregate identical choice sets. Resampling changes only their counts."""

    def __init__(self, players, events):
        sets = {}
        row, winner, block, weight = [], [], [], []
        for i, options, key, mass in events:
            row.append(sets.setdefault(options, len(sets)))
            winner.append(players[key])
            block.append(i)
            weight.append(mass)
        self.mask = np.zeros((len(sets), len(players)))
        for options, index in sets.items():
            self.mask[index, [players[k] for k in options]] = 1.
        self.row, self.winner = np.array(row, dtype=np.intp), np.array(winner, dtype=np.intp)
        self.block, self.weight = np.array(block, dtype=np.intp), np.array(weight)

    def fit(self, multiplier=None, start=None):
        weights = self.weight if multiplier is None else self.weight * multiplier[self.block]
        counts = np.bincount(self.row, weights, minlength=len(self.mask))
        n = self.mask.shape[1]
        wins = np.bincount(self.winner, weights, minlength=n)
        x = np.zeros(n) if start is None else start.copy()
        precision = 1 / PRIOR_SD**2

        def loss(z):
            return counts @ np.log(self.mask @ np.exp(z)) - wins @ z + .5 * precision * (z @ z)

        for _ in range(60):
            p = self.mask * np.exp(x)
            p /= p.sum(axis=1, keepdims=True)
            expected = counts @ p
            gradient = expected - wins + precision * x
            hessian = np.diag(expected + precision) - (p.T * counts) @ p
            step = np.linalg.solve(hessian, gradient)
            if np.max(np.abs(step)) < 1e-8:
                return x
            base = loss(x)
            scale = 1.
            while scale > 1e-10 and loss(x - scale * step) > base + 1e-10:
                scale *= .5
            x -= scale * step
        raise RuntimeError('batch rating fit did not converge')


def batch_board(entrants, results, mode, reference, *, retired=(), include_retired=False,
                resamples=0, humans=()):
    """Fit one pool. Only the map, roster and official placements carry evidence."""
    validate_mode(mode)
    if resamples < 0 or resamples == 1:
        raise ValueError('resamples must be zero or at least two')
    anchor = reference if mode == '1v1' else None
    groups, graph = defaultdict(list), defaultdict(set)
    completed = 0
    for result in results:
        ids = result['entrant_ids']
        if rating_mode(result) != mode:
            raise ValueError('mixed batch rating pools')
        completed += 1
        keys = set(ids)
        if len(keys) < 2:
            continue
        for key in keys:
            graph[key].update(keys)
        seats = tuple(sorted(zip(ids, result['placements'], strict=True)))
        groups[map_key(result), tuple(sorted(ids))].append(seats)

    players = {key: i for i, key in enumerate(sorted(_component(graph, anchor)))}
    games, maps, exposure = Counter(), defaultdict(set), Counter()
    positive, negative = set(), set()
    events, blocks = [], {}
    partial = used = 0
    for (board, roster), rotations in sorted(groups.items()):
        if roster[0] not in players:
            continue
        index = blocks.setdefault(board, len(blocks))
        # A k-of-P truncated rotation gets k/P of a full map. Repeating
        # the same map with the same roster cannot exceed one map.
        size = len(rotations)
        partial += size < len(roster)
        used += size
        mass = 1 / max(len(roster), size)
        for key in set(roster):
            games[key] += size
            maps[key].add(board)
            exposure[key] += size * mass
        for seats in sorted(rotations):
            for options, winner, weight in _choices(seats):
                if weight == 0:
                    continue
                positive.add(winner)
                negative.update(key for key in options if key != winner)
                events.append((index, options, winner, mass * weight))

    visible = sorted(k for k in entrants if include_retired or k not in retired)
    unranked = [dict(entrant_id=k, name=entrants[k], retired=k in retired,
                     reason='disconnected' if k in graph else 'no_cross_play')
                for k in visible if k not in players]
    ranking = []
    report = dict(rating_mode=mode, ranking_policy=RANKING_POLICY,
                  rating_model='bradley-terry' if anchor is not None else 'plackett-luce',
                  completed_games=completed, fitted_games=used, maps=len(blocks), partial_groups=partial,
                  anchor=anchor, scale=CF_SCALE, log_strength_prior_sd=PRIOR_SD,
                  resamples=resamples, ranking=ranking, unranked=unranked)
    if not players:
        return report

    def display(strength):
        if anchor is not None:
            return POINTS * (strength - strength[players[anchor]])
        return FFA_MEAN + POINTS * (strength - strength.mean())

    model = _Likelihood(players, events)
    fitted = model.fit()
    ratings = display(fitted)
    for key in visible:
        if key in players:
            # Reweighting observed maps can never produce a counterexample
            # to a perfect record. Its finite estimate depends on the prior.
            one_sided = key not in positive or key not in negative
            ranking.append(dict(entrant_id=key, name=entrants[key], retired=key in retired,
                                games=games[key], maps=len(maps[key]), exposure=round(exposure[key], 6),
                                one_sided=one_sided, provisional=one_sided or len(maps[key]) < PROVISIONAL_GAMES,
                                rating=round(float(ratings[players[key]]), 6)))
    ranking.sort(key=lambda r: (-r['rating'], r['name']))
    # Human duel ratings are displayed but do not consume bot ranking places.
    ranked = []
    for row in ranking:
        row['rank'] = None
        if mode != '1v1' or row['entrant_id'] not in humans:
            row['rank'] = (ranked[-1]['rank'] if ranked and row['rating'] == ranked[-1]['rating']
                           else len(ranked) + 1)
            ranked.append(row)
        if resamples:
            row['rating_interval'] = row['gap_to_first_interval'] = None

    if resamples and any(not row['provisional'] for row in ranking):
        # Bayesian bootstrap: keep each map's seats together. Positive
        # multipliers preserve the comparison graph even for sparse pools.
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(resamples):
            mult = rng.exponential(size=len(blocks))
            samples.append(display(model.fit(mult / mult.mean(), fitted)))
        draws = np.array(samples)
        top = ranked[0] if ranked else None
        for row in ranking:
            if row['provisional']:
                continue
            values = draws[:, players[row['entrant_id']]]
            row['rating_interval'] = _interval(values)
            if top and not top['provisional'] and row is not top:
                row['gap_to_first_interval'] = _interval(draws[:, players[top['entrant_id']]] - values)
    return report


def _interval(values):
    return np.percentile(values, [2.5, 97.5]).round(6).tolist()


def joint_ranking(online, evidence, *, include_retired=False, resamples=DEFAULT_RESAMPLES):
    """Decorate the immutable score estimate with official game totals and metadata."""
    rows = {r['entrant_id']: r for r in online['ranking']}
    report = batch_board({k: r['name'] for k, r in rows.items()}, evidence, online['rating_mode'],
                         online['anchor'], retired={k for k, r in rows.items() if r.get('retired')},
                         humans={k for k, r in rows.items() if r['kind'] == 'human'},
                         include_retired=include_retired, resamples=resamples)
    if report['completed_games'] != online['completed_games']:
        raise ValueError('incomplete league rating snapshot')
    entries = []
    for estimate in [*report['ranking'], *sorted(report['unranked'], key=lambda r: r['name'])]:
        source = rows[estimate['entrant_id']]
        # Preserve total games (including self-play) separately from fitted games.
        score = estimate.get('rating')
        maps = estimate.get('maps', 0)
        interval = estimate.get('rating_interval')
        ci = None
        if interval:
            low, high = interval
            ci = dict(level=.95, lower=low, upper=high, half_width=(high - low) / 2,
                      method='map-bayesian-bootstrap-v1')
        row = dict(source, online_elo=source['elo'], elo=score, rating=score, rank=estimate.get('rank'),
                   maps=maps, exposure=estimate.get('exposure', 0.), fitted_games=estimate.get('games', 0),
                   one_sided=estimate.get('one_sided', False), provisional=estimate.get('provisional', True),
                   unranked_reason=estimate.get('reason'), rating_interval=interval,
                   gap_to_first_interval=estimate.get('gap_to_first_interval'), elo_ci=ci, ci_blocks=maps)
        if report['rating_mode'] == '1v1' and row['kind'] != 'human':
            if row['provisional']:
                row['rating_title'] = dict(key='unrated', label='Unrated', color='#aaaaaa',
                                           remaining_maps=max(0, PROVISIONAL_GAMES - maps))
            else:
                row['rating_title'] = rating_title(score, maps)
        entries.append(row)
    return {**online, **report, 'ranking': entries, 'online_rating_model': online['rating_model'],
            'online_rating_offset': online['rating_offset'], 'rating_offset': 0.,
            'rating_mean': FFA_MEAN if report['rating_mode'] == 'ffa' else None}


def read_snapshot(directory, mode=None, *, replay_online=False):
    """Read one consistent snapshot, without opening a writable CompetitionStore."""
    path = (directory / 'league.sqlite3').resolve()
    if not path.is_file():
        raise ValueError('league does not exist')
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        meta = {k: json.loads(v) for k, v in db.execute(
            "SELECT key,value FROM meta WHERE key IN ('manifest','rating_reference','retired_entrants')")}
        modes = {'1v1' if n == 2 else 'ffa' for n in meta['manifest']['config']['player_counts']}
        if mode and mode not in modes:
            raise ValueError('requested rating pool is disabled')
        entrants = dict(db.execute('SELECT id,name FROM entrants'))
        meta['humans'] = {key for key, in db.execute("SELECT id FROM entrants WHERE kind='human'")}
        pools = {m: [] for m in sorted(modes) if not mode or mode == m}
        query = "SELECT result FROM games WHERE status='complete'"
        if replay_online:
            query += ' ORDER BY sequence'
        for raw, in db.execute(query):
            result = json.loads(raw)
            m = rating_mode(result)
            if m in pools:
                record = compact_result(result)
                if replay_online:
                    for field in ('rating_group_size', 'rating_policy', 'rating_scale', 'rating_target'):
                        if field in result:
                            record[field] = result[field]
                pools[m].append(record)
    return entrants, meta, pools


def batch_leaderboards(directory, mode=None, *, include_retired=False, resamples=0):
    entrants, meta, pools = read_snapshot(directory, mode)
    return {m: batch_board(entrants, rows, m, meta['rating_reference'],
                           retired=set(meta.get('retired_entrants', {})), include_retired=include_retired,
                           resamples=resamples, humans=meta['humans']) for m, rows in pools.items()}
