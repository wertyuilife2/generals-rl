"""Explicit-seat private games and temporary admission trials."""
from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from generals_arena.policies.entries import prepare_entrant
from generals_arena.policies.artifacts import select_policy
from generals_arena.policies.native import decision_timeout
from generals_arena.policies.limits import execution_limits
from generals_arena.matches.results import EXECUTION_POLICY
from generals_arena.competitions.config import DEFAULT_LEAGUE
from generals_arena.competitions.jobs import run_jobs, worker_count
from generals_arena.competitions.store import CompetitionStore
from generals_arena.competitions.rating import POLICY
from generals_arena.competitions.schedules import fixed_seats
from generals_arena.util import canonical, digest, integer


def _validate_package_size(entries, rules, size, players):
    """Check every possible private-game shape before persisting a run."""
    from generals_arena.policies.artifacts import capabilities_supports
    from generals_arena.policies.artifacts import validate_bundle
    for entry in entries:
        if entry['kind'] != 'package':
            continue
        caps = validate_bundle(entry['factory_kwargs']['bundle'])['manifest']['capabilities']
        if players not in caps['player_counts']:
            raise ValueError(f'{entry["name"]}: unsupported player count {players}')
        if size['mode'] == 'fixed':
            shapes = [(size['width'], size['height'])]
        else:
            low, high = ((size['min'], size['max']) if size['mode'] == 'range'
                         else rules.side_range(players))
            shapes = ((w, h) for w in range(low, high+1) for h in range(low, high+1))
        for width, height in shapes:
            if not capabilities_supports(caps, width, height, players):
                raise ValueError(f'{entry["name"]}: unsupported map size {width}x{height}')


def _size(value):
    if value == 'auto':
        return {'mode': 'auto'}
    if re.fullmatch(r'\d+[xX]\d+', value):
        width, height = map(int, re.split('[xX]', value))
        if not 3 <= min(width, height) <= max(width, height) <= 64:
            raise ValueError('fixed map sides must be between 3 and 64')
        return {'mode': 'fixed', 'width': width, 'height': height}
    if re.fullmatch(r'\d+:\d+', value):
        low, high = map(int, value.split(':'))
        if not 3 <= low <= high <= 64:
            raise ValueError('map range must satisfy 3 <= min <= max <= 64')
        return {'mode': 'range', 'min': low, 'max': high}
    raise ValueError('size must be auto, WIDTHxHEIGHT, or MIN:MAX (for example 15:35)')


def summarize(store, candidate, job_id):
    from generals_arena.competitions.rating import ranks
    with store.connect() as db:
        rows = list(db.execute('SELECT status,result FROM games WHERE job_id=? ORDER BY rowid', (job_id,)))
    groups, errors, forfeits, historical_timeouts = {}, [], [], []
    entrants = store.entrants()
    total = {'calls': 0, 'total_ns': 0, 'max_ns': 0, 'timeouts': 0, 'errors': 0}
    candidate_violations = 0
    budgets, deadlines = set(), set()
    for row in rows:
        if not row['result']:
            continue
        result = json.loads(row['result'])
        forfeits.extend({'game_id': result['game_id'], **event}
                        for event in result.get('forfeits', [])
                        if result['entrant_ids'][event['seat']] == candidate)
        for record in result.get('decision_timing', []):
            if record['entrant_id'] != candidate:
                continue
            budgets.add(record.get('limit_ns'))
            deadlines.add(record.get('hard_timeout_ns'))
            for key in ('calls', 'total_ns', 'timeouts', 'errors'):
                total[key] += record[key]
            total['max_ns'] = max(total['max_ns'], record['max_ns'])
        if row['status'] == 'failed':
            if decision_timeout(result.get('error_detail', {})):
                historical_timeouts.append(result['game_id'])
                continue
            seat = result.get('error_detail', {}).get('player')
            offender = result['entrant_ids'][seat] if seat is not None else None
            errors.append({**{key: result.get(key) for key in ('game_id','ticks','policy_error','error_detail')},
                           'entrant_id': offender, 'version': entrants.get(offender, {}).get('version')})
            if seat is not None and result['entrant_ids'][seat] == candidate:
                candidate_violations += 1
            continue
        if row['status'] != 'complete':
            continue
        ids, places = result['entrant_ids'], ranks(result)
        own = [i for i, key in enumerate(ids) if key == candidate]
        if not own:
            continue
        other = [i for i, key in enumerate(ids) if key != candidate]
        score = (sum((places[i] < places[j])+.5*(places[i] == places[j]) for i in own for j in other)
                 / (len(own)*len(other))) if other else None
        group = groups.setdefault(len(ids), {'games': 0, 'game_wins': 0, 'rank_sum': 0.,
                                           'pair_scores': [], 'timeouts': 0, 'invalid_actions': 0})
        group['games'] += 1
        group['game_wins'] += int(result['winner_seat'] in own)
        group['rank_sum'] += sum(places[i] for i in own)/len(own)
        group['timeouts'] += int(result['reason'] == 'tick_limit')
        group['invalid_actions'] += sum(result['invalid_actions'][i] for i in own)
        if score is not None:
            group['pair_scores'].append(score)
    by_players = {}
    for players, g in sorted(groups.items()):
        by_players[players] = {'games': g['games'], 'game_win_rate': g['game_wins']/g['games'],
            'mean_rank': g['rank_sum']/g['games'], 'tick_limit_games': g['timeouts'],
            'invalid_actions': g['invalid_actions'], 'scored_games': len(g['pair_scores']),
            'pair_score': sum(g['pair_scores'])/len(g['pair_scores']) if g['pair_scores'] else None}
    values = [g['pair_score'] for g in by_players.values() if g['pair_score'] is not None]
    job = next(j for j in store.jobs() if j['id'] == job_id)
    return {'ok': job['status'] == 'complete' and not errors and not total['errors'],
            'job': job, 'completed_games': job['done'], 'by_players': by_players,
            'macro_pair_score': sum(values)/len(values) if values else None,
            'timing': {**total, 'limit_ns': next(iter(budgets)) if len(budgets) == 1 else None,
                       'hard_timeout_ns': next(iter(deadlines)) if len(deadlines) == 1 else None}, 'violations': errors,
            'candidate_violations': candidate_violations,
            'forfeits': forfeits, 'historical_timeout_games': historical_timeouts,
            'league_directory': str(store.directory.resolve())}


def run_trial(official, specs, rules, descriptor, planner, progress=None, workers=1):
    run_id = digest(descriptor)
    with TemporaryDirectory(prefix='arena-trial-') as temporary:
        directory = Path(temporary)
        store = CompetitionStore.create(directory/'league', rules)
        for spec in specs:
            store.register(spec)
        _, job_id = store.add(specs[0], games=descriptor['games'])
        store.insert_plans(planner(store, run_id), job_id)
        started, error = time.monotonic(), None
        try:
            run_jobs(store, workers=workers, job_id=job_id, progress=progress)
        except Exception as exc:
            error = str(exc)
        entries = [prepare_entrant(spec) for spec in specs]
        players = []
        for entry in {e['entrant_id']: e for e in entries}.values():
            result = summarize(store, entry['entrant_id'], job_id)
            players.append({**{k: entry[k] for k in ('entrant_id', 'name', 'kind')},
                **{k: result[k] for k in ('by_players', 'macro_pair_score', 'timing', 'candidate_violations', 'forfeits')},
                'seats': [i for i,e in enumerate(entries) if e['entrant_id'] == entry['entrant_id']]})
        budgets = {player['timing']['limit_ns'] for player in players}
        timing = {'limit_ns': next(iter(budgets)) if len(budgets) == 1 else None, 'calls': 0, 'total_ns': 0, 'max_ns': 0, 'timeouts': 0, 'errors': 0}
        for player in players:
            for key in ('calls', 'total_ns', 'timeouts', 'errors'):
                timing[key] += player['timing'][key]
            timing['max_ns'] = max(timing['max_ns'], player['timing']['max_ns'])
        report = {'ok': result['ok'] and error is None, 'run_id': run_id,
            'request': descriptor, 'job': result['job'], 'completed_games': result['completed_games'],
            'rating_modes': store.rating_modes(), 'rating_policy': POLICY,
            'players': players, 'timing': timing, 'violations': result['violations'],
            'workers': workers,
            'league_directory': None, 'report': None,
            'last_run_seconds': time.monotonic()-started}
        if error:
            report['execution_error'] = error
        report = json.loads(canonical(report))
    return report


def run(players, *, league=DEFAULT_LEAGUE, size='auto', games=1, seed=42,
        parameters=None, max_ticks=None, progress=None, workers="auto", device=None, execution=None):
    workers = worker_count(workers)
    integer('games', games, 1)
    integer('seed', seed)
    if not 2 <= len(players) <= 8:
        raise ValueError('run requires 2–8 --player arguments, one per seat')
    dimensions = _size(size)
    official = CompetitionStore(Path(league).resolve())
    official.verify_execution()
    rules = replace(official.config, player_counts=(len(players),),
                    max_ticks=official.config.max_ticks if max_ticks is None else integer('max_ticks', max_ticks, 1))
    specs = [select_policy(official.directory, value, parameters, device=device, entries=official.entrants()) for value in players]
    labels = {}
    for spec in specs:
        label = spec['name']
        deployment = (str(spec.get('bundle', '')), str(spec.get('device', '')))
        matches = labels.setdefault(label, {})
        if deployment not in matches:
            matches[deployment] = label if not matches else f'{label} ({len(matches) + 1})'
        spec['name'] = matches[deployment]
    for selector, spec in zip(players, specs):
        if execution and selector in execution:
            spec['execution'] = {**spec.get('execution', {}), **execution[selector]}
        if spec['kind'] == 'package':
            official.validate_entrant_rules(spec)
    entries = [prepare_entrant(spec) for spec in specs]
    _validate_package_size(entries, rules, dimensions, len(players))
    descriptor = {'mode': 'run', 'players': [e['entrant_id'] for e in entries],
                  'decision_limits': [e['execution'] for e in entries],
                  'games': games, 'seed': seed, 'size': dimensions, 'rules': rules.manifest(),
                  'rating_policy': POLICY, 'execution_policy': EXECUTION_POLICY}
    def planner(store, identity):
        for plan in fixed_seats(store.config, descriptor['players'], games, seed, identity, dimensions):
            plan['decision_limits'] = [descriptor['decision_limits'][i] for i in plan['instance_ids']]
            yield plan
    return run_trial(official, specs, rules, descriptor, planner, progress, workers)
