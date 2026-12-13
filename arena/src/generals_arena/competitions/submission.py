"""Named strategy submissions and publication evaluations."""
import json
from pathlib import Path
import time

from generals_arena.policies.artifacts import select_policy, snapshot_policy, snapshot_bundle
from generals_arena.policies.entries import prepare_entrant
from generals_arena.policies.native import decision_timeout
from generals_arena.matches.results import EXECUTION_POLICY
from generals_arena.competitions.config import DEFAULT_LEAGUE
from generals_arena.competitions.jobs import run_jobs, worker_count
from generals_arena.competitions.store import CompetitionStore
from generals_arena.competitions.rating import POLICY
from generals_arena.competitions.batch_ratings import RANKING_POLICY
from generals_arena.competitions.schedules import candidate_panel
from generals_arena.competitions.private import run_trial, summarize
from generals_arena.util import canonical, process_lock

PUBLICATION_GAMES = 1000
BASELINES = ('random', 'aggressive', 'expansion', 'defensive')


def _alias(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 128:
        raise ValueError('name must contain 1–128 characters')
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError('name cannot contain control characters')
    return value.strip()


def _preflight(official, spec, progress=None, workers=1):
    opponents = [select_policy(official.directory, 'baseline/'+kind, entries=official.entrants()) for kind in BASELINES]
    entries = [prepare_entrant(item) for item in [spec, *opponents]]
    descriptor = {'mode': 'preflight', 'players': [e['entrant_id'] for e in entries],
                  'decision_limits': [e['execution'] for e in entries],
                  'games': 8, 'seed': 8675309, 'rules': official.manifest, 'rating_policy': POLICY,
                  'execution_policy': EXECUTION_POLICY}
    return run_trial(official, [spec, *opponents], official.config, descriptor,
        lambda store, identity: candidate_panel(store.config, entries[0]['entrant_id'], descriptor['players'][1:],
                                       8, 8675309, identity), progress, workers)


def _violations(official, version):
    """Inspect persisted failures, including failures as another player's opponent."""
    entries = official.entrants()
    with official.connect() as db:
        rows = db.execute("SELECT result FROM games WHERE status='failed' AND result IS NOT NULL")
        for row in rows:
            result = json.loads(row[0])
            if decision_timeout(result.get('error_detail', {})):
                continue
            seat = result.get('error_detail', {}).get('player')
            if seat is not None and entries[result['entrant_ids'][seat]].get('version') == version:
                return True
    return False


def publication_ratings(leaderboards, entrant_id):
    """Expose each independently rated pool without blending its reference."""
    scores = {}
    for mode, board in leaderboards.items():
        row = next(row for row in board['ranking'] if row['entrant_id'] == entrant_id)
        scores[mode] = {k: row[k] for k in ('rating', 'rank', 'games', 'rated_games', 'maps', 'exposure',
                                             'provisional', 'one_sided', 'rating_interval',
                                             'gap_to_first_interval', 'unranked_reason')}
        scores[mode].update(rating_model=board['rating_model'], raw_rating=row['raw_elo'],
                            online_elo=row['online_elo'], online_rating_model=board['online_rating_model'])
    return scores


def _publications(store):
    with store.connect(write=True) as db:
        db.execute('CREATE TABLE IF NOT EXISTS publications (version TEXT PRIMARY KEY, record TEXT NOT NULL, report TEXT)')
        return {row['version']: (json.loads(row['record']), json.loads(row['report']) if row['report'] else None)
                for row in db.execute('SELECT * FROM publications')}


def _save(store, record, report=None):
    with store.connect(write=True) as db:
        db.execute('INSERT INTO publications VALUES (?,?,?) ON CONFLICT(version) DO UPDATE SET '
                   'record=excluded.record, report=COALESCE(excluded.report,publications.report)',
                   (record['version'], canonical(record), canonical(report) if report is not None else None))


def commit(source, *, name=None, league=DEFAULT_LEAGUE, parameters=None, progress=None,
           workers=None, device='cpu', execution=None):
    """Resume the public name’s formal evaluation when it already has a job."""
    workers = worker_count(workers)
    if name is not None:
        name = _alias(name)
    official = CompetitionStore(Path(league).resolve())
    official.verify_execution()
    registered = str(source).startswith('@')
    if registered:
        if parameters is not None:
            raise ValueError('registered policies already include their parameters')
        spec = select_policy(official.directory, source, entries=official.entrants())
        packaged = spec['kind'] == 'package'
    else:
        packaged = (Path(source)/'manifest.json').is_file()
        if packaged:
            if parameters is not None:
                raise ValueError('--params applies to native policies')
            spec = snapshot_bundle(official.directory, source, device=device)
            official.validate_entrant_rules(spec)
        else:
            if device != 'cpu':
                raise ValueError('--device applies to packaged policies')
            spec = snapshot_policy(official.directory, source, parameters)
    if execution:
        from generals_arena.policies.limits import execution_limits, configure
        spec['execution'] = execution_limits({**spec, 'execution': {**spec.get('execution', {}), **execution}})
        for existing in official.entrants().values():
            if existing['kind'] == spec['kind'] and existing['version'] == spec['version']:
                configure(official, existing['entrant_id'], execution)
    public_name = _alias(name or (str(source)[1:] if registered else spec['name']))
    version = public_name
    with process_lock(official.directory, '.registry.lock', blocking=True):
        publications = _publications(official)
        if version in publications:
            record, saved = publications[version]
            if name is not None and name != record['name']:
                raise ValueError(f'this version already uses alias {record["name"]!r}; omit --name to resume')
        else:
            existing = next((e for e in official.entrants().values() if e['name'] == public_name), None)
            alias = public_name
            if existing and alias != existing['name']:
                raise ValueError(f'this version is already committed as {existing["name"]!r}')
            record = {'name': alias, 'version': alias, 'created': time.time()}
            _save(official, record)
    with process_lock(official.directory, f'.commit-{version}.lock'):
        record, saved = _publications(official)[version]
        jobs = {j['id']: j for j in official.jobs()}
        if record.get('job_id') in jobs and jobs[record['job_id']]['status'] == 'complete' and saved and saved['ok']:
            # Old publications only cached the sequential rating. Upgrade the
            # returned snapshot without rerunning games or rewriting history.
            if saved.get('ranking_policy') != RANKING_POLICY:
                boards = official.leaderboards()
                saved.update(ratings=publication_ratings(boards, record['entrant_id']),
                             ranking_policy=RANKING_POLICY, rating_recomputed=True)
            return saved
        if _violations(official, version):
            raise ValueError('policy version has a recorded violation; commit a corrected new version')
        if record.get('job_id') in jobs and jobs[record['job_id']]['status'] == 'failed':
            official.retry(record['job_id'])
        if 'job_id' not in record:
            probe = _preflight(official, spec, progress, workers)
            if not probe['ok']:
                report = {'ok': False, 'phase': 'preflight', 'name': record['name'], 'version': version,
                    'completed_games': 0, 'publication_games': PUBLICATION_GAMES,
                    'timing': probe['timing'], 'violations': probe['violations'],
                    'preflight_report': None, 'report': None}
                return report
            formal = {**spec, 'name': record['name']}
            with process_lock(official.directory, '.registry.lock', blocking=True):
                entrant, job_id = official.add(formal, games=PUBLICATION_GAMES, publication=True)
                record.update(job_id=job_id, entrant_id=entrant['entrant_id'])
                _save(official, record)
        started, error = time.monotonic(), None
        try:
            run_jobs(official, workers=workers, job_id=record['job_id'], progress=progress)
        except Exception as exc:
            error = str(exc)
        boards = json.loads(canonical(official.leaderboards()))
        report = {**summarize(official, record['entrant_id'], record['job_id']),
            'name': record['name'], 'version': version, 'entrant_id': record['entrant_id'],
            'ratings': publication_ratings(boards, record['entrant_id']), 'leaderboards': boards,
            'rating_policy': POLICY, 'ranking_policy': RANKING_POLICY,
            'publication_games': PUBLICATION_GAMES, 'workers': workers,
            'last_run_seconds': time.monotonic()-started, 'report': None,
            'preflight_report': None}
        if error:
            report['ok'], report['execution_error'] = False, error
        report = json.loads(canonical(report))
        _save(official, record, {k: report[k] for k in ('ok', 'name', 'version', 'entrant_id', 'completed_games',
                                                        'ratings', 'ranking_policy', 'publication_games', 'job')})
        return report


def refresh_publications(store):
    """Explicit re-rating replaces published score snapshots, not simulations."""
    boards = store.leaderboards()
    entrants = store.entrants()
    retired = store.retired_entrant_ids()
    for record, report in _publications(store).values():
        if report and report.get('entrant_id') in entrants and report['entrant_id'] not in retired:
            report.update(ratings=publication_ratings(boards, report['entrant_id']),
                          rating_policy=POLICY, ranking_policy=RANKING_POLICY, rating_recomputed=True)
            _save(store, record, report)


def status(league=DEFAULT_LEAGUE):
    official = CompetitionStore(Path(league).resolve())
    official.verify_execution()
    jobs = {j['id']: j for j in official.jobs()}
    commits = [{**record, 'job': jobs.get(record.get('job_id')), 'report': None}
               for record, _ in _publications(official).values()]
    return {'league_directory': str(official.directory), 'commits': commits, 'runs': []}
