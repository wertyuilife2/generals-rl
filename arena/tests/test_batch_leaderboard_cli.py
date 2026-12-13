"""Batch leaderboard reads the real league without changing official ratings."""
from contextlib import closing
import json
import math
import sqlite3

import pytest

from generals_arena.cli import main
from generals_arena.competitions.config import LeagueConfig
from generals_arena.competitions.schedules import fixed_seats
from generals_arena.competitions.store import CompetitionStore


def _report(store, capsys, *options):
    assert main(['league', 'leaderboard', str(store.directory), '--json', *options]) == 0
    return json.loads(capsys.readouterr().out)


def _record_map(store, order, seed):
    """Keep the same finish order by entrant through every seat rotation."""
    plans = fixed_seats(store.config, order, len(order), seed, f'map-{seed}', {'mode': 'auto'})
    store.insert_plans(plans)
    for plan in plans:
        places = [order.index(key) + 1 for key in plan['entrant_ids']]
        store.complete_result({
            **plan, 'ticks': 8, 'winner_seat': places.index(1), 'placements': places,
            'elimination_ticks': [None if p == 1 else 10 - p for p in places],
            'final_alive': [p == 1 for p in places],
        }, b'')


@pytest.fixture
def league(tmp_path):
    store = CompetitionStore.create(tmp_path / 'league', LeagueConfig(player_counts=(2, 3)))
    for name in ('aggressive', 'defensive', 'expansion'):
        store.register({'name': name, 'kind': 'baseline', 'policy': name})
    ids = {entry['name']: key for key, entry in store.entrants().items()}
    _record_map(store, [ids['aggressive'], ids['WAIT']], 1)
    _record_map(store, [ids['aggressive'], ids['defensive'], ids['random']], 2)
    store.insert_plans(fixed_seats(store.config, [ids['expansion'], ids['random']],
                                   2, 3, 'pending', {'mode': 'auto'}))
    return store


def test_batch_empty_league_does_not_rank_initial_ratings(tmp_path, capsys):
    store = CompetitionStore.create(tmp_path / 'empty', LeagueConfig(player_counts=(2, 3)))
    report = _report(store, capsys, '--batch')
    assert set(report) == {'1v1', 'ffa'}
    for pool in report.values():
        assert pool['completed_games'] == 0
        assert pool['ranking'] == []
        assert {row['entrant_id'] for row in pool['unranked']} == set(store.entrants())
        assert all(row['reason'] for row in pool['unranked'])


def test_batch_json_separates_pools_counts_maps_and_ignores_pending(league, capsys):
    report = _report(league, capsys, '--batch')
    assert set(report) == {'1v1', 'ffa'}
    ids = {entry['name']: key for key, entry in league.entrants().items()}
    for mode, names in [('1v1', ['aggressive', 'WAIT']), ('ffa', ['aggressive', 'defensive', 'random'])]:
        pool = report[mode]
        assert pool['rating_model'] and pool['rating_model'] not in ('egf-gor', 'codeforces')
        assert pool['completed_games'] == len(names)
        assert [row['name'] for row in pool['ranking']] == names
        for rank, row in enumerate(pool['ranking'], 1):
            assert row['rank'] == rank and row['retired'] is False
            assert row['entrant_id'] == ids[row['name']]
            assert math.isfinite(row['rating'])
            assert row['maps'] == 1 and row['games'] == len(names)
        assert {row['name'] for row in pool['unranked']} == set(ids) - set(names)
        assert _report(league, capsys, '--batch', '--mode', mode) == {mode: pool}


def test_batch_duels_need_a_path_to_the_reference(league, capsys):
    ids = {entry['name']: key for key, entry in league.entrants().items()}
    _record_map(league, [ids['defensive'], ids['random']], 4)
    pool = _report(league, capsys, '--batch', '--mode', '1v1')['1v1']
    assert pool['completed_games'] == 4
    assert {row['name'] for row in pool['ranking']} == {'aggressive', 'WAIT'}
    assert {row['name'] for row in pool['unranked']} == {'defensive', 'random', 'expansion'}
    _record_map(league, [ids['aggressive'], ids['defensive']], 5)
    connected = _report(league, capsys, '--batch', '--mode', '1v1')['1v1']
    assert {row['name'] for row in connected['ranking']} == {'aggressive', 'WAIT', 'defensive', 'random'}


def test_batch_retirement_changes_visibility_only(league, capsys):
    before = _report(league, capsys, '--batch')
    league.set_retired('@aggressive')
    visible = _report(league, capsys, '--batch')
    all_rows = _report(league, capsys, '--batch', '--all')
    for mode, pool in before.items():
        expected = {row['name']: row['rating'] for row in pool['ranking']}
        assert {row['name']: row['rating'] for row in all_rows[mode]['ranking']} == expected
        assert [row['name'] for row in all_rows[mode]['ranking'] if row['retired']] == ['aggressive']
        del expected['aggressive']
        assert {row['name']: row['rating'] for row in visible[mode]['ranking']} == expected
        assert visible[mode]['completed_games'] == pool['completed_games']


def test_batch_is_read_only_and_preserves_official_leaderboards(league, capsys):
    official = _report(league, capsys, '--all')
    # data_version on a separate connection detects commits even outside the ratings table.
    with closing(sqlite3.connect(league.path.as_uri() + '?mode=ro', uri=True)) as observer:
        before = observer.execute('PRAGMA data_version').fetchone()
        _report(league, capsys, '--batch')
        _report(league, capsys, '--batch', '--all')
        assert observer.execute('PRAGMA data_version').fetchone() == before
    assert _report(league, capsys, '--all') == official
