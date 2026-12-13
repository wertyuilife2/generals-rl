"""The live leaderboard must agree with a fresh read after an entrant ID repair."""
import pytest

from generals_arena.competitions.leaderboard import LeaderboardStatistics, version_deltas
from generals_arena.competitions.store import CompetitionStore


def _play(store, game_id, participants):
    plan = dict(game_id=game_id, entrant_ids=participants)
    store.insert_plans([plan])
    n = len(participants)
    store.complete_result(dict(**plan, ticks=n, winner_seat=0, placements=list(range(1, n + 1)),
                               elimination_ticks=[None] + list(range(n - 1, 0, -1)),
                               final_alive=[True] + [False] * (n - 1), kills=[n - 1] + [0] * (n - 1)), b'')


def _pair(report, left, right):
    matrix = report['win_matrix']
    ids = matrix['entrant_ids']
    return matrix['cells'][ids.index(left)][ids.index(right)]


@pytest.mark.parametrize('mode', ['1v1', 'ffa'])
@pytest.mark.parametrize('append_before_refresh', [True, False])
def test_cached_matrix_follows_migrated_id_with_or_without_new_games(tmp_path, mode, append_before_refresh):
    store = CompetitionStore.create(tmp_path / 'league')
    old = store.register({'name': 'old', 'kind': 'baseline', 'policy': 'aggressive'})['entrant_id']
    new = store.register({'name': 'new', 'kind': 'baseline', 'policy': 'defensive'})['entrant_id']
    other = store.register({'name': 'other', 'kind': 'baseline', 'policy': 'expansion'})['entrant_id']
    extra = [] if mode == '1v1' else [next(k for k, v in store.entrants().items() if v['name'] == 'random')]
    ref = store.reference
    stats = LeaderboardStatistics(store, mode)
    _play(store, 'first', [old, ref, *extra])
    assert _pair(stats.leaderboard(), old, ref)['games'] == 1

    # Migrate the first result in place, keeping sequence and rating_revision.
    # old is removed in one case and remains registered with zero games in the other.
    with store.connect(write=True) as db:
        db.execute('UPDATE games SET plan=replace(plan,?,?), result=replace(result,?,?)',
                   (old, new, old, new))
        db.execute('UPDATE ratings SET entrant_id=? WHERE entrant_id=?', (new, old))
        if append_before_refresh:
            db.execute('DELETE FROM entrants WHERE id=?', (old,))
    if not append_before_refresh:
        assert _pair(stats.leaderboard(), new, ref)['games'] == 1
    _play(store, 'second', [other, new, *extra])
    report = stats.leaderboard()
    assert report == LeaderboardStatistics(store, mode).leaderboard()
    assert _pair(report, new, ref) == dict(games=1, win_rate=1., draw_rate=0.)
    assert _pair(report, new, other) == dict(games=1, win_rate=0., draw_rate=0.)
    row = next(r for r in report['ranking'] if r['entrant_id'] == new)
    assert row['games'] == 2 and row['win_rate'] == .5
    if mode == '1v1':
        assert row['duel_games'] == 2 and row['duel_win_rate'] == .5

    # An ordinary append still processes exactly the new result, once.
    progress = []
    _play(store, 'third', [ref, new, *extra])
    more = stats.leaderboard(lambda done, total: progress.append((done, total)))
    assert progress == [(3, 3)]
    assert _pair(more, new, ref)['games'] == 2
    assert stats.leaderboard() == more


def test_version_gap_requires_comparable_ratings():
    rows = [dict(kind='cpp', name=f'agent-v{i}', games=4, elo=elo)
            for i, elo in enumerate((50., None, 100., 0.))]
    version_deltas(rows)
    assert [r['elo_delta'] for r in rows] == [None, None, None, -100.]
