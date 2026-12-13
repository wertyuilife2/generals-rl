"""Statistical invariants of the read-only, map-weighted leaderboard."""
import math

import pytest

from generals_arena.competitions.batch_ratings import POINTS, PRIOR_SD, batch_board


def _game(board, ids='ab', places=(1, 2)):
    return dict(initial_digest=str(board), entrant_ids=list(ids), placements=list(places))


def _board(games, mode='1v1', *, names='ab', resamples=0):
    return batch_board({k: k for k in names}, games, mode, 'b', resamples=resamples)


def test_order_independent_including_intervals_and_old_rating_metadata():
    rows = [_game(i, 'abc', (1, 2, 3) if i % 3 else (3, 1, 2)) for i in range(10)]
    expected = _board(rows, 'ffa', names='abc', resamples=40)
    for r in rows:
        r['entrant_ids'].reverse()
        r['placements'].reverse()
        r.update(rating_scale=.01, rating_group_size=1, rating_target='a',
                 rating_changes={'a': {'after': 800}}, sequence=9)
    assert _board(reversed(rows), 'ffa', names='cba', resamples=40) == expected
    lo, hi = expected['ranking'][1]['gap_to_first_interval']
    assert lo < hi


def test_duel_solution_satisfies_regularized_likelihood_and_stays_finite():
    # Ten unanimous maps, plus a tied map. For two players the fitted
    # strengths are d/2 and -d/2 before the reference is subtracted.
    games = [_game(i) for i in range(10) for _ in range(2)]
    games += [_game(10, places=(1, 1))] * 2
    leader, ref = _board(games)['ranking']
    assert ref['rating'] == 0
    d = leader['rating'] / POINTS
    assert math.isfinite(d) and d > 0
    assert 10.5 - 11 / (1 + math.exp(-d)) == pytest.approx(d / (2 * PRIOR_SD**2))


def test_shared_maps_resampled_as_a_unit_even_across_rosters():
    games = [_game(i, ids) for i in range(8) for ids in ('ab', 'ba', 'bc', 'cb')]
    report = _board(games, names='abc', resamples=20)
    assert report['maps'] == 8
    for row in report['ranking']:
        assert row['maps'] == 8
        assert row['rank'] == 1
        assert row['rating_interval'] == [0, 0]


def test_perfect_record_stays_provisional_even_on_many_maps():
    games = [_game(i) for i in range(20) for _ in range(2)]
    for row in _board(games, resamples=10)['ranking']:
        assert row['provisional'] and row['one_sided']
        assert row['rating_interval'] is None
    games.append(_game(20, places=(1, 1)))
    for row in _board(games, resamples=10)['ranking']:
        assert not row['one_sided'] and not row['provisional']
        assert row['rating_interval'] is not None


def test_truncated_rotations_and_repeated_games_are_capped_by_roster():
    games = [_game(1)] * 4 + [dict(_game(2), rating_group_size=1, rating_scale=.02)]
    report = _board(games, resamples=10)
    assert report['partial_groups'] == 1
    leader, other = report['ranking']
    assert leader['maps'] == 2 and leader['games'] == 5
    assert leader['exposure'] == 1.5
    assert leader['provisional'] and leader['rating_interval'] is None
    assert other['gap_to_first_interval'] is None
    assert leader['rating'] == _board([_game(1)] * 2 + [_game(2)])['ranking'][0]['rating']


def test_ffa_uses_official_placements_and_normalizes_each_full_map():
    games = [dict(_game(1, 'cab', (3, 1, 2)), winner_seat=None, reason='tick_limit')] * 3
    a, b, c = _board(games, 'ffa', names='abc')['ranking']
    assert [r['name'] for r in (a, b, c)] == list('abc')
    assert sum(r['rating'] for r in (a, b, c)) == pytest.approx(3000)
    # The leader only occurs in the first of the two Plackett-Luce choices.
    x, y, z = [(r['rating'] - 1000) / POINTS for r in (a, b, c)]
    p = math.exp(x) / sum(map(math.exp, (x, y, z)))
    assert x / PRIOR_SD**2 == pytest.approx(.5 * (1 - p))


def test_ffa_repeated_entrants_no_self_credit_and_disconnected_pools():
    games = [_game(1, 'aba', (1, 2, 3)), _game(2, 'ccc', (1, 2, 3))]
    result = _board(games, 'ffa', names='abc')
    assert [r['rating'] for r in result['ranking']] == [1000, 1000]
    assert result['fitted_games'] == 1
    assert result['unranked'][0]['reason'] == 'no_cross_play'
    games += [_game(3, 'cde', (1, 1, 3))]
    result = _board(games, 'ffa', names='abcde')
    assert [r['name'] for r in result['ranking']] == list('cde')
    assert [r['rank'] for r in result['ranking']] == [1, 1, 3]
    assert all(r['reason'] == 'disconnected' for r in result['unranked'])


def test_reject_mixed_pools_and_invalid_resample_count():
    with pytest.raises(ValueError, match='mixed'):
        _board([_game(0)], 'ffa')
    for invalid in (-1, 1):
        with pytest.raises(ValueError, match='resamples'):
            _board([], resamples=invalid)
