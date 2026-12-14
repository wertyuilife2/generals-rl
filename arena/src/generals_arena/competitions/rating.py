"""One current rating rule: raw GoR duels and zero-sum Codeforces FFA.

WAIT participates normally. Only report presentation subtracts its raw GoR
rating. Distinct strategies receive one update; seat rotations share weight.
Pairwise comparisons below measure CI information, not CF update magnitude.
"""
from collections import defaultdict
import math

from generals_arena.util import integer

POLICY = 'gor-relative-codeforces-official-31.4.5-v10'
MODES = ('1v1', 'ffa')
PROVISIONAL_GAMES = 6
PUBLICATION_REPEAT_MAPS = 25


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError('rating mode must be 1v1 or ffa')
    return mode


def rating_mode(result):
    count = len(result['entrant_ids'])
    if not 2 <= count <= 8:
        raise ValueError('rating requires two to eight seats')
    return '1v1' if count == 2 else 'ffa'


def weight_publication_plans(plans, target, exposure, *, available_opponents):
    """Give rotations on the same scheduled map one shared rating weight."""
    weights = {}
    for plan in plans:
        mode = rating_mode(plan)
        opponents = tuple(sorted(set(plan['entrant_ids']) - {target}))
        block = (mode, plan.get('map_seed', plan['game_id']), opponents)
        if block not in weights:
            seen = exposure[mode]
            repeats = max((seen.get(key, 0) for key in opponents), default=0)
            if available_opponents.issubset(opponents):
                weights[block] = 1.
            else:
                weights[block] = (1 + repeats / PUBLICATION_REPEAT_MAPS)**-2
            for key in opponents:
                seen[key] = seen.get(key, 0) + 1
        plan['rating_scale'] = weights[block]


def _rating_weight(result):
    scale = result.get('rating_scale', 1.)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 < scale <= 1:
        raise ValueError('rating_scale must be greater than 0 and at most 1')
    return scale / integer('rating_group_size', result.get('rating_group_size', 1), 1)


def scores(result):
    """The environment supplies official placements, independent of Elo math."""
    return [-rank for rank in result['placements']]


def ranks(result):
    places = scores(result)
    return [1 + sum(other > place for other in places)
            + (sum(other == place for other in places) - 1) / 2 for place in places]


FFA_MEAN = 1000.0
CF_SCALE = 400.0
GO_MIN, GO_MAX = -900.0, 3299.0


def initial_rating(mode):
    validate_mode(mode)
    return 0.0 if mode == '1v1' else FFA_MEAN


def _go_beta(rating):
    return -7 * math.log(3300 - min(GO_MAX, max(GO_MIN, rating)))


def probability(mode, left, right):
    validate_mode(mode)
    difference = (_go_beta(left) - _go_beta(right) if mode == '1v1'
                  else math.log(10) * (left - right) / CF_SCALE)
    return 1 / (1 + math.exp(-max(-700, min(700, difference))))


def slope(mode, rating):
    validate_mode(mode)
    return 7 / (3300 - min(GO_MAX, max(GO_MIN, rating))) if mode == '1v1' else math.log(10) / CF_SCALE


def score(ratings, result, games):
    if result.get('rating_policy', POLICY) != POLICY:
        raise ValueError('unsupported recorded rating policy')
    mode = rating_mode(result)
    seats = defaultdict(list)
    for seat, key in enumerate(result['entrant_ids']):
        seats[key].append(seat)
    # Stable ordering makes duplicate/permuted seats exactly equivalent.
    keys = sorted(seats)
    places = scores(result)
    before = {key: ratings.get(key, initial_rating(mode)) for key in keys}
    weight = _rating_weight(result)
    changes = {}
    for key in keys:
        opponents = [other for other in keys if other != key]
        actual = 1 + sum(sum((places[j] > places[i]) + .5 * (places[j] == places[i])
                            for i in seats[key] for j in seats[other]) / (len(seats[key])*len(seats[other]))
                         for other in opponents)
        seed = 1 + sum(probability(mode, before[other], before[key]) for other in opponents)
        change = dict(before=before[key], after=before[key], delta=0., rank=actual,
                      expected_rank=seed, distinct_opponents=len(opponents),
                      rated_games=games.get(key, 0)+bool(opponents), weight=weight,
                      model='egf-gor' if mode == '1v1' else 'codeforces')
        if opponents:
            if mode == '1v1':
                gain = ((3300 - before[key]) / 200) ** 1.6
                delta = weight * gain * (seed - actual)
                after = min(GO_MAX, max(GO_MIN, before[key] + delta))
                change.update(after=after, delta=after-before[key], update_gain=gain)
            else:
                target = math.sqrt(actual * seed)
                low, high = min(before.values()) - 8000, max(before.values()) + 8000
                for _ in range(64):
                    mid = (low + high) / 2
                    predicted = 1 + sum(probability(mode, before[other], mid) for other in opponents)
                    if predicted > target:
                        low = mid
                    else:
                        high = mid
                performance = (low + high) / 2
                change.update(performance=performance, target_rank=target,
                              raw_delta=(performance-before[key])/2)
        changes[key] = change
    if mode == 'ffa' and len(keys) > 1:
        correction = -math.fsum(c['raw_delta'] for c in changes.values()) / len(keys)
        for change in changes.values():
            delta = weight * (change['raw_delta'] + correction)
            change.update(correction=correction, delta=delta, after=change['before']+delta)
    return changes


def comparisons(result):
    """Yield (left, right, weight, left rank score), once per distinct pair."""
    seats = defaultdict(list)
    places = scores(result)
    for seat, key in enumerate(result['entrant_ids']):
        seats[key].append(seat)
    ids = sorted(seats)
    weight = _rating_weight(result) * (1.0 if len(result['entrant_ids']) == 2 else .5) / max(1, len(ids)-1)
    for index, left in enumerate(ids):
        for right in ids[index+1:]:
            score = sum((places[i] > places[j]) + .5*(places[i] == places[j])
                        for i in seats[left] for j in seats[right]) / (len(seats[left])*len(seats[right]))
            yield left, right, weight, score


_TITLE_BANDS = (
    (None, 'newbie', 'Newbie', '#aaaaaa'),
    (1200, 'pupil', 'Pupil', '#82bf91'),
    (1400, 'specialist', 'Specialist', '#67c7c7'),
    (1600, 'expert', 'Expert', '#7ba9ed'),
    (1900, 'candidate-master', 'Candidate Master', '#c29af0'),
    (2100, 'master', 'Master', '#edbd70'),
    (2300, 'international-master', 'International Master', '#e9a45b'),
    (2400, 'grandmaster', 'Grandmaster', '#ee8585'),
    (2600, 'international-grandmaster', 'International Grandmaster', '#ed6666'),
    (3000, 'legendary-grandmaster', 'Legendary Grandmaster', '#ff5252'),
)


def title_bands():
    return [dict(minimum=minimum, maximum=_TITLE_BANDS[i + 1][0] if i + 1 < len(_TITLE_BANDS) else None,
                 key=key, label=label, color=color)
            for i, (minimum, key, label, color) in enumerate(_TITLE_BANDS)]


def rating_title(elo, rated_games):
    if rated_games < PROVISIONAL_GAMES:
        return dict(key='unrated', label='Unrated', color='#aaaaaa',
                    minimum_games=PROVISIONAL_GAMES, remaining_games=PROVISIONAL_GAMES - rated_games)
    return next(band for band in reversed(title_bands()) if band['minimum'] is None or elo >= band['minimum'])


def score_results(entrants, results, *, mode, reference=None, fit=False, fixed_ratings=None):
    """Rate a schedule online, or fit all duel results on a fixed reference scale."""
    from generals_arena.matches.results import aggregate, win_matrix
    from generals_arena.competitions.uncertainty import RatingUncertainty
    mode = validate_mode(mode)
    fit = fit or fixed_ratings is not None
    if fit and mode != '1v1':
        raise ValueError('calibrated GoR evaluation requires a 1v1 profile')
    ids = [entry['entrant_id'] if isinstance(entry, dict) else entry for entry in entrants]
    if len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError('provide at least two distinct rating participants')
    if reference is not None and (reference not in ids or mode != '1v1'):
        raise ValueError('a display reference must be a participating 1v1 policy')
    ratings = dict.fromkeys(ids, initial_rating(mode))
    counts = dict.fromkeys(ids, 0)
    uncertainty = RatingUncertainty(mode)
    seen = set()
    rows = list(results)
    for result in rows:
        if result.get('policy_error') or result.get('reason') == 'policy_error':
            raise ValueError('failed matches cannot become rating evidence')
        if result['game_id'] in seen:
            raise ValueError('duplicate game cannot become additional rating evidence')
        if rating_mode(result) != mode or set(result['entrant_ids']) - ratings.keys():
            raise ValueError('match does not belong to this rating pool and roster')
        seen.add(result['game_id'])
        result.update(rating_policy=POLICY, rating_mode=mode, ranks=ranks(result))
        if not fit:
            changes = score(ratings, result, counts)
            result['rating_changes'] = changes
            for key, change in changes.items():
                ratings[key], counts[key] = change['after'], change['rated_games']
        else:
            result.pop('rating_changes', None)
        uncertainty.add(result)
    fit_info = {}
    if fit:
        from generals_arena.competitions.calibration import fit_ratings
        ratings, intervals, fit_info = fit_ratings(ids, rows, reference, fixed_ratings)
    offset = ratings[reference] if reference is not None else 0.
    ranking = [{'entrant_id': key, 'raw_elo': ratings[key], 'elo': ratings[key] - offset,
                'anchor': key == reference, **aggregate(rows, key)} for key in ids]
    report = {'rating_policy': POLICY, 'rating_mode': mode,
              'rating_model': 'egf-gor' if mode == '1v1' else 'codeforces',
              'anchor': reference, 'rating_offset': offset,
              'rating_mean': FFA_MEAN if mode == 'ffa' else None,
              'ranking': ranking, 'games': len(rows), 'win_matrix': win_matrix(rows), **fit_info}
    if fit:
        for row in ranking:
            row.update(elo_ci=intervals[row['entrant_id']], ci_blocks=uncertainty.blocks[row['entrant_id']])
    else:
        uncertainty.annotate(report)
    ranking.sort(key=lambda row: (-row['elo'], row['entrant_id']))
    return {**report, 'raw_ratings': ratings}
