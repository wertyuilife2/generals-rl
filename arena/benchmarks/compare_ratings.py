"""Compare online and joint ratings by holding out complete maps, without writes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from generals_arena.competitions.batch_ratings import POINTS, batch_board, map_key, read_snapshot
from generals_arena.competitions.rating import comparisons, initial_rating, probability, score
from generals_arena.util import digest


def _online(train, mode):
    ratings, counts = {}, {}
    for game in train:
        target = game.get('rating_target')
        for key, change in score(ratings, game, counts).items():
            if target is None or key == target:
                ratings[key] = change['after']
                counts[key] = change['rated_games']
            else:
                ratings.setdefault(key, initial_rating(mode))
    return ratings


def _fold(game):
    # Production maps have a hex initial_digest. Hash the fallback key in older fixtures.
    code = map_key(game)
    try:
        return int(code[:12], 16) % 5
    except ValueError:
        return int(digest(code)[:12], 16) % 5


def compare(entrants, rows, mode, reference):
    """Five-fold interpolation on the realized schedule, not a future forecast."""
    split = [(_fold(row), row) for row in rows]
    totals = Counter()
    for fold in range(5):
        train = [row for i, row in split if i != fold]
        test = [row for i, row in split if i == fold]
        if not test:
            continue
        online = _online(train, mode)
        fitted = batch_board(entrants, train, mode, reference)
        batch = {r['entrant_id']: r['rating'] for r in fitted['ranking']}
        groups = Counter((map_key(row), tuple(sorted(row['entrant_ids']))) for row in test)
        for game in test:
            ids = tuple(sorted(game['entrant_ids']))
            size = max(len(ids), groups[map_key(game), ids])
            pairs = list(comparisons(game))
            for a, b, _, outcome in pairs:
                if a not in batch or b not in batch:
                    totals['skipped_pairs'] += 1
                    continue
                weight = 1 / size / len(pairs)
                totals['weight'] += weight
                live = probability(mode, online[a], online[b])
                joint = 1 / (1 + math.exp((batch[b] - batch[a]) / POINTS))
                for label, p in (('online', live), ('batch', joint)):
                    p = min(1 - 1e-15, max(1e-15, p))
                    totals[label + '_log_loss'] -= weight * (outcome * math.log(p) +
                                                            (1 - outcome) * math.log1p(-p))
                    totals[label + '_brier'] += weight * (outcome - p)**2
    result = dict(games=len(rows), skipped_pairs=totals['skipped_pairs'], weight=totals['weight'])
    if totals['weight']:
        for metric in ('online_log_loss', 'batch_log_loss', 'online_brier', 'batch_brier'):
            result[metric] = totals[metric] / totals['weight']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    entrants, meta, pools = read_snapshot(args.directory, replay_online=True)
    print(json.dumps({m: compare(entrants, rows, m, meta['rating_reference'])
                      for m, rows in pools.items()}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
