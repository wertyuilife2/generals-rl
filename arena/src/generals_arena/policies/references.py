"""Training opponents use their installed Arena sources."""
import json
from pathlib import Path
from .artifacts import snapshot_policy


BASELINE_NAMES = ('aggressive', 'expansion', 'defensive', 'random')
HEURISTIC_NAMES = ('kestrel-v7', 'razor-v8', 'aegis-v2')


def training_opponents(directory):
    """Use the installed sources for training opponents."""
    opponents = [dict(name=name, kind='baseline', policy=name) for name in BASELINE_NAMES]
    for name in HEURISTIC_NAMES:
        source = Path(__file__).with_name('reference_sources') / name
        parameters = json.loads((source / 'params.json').read_text())
        spec = snapshot_policy(directory, source / 'policy.cpp', parameters)
        spec.pop('version', None)
        opponents.append({**spec, 'name': name})
    return opponents
