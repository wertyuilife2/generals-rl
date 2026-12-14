"""Training evaluation opponents resolved from baselines and workspace heuristics."""
from pathlib import Path
from .artifacts import snapshot_policy


BASELINE_NAMES = ('aggressive', 'expansion', 'defensive', 'random')
HEURISTIC_SOURCES = {
    'kestrel-v7': 'heristic/gpt-6-kestrel/policy-v7.cpp',
    'razor-v8': 'heristic/gpt-6-razor/policy-v8.cpp',
    'aegis-v2': 'heristic/gpt-6-aegis/policy-v2.cpp',
}
HEURISTIC_NAMES = tuple(HEURISTIC_SOURCES)


def training_opponents(directory):
    """Return baseline and workspace heuristic reference specs for RL evaluation."""
    repo_root = Path(__file__).resolve().parents[4]
    opponents = [dict(name=name, kind='baseline', policy=name) for name in BASELINE_NAMES]
    for name, rel in HEURISTIC_SOURCES.items():
        source = repo_root / rel
        if not source.is_file():
            raise FileNotFoundError(f'reference heuristic source missing: {source}')
        spec = snapshot_policy(directory, source, {})
        spec.pop('version', None)
        opponents.append({**spec, 'name': name})
    return opponents
