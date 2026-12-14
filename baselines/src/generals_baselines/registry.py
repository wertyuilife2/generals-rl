"""Registry for the standard arena_policy.h baselines."""
from pathlib import Path

from generals.controllers import make_controllers
from generals.controllers.native import load_arena_policy
from generals.protocol.controller import Controller

AI_KINDS = ("aggressive", "expansion", "defensive", "random")
ANONYMOUS_KINDS = ("anonymous-v1",)
ALL_BASELINES = AI_KINDS + ANONYMOUS_KINDS

_ROOT = Path(__file__).resolve().parent
_BUILTIN_ROOT = _ROOT / "builtin"
_ANONYMOUS_ROOT = _ROOT / "anonymous"


def baseline_source(kind: str) -> Path:
    """Return the C++ entry point of a baseline."""
    key = kind.lower()
    if key in AI_KINDS:
        path = _BUILTIN_ROOT / f"{key}.cpp"
        if not path.is_file():
            raise FileNotFoundError(f"Built-in baseline source missing: {path}")
        return path
    if key in ANONYMOUS_KINDS:
        path = anonymous_source(key) / f"{key}.cpp"
        if not path.is_file():
            raise FileNotFoundError(f"Anonymous baseline source missing: {path}")
        return path
    raise ValueError(f"Unknown baseline {kind!r}; choose from {', '.join(ALL_BASELINES)}")


def anonymous_source(kind: str) -> Path:
    """Return the C++ source directory of an integrated anonymous baseline."""
    key = kind.lower()
    if key not in ANONYMOUS_KINDS:
        raise ValueError(f"Unknown anonymous baseline {kind!r}; choose from {', '.join(ANONYMOUS_KINDS)}")
    path = _ANONYMOUS_ROOT / key
    if not path.is_dir():
        raise FileNotFoundError(f"Anonymous baseline assets missing: {path}")
    return path


def anonymous_execution(kind: str) -> dict:
    """Return default Arena execution limits for an integrated anonymous baseline."""
    key = kind.lower()
    if key not in ANONYMOUS_KINDS:
        raise ValueError(f"Unknown anonymous baseline {kind!r}; choose from {', '.join(ANONYMOUS_KINDS)}")
    return {}


def _create_cpp_controller(source: Path, player_id: int, seed: int) -> Controller:
    try:
        from generals_arena.policies.artifacts import compile_source
        from generals_arena.policies import native as arena_native
    except ModuleNotFoundError:
        return load_arena_policy(source, player_id=player_id, seed=seed)
    # Arena shares compilation within a process and cleans its private
    # directory at exit. Header changes take effect on the next load.
    bundle = compile_source({"path": str(source)})
    controller = arena_native.NativeController(bundle=bundle, player_id=player_id, seed=seed)
    # Inside an isolated Arena worker, DIAGNOSTICS points at the active match
    # journal; Arena's runner calls reset()/reset_batch() on the right lane.
    if arena_native.DIAGNOSTICS is None:
        controller.reset(player_id, seed)
    return controller


def create_controller(kind: str, player_id: int = 0, seed: int = 0) -> Controller:
    return _create_cpp_controller(baseline_source(kind), player_id=player_id, seed=seed)
