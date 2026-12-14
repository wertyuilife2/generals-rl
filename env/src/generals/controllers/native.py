"""Lightweight local loader for standard arena_policy.h (ABI 2) C++ policies.

Used by env simulation and standalone callers without requiring generals-arena.
"""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import weakref

import numpy as np

from generals.backends._build import build_shared
from generals.core.state import Action

PROTOCOL_INCLUDE = Path(__file__).resolve().parents[1] / "protocol"


class _ArenaMoveResult(C.Structure):
    _fields_ = [(name, C.c_int64) for name in (
        "player", "action", "valid", "source", "target", "moved",
        "captured", "eliminated", "target_owned",
    )]


class _ArenaObservation(C.Structure):
    _fields_ = [
        ("width", C.c_int), ("height", C.c_int), ("players", C.c_int), ("player", C.c_int),
        ("tick", C.c_int64), ("general_pos", C.c_int),
        ("terrain", C.c_void_p), ("structure", C.c_void_p), ("owner", C.c_void_p),
        ("army", C.c_void_p), ("visible", C.c_void_p), ("alive", C.c_void_p),
        ("total_army", C.c_void_p), ("total_land", C.c_void_p), ("total_cities", C.c_void_p),
        ("fog_obstacles", C.c_void_p), ("has_kill", C.c_void_p), ("warn_afk", C.c_void_p),
        ("neutralize_in", C.c_void_p), ("previous", C.POINTER(_ArenaMoveResult)),
    ]


def _resolve_source(source: Path) -> Path:
    path = Path(source).resolve()
    if path.is_dir():
        cpps = sorted(path.glob("*.cpp"))
        if len(cpps) != 1:
            raise ValueError(f"policy directory must contain exactly one .cpp file: {path}")
        path = cpps[0]
    if not path.is_file() or path.suffix != ".cpp":
        raise ValueError(f"policy source must be a .cpp file: {path}")
    return path


@lru_cache(maxsize=32)
def _load_library(source_path: str):
    path = Path(source_path)
    lib, metadata = build_shared(
        path,
        name=f"policy-{path.stem}",
        include_dirs=[PROTOCOL_INCLUDE, path.parent],
    )
    lib.arena_create.argtypes = [C.c_int, C.c_uint64, C.c_char_p]
    lib.arena_create.restype = C.c_void_p
    lib.arena_act.argtypes = [C.c_void_p, C.POINTER(_ArenaObservation)]
    lib.arena_act.restype = C.c_int64
    lib.arena_destroy.argtypes = [C.c_void_p]
    lib.arena_destroy.restype = None
    return lib, metadata


def _c_array(value, dtype):
    arr = np.asarray(value, dtype=dtype)
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


class ArenaPolicyController:
    """Lightweight Controller wrapper around any 3-function arena_policy.h C++ source."""

    batch_device = "cpu"

    def __init__(self, source, player_id: int = 0, seed: int = 0, params_json: str = "{}"):
        self._source = _resolve_source(source)
        self._params = params_json.encode("utf-8")
        self._lib, self.native_metadata = _load_library(str(self._source))
        self._handle = None
        self._finalizer = None
        self._previous = None
        self._children = []
        self._seats = None
        self._actions = None
        self.reset(player_id, seed)

    def reset(self, player_id: int, seed: int) -> None:
        self.close()
        self.player_id = int(player_id)
        self._previous = None
        self._handle = self._lib.arena_create(self.player_id, int(seed) & 0xFFFFFFFFFFFFFFFF, self._params)
        if not self._handle:
            raise RuntimeError(f"arena_create failed for {self._source}")
        self._finalizer = weakref.finalize(self, self._lib.arena_destroy, self._handle)

    def close(self) -> None:
        children, self._children = self._children, []
        for child in children:
            child.close()
        finalizer, self._finalizer = self._finalizer, None
        if finalizer is not None:
            finalizer()
        self._handle = None
        self._previous = None

    def act(self, observation) -> Action:
        if not self._handle:
            raise RuntimeError("controller is closed; reset it before acting")
        obs = observation
        if getattr(obs, "terminated", False):
            return Action.wait()
        players = len(obs.alive)
        terrain = _c_array(obs.terrain, np.uint8)
        structure = _c_array(obs.structure, np.uint8)
        owner = _c_array(obs.owner, np.int16)
        army = _c_array(obs.army, np.int64)
        visible = _c_array(obs.visible, np.uint8)
        alive = _c_array(obs.alive, np.uint8)
        fog_raw = getattr(obs, "fog_obstacles", None)
        fog_obstacles = (
            _c_array(fog_raw, np.uint8) if fog_raw is not None
            else np.zeros(obs.height * obs.width, dtype=np.uint8)
        )
        stats = getattr(obs, "stats", None)
        total_army = _c_array(stats.army, np.int64) if stats is not None else np.zeros(players, dtype=np.int64)
        total_land = _c_array(stats.territory, np.int64) if stats is not None else np.zeros(players, dtype=np.int64)
        total_cities = _c_array(stats.cities, np.int64) if stats is not None else np.zeros(players, dtype=np.int64)
        has_kill_raw = getattr(obs, "has_kill", None)
        has_kill = _c_array(has_kill_raw, np.uint8) if has_kill_raw is not None else np.zeros(players, dtype=np.uint8)
        warn_afk_raw = getattr(obs, "warn_afk", None)
        warn_afk = _c_array(warn_afk_raw, np.uint8) if warn_afk_raw is not None else np.zeros(players, dtype=np.uint8)
        neut_raw = getattr(obs, "neutralize_in", None)
        neutralize_in = _c_array(neut_raw, np.float64) if neut_raw is not None else np.full(players, -1.0, dtype=np.float64)
        general_pos = int(getattr(obs, "general_pos", -1))
        prev_ptr = C.pointer(self._previous) if self._previous is not None else None
        native = _ArenaObservation(
            obs.width, obs.height, players, int(obs.player_id), int(obs.tick), general_pos,
            terrain.ctypes.data, structure.ctypes.data, owner.ctypes.data, army.ctypes.data,
            visible.ctypes.data, alive.ctypes.data, total_army.ctypes.data, total_land.ctypes.data,
            total_cities.ctypes.data, fog_obstacles.ctypes.data, has_kill.ctypes.data,
            warn_afk.ctypes.data, neutralize_in.ctypes.data, prev_ptr,
        )
        encoded = int(self._lib.arena_act(self._handle, C.byref(native)))
        self._previous = None
        if encoded < 0:
            raise RuntimeError(f"arena_act returned invalid encoding {encoded}")
        return Action.decode(encoded)

    def on_result(self, result) -> None:
        if not self._handle:
            return
        code = int(result.action.encode()) if result.action.source >= 0 or int(result.action.kind) == 0 else 0
        self._previous = _ArenaMoveResult(
            int(result.player_id), code, int(result.valid), int(result.source), int(result.target),
            int(getattr(result, "moved", 0)), int(getattr(result, "captured", False)),
            -1 if getattr(result, "eliminated", None) is None else int(result.eliminated),
            int(getattr(result, "target_owned", False)),
        )

    def reset_batch(self, player_ids, seeds) -> None:
        self.close()
        if not len(player_ids) or len(player_ids) != len(seeds):
            raise ValueError("one player id and seed are required per lane")
        self._seats = np.asarray(player_ids, dtype=np.int64)
        self._actions = np.zeros(len(seeds), dtype=np.int64)
        self._children = [
            ArenaPolicyController(self._source, int(seat), int(seed), self._params.decode("utf-8"))
            for seat, seed in zip(player_ids, seeds, strict=True)
        ]

    def act_batch(self, raw):
        if not self._children:
            raise RuntimeError("reset_batch must be called before act_batch")
        if not np.array_equal(raw["player_ids"], self._seats):
            raise ValueError("observation player_ids differ from reset_batch")
        state = raw["state"]
        height, width = int(raw["height"]), int(raw["width"])
        players = int(state["alive"].shape[1])
        size = height * width
        terrain_all = _c_array(state["terrain"], np.uint8)
        structure_all = _c_array(state["structure"], np.uint8)
        owner_all = _c_array(state["owner"], np.int16)
        army_all = _c_array(state["army"], np.int64)
        visible_all = _c_array(raw["visible"], np.uint8)
        alive_all = _c_array(state["alive"], np.uint8)
        fog_all = _c_array(raw["fog_obstacles"], np.uint8) if "fog_obstacles" in raw else np.zeros((len(self._children), size), np.uint8)
        has_kill_all = _c_array(state["has_kill"], np.uint8) if "has_kill" in state else np.zeros((len(self._children), players), np.uint8)
        warn_afk_all = _c_array(state["warn_afk"], np.uint8) if "warn_afk" in state else np.zeros((len(self._children), players), np.uint8)
        neut_all = _c_array(state["neutralize_in"], np.float64) if "neutralize_in" in state else np.full((len(self._children), players), -1.0, np.float64)
        stats_all = _c_array(raw["stats"], np.int64) if "stats" in raw else np.zeros((len(self._children), players, 3), np.int64)
        gpos_all = raw.get("general_pos")
        ticks = state["tick"]
        terminated = state["terminated"]
        active = raw["active"]
        for lane, child in enumerate(self._children):
            if not active[lane] or terminated[lane]:
                self._actions[lane] = 0
                continue
            total_army = np.ascontiguousarray(stats_all[lane, :, 0])
            total_land = np.ascontiguousarray(stats_all[lane, :, 1])
            total_cities = np.ascontiguousarray(stats_all[lane, :, 2])
            gpos = int(gpos_all[lane]) if gpos_all is not None else -1
            prev_ptr = C.pointer(child._previous) if child._previous is not None else None
            native = _ArenaObservation(
                width, height, players, child.player_id, int(ticks[lane]), gpos,
                terrain_all[lane].ctypes.data, structure_all[lane].ctypes.data,
                owner_all[lane].ctypes.data, army_all[lane].ctypes.data,
                visible_all[lane].ctypes.data, alive_all[lane].ctypes.data,
                total_army.ctypes.data, total_land.ctypes.data, total_cities.ctypes.data,
                fog_all[lane].ctypes.data, has_kill_all[lane].ctypes.data,
                warn_afk_all[lane].ctypes.data, neut_all[lane].ctypes.data, prev_ptr,
            )
            self._actions[lane] = int(child._lib.arena_act(child._handle, C.byref(native)))
            child._previous = None
        return self._actions

    def on_result_batch(self, raw) -> None:
        if not self._children:
            raise RuntimeError("reset_batch must be called before on_result_batch")
        moves, actions, active = raw["moves"], raw["actions"], raw["active"]
        for lane, child in enumerate(self._children):
            if not active[lane]:
                continue
            row = moves[lane]
            if not row[0]:
                continue
            act_code = int(actions[lane])
            source = (act_code - 1) // 8 if act_code > 0 else -1
            child._previous = _ArenaMoveResult(
                child.player_id, act_code, int(row[1]), source, int(row[3]),
                int(row[4]), int(row[5]), int(row[6]), int(row[7]),
            )


def load_arena_policy(source, player_id: int = 0, seed: int = 0, params_json: str = "{}") -> ArenaPolicyController:
    """Compile and instantiate a local arena_policy.h C++ policy without requiring Arena."""
    return ArenaPolicyController(source, player_id=player_id, seed=seed, params_json=params_json)
