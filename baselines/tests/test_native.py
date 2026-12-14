"""Standard arena_policy.h native loader, seat isolation, and map-size resilience."""
from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest

from generals import MapConfig
from generals.controllers.native import load_arena_policy
from generals.core.mapgen import generate_map
from generals.core.observation import observe
from generals_baselines import AI_KINDS, baseline_source, create_controller


def test_native_policy_isolation_and_lightweight_env_loader():
    state = generate_map(MapConfig(15, 17, 4), 94)
    left = create_controller("random", 0, 7)
    right = create_controller("random", 1, 7)
    local = load_arena_policy(baseline_source("random"), player_id=0, seed=7)
    try:
        a_left = left.act(observe(state, 0))
        a_local = local.act(observe(state, 0))
        assert a_left == a_local
        right.act(observe(state, 1))
        left.close()
        with pytest.raises(RuntimeError, match="reset"):
            left.act(observe(state, 0))
        left.reset(0, 7)
        fresh = create_controller("random", 0, 7)
        try:
            assert left.act(observe(state, 0)) == fresh.act(observe(state, 0))
        finally:
            fresh.close()
    finally:
        left.close(); right.close(); local.close()

    # Local env loader also loads anonymous-v1 (Flobot) directly without Arena.
    flobot_local = load_arena_policy(baseline_source("anonymous-v1"), player_id=0, seed=42)
    flobot_arena = create_controller("anonymous-v1", player_id=0, seed=42)
    try:
        obs = observe(generate_map(MapConfig(19, 19, 2), 42), 0)
        assert flobot_local.act(obs) == flobot_arena.act(obs)
    finally:
        flobot_local.close(); flobot_arena.close()

    code = (
        "from generals_baselines import create_controller; "
        "c = create_controller('aggressive'); c.close(); "
        "import sys; assert 'torch' not in sys.modules and 'generals_rl' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_noncontiguous_observations_are_handled_without_modification():
    state = generate_map(MapConfig(15, 17, 2), 5)
    obs = observe(state, 0)
    changes = {
        key: np.asfortranarray(getattr(obs, key))
        for key in ("terrain", "structure", "owner", "army", "visible")
    }
    alternate = replace(obs, **changes)
    for policy in AI_KINDS:
        a = load_arena_policy(baseline_source(policy), player_id=0, seed=55)
        b = load_arena_policy(baseline_source(policy), player_id=0, seed=55)
        try:
            assert a.act(obs) == b.act(alternate)
        finally:
            a.close(); b.close()
    for key in changes:
        np.testing.assert_array_equal(changes[key], getattr(obs, key))


@pytest.mark.parametrize("kind", AI_KINDS)
def test_planner_scratch_storage_survives_map_size_changes(kind):
    reused = load_arena_policy(baseline_source(kind), player_id=0, seed=31)
    try:
        for width, height in [(15, 17), (33, 35), (15, 63), (63, 15), (17, 15), (15, 17)]:
            state = generate_map(MapConfig(width, height, 2), 45)
            general = int(state.general_pos[0])
            y, x = divmod(general, width)
            yy, xx = np.indices(state.owner.shape)
            domain = (
                (abs(yy - y) + abs(xx - x) <= 4)
                & (state.layout.terrain == 0)
                & (state.structure != 2)
            )
            state.owner[domain] = 0
            state.army[domain] = 20
            state.army.ravel()[general] = 30
            action = reused.act(observe(state, 0))
            assert 0 <= action.encode() <= width * height * 8
    finally:
        reused.close()
