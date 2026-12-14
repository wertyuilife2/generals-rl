"""Black-box behavior tests for information boundaries, determinism, and packaging."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from generals.core.engine import CoreEngine
from generals.core.observation import observe
from generals.controllers.native import load_arena_policy
from generals.protocol.actions import Direction
from generals.core.state import (
    Action, ActionKind, EMPTY, GameState, MapLayout, Structure, Terrain,
)
from generals_baselines import (
    AI_KINDS, ALL_BASELINES, ANONYMOUS_KINDS,
    anonymous_execution, anonymous_source, baseline_source,
    create_controller, make_controllers,
)


def board(height=5, width=6, army=10):
    terrain = np.zeros((height, width), dtype=np.uint8)
    structure = np.zeros_like(terrain)
    owner = np.full((height, width), EMPTY, dtype=np.int16)
    armies = np.zeros((height, width), dtype=np.int64)
    structure[0, 0] = structure[-1, -1] = Structure.GENERAL
    owner[0, 0], owner[-1, -1] = 0, 1
    armies[0, 0], armies[-1, -1] = army, 1
    return GameState(
        MapLayout(terrain), structure, owner, armies,
        np.ones(2, dtype=bool), np.array([0, height * width - 1], dtype=np.int32),
    )


_CANDIDATE = Path(__file__).resolve().parents[1] / "anonymous-v2"


class ControllerTests(unittest.TestCase):
    def test_enclosed_player_waits_without_recursion(self):
        state = board()
        terrain = state.layout.terrain.copy()
        terrain[0, 1] = terrain[1, 0] = Terrain.MOUNTAIN
        state.layout = MapLayout(terrain)
        for kind in AI_KINDS:
            with self.subTest(kind=kind):
                controller = create_controller(kind, seed=7)
                try:
                    for _ in range(5):
                        self.assertEqual(controller.act(observe(state, 0)), Action.wait())
                finally:
                    controller.close()

    def test_same_seed_reproduces_decisions(self):
        obs = observe(board(), 0)
        for kind in AI_KINDS:
            with self.subTest(kind=kind):
                first = create_controller(kind, seed=99)
                second = create_controller(kind, seed=99)
                third = create_controller(kind, seed=99)
                try:
                    self.assertEqual([first.act(obs) for _ in range(12)],
                                     [second.act(obs) for _ in range(12)])
                    first.reset(0, 99)
                    self.assertEqual(first.act(obs), third.act(obs))
                finally:
                    first.close(); second.close(); third.close()

    def test_hidden_map_changes_cannot_change_decisions(self):
        first = board(7, 7)
        second = first.copy()
        terrain = second.layout.terrain.copy()
        terrain[2:6, 2:6] = Terrain.MOUNTAIN
        second.layout = MapLayout(terrain)
        obs1, obs2 = observe(first, 0), observe(second, 0)
        np.testing.assert_array_equal(obs1.terrain, obs2.terrain)
        for kind in AI_KINDS:
            left = create_controller(kind, seed=11)
            right = create_controller(kind, seed=11)
            try:
                self.assertEqual(left.act(obs1), right.act(obs2))
            finally:
                left.close(); right.close()

    def test_initial_expansion_and_legal_actions(self):
        for kind in AI_KINDS:
            with self.subTest(kind=kind):
                state = board(5, 6, army=20)
                engine = CoreEngine(state, debug=True)
                ai = create_controller(kind, seed=8)
                moved = False
                try:
                    for _ in range(25):
                        if state.terminated:
                            break
                        action = ai.act(observe(state, 0))
                        result = engine.step([action, Action.wait()]).moves[0]
                        self.assertTrue(result.valid)
                        moved |= (action.kind == ActionKind.MOVE)
                        ai.on_result(result)
                finally:
                    ai.close()
                self.assertTrue(moved)
                self.assertGreater(int(np.count_nonzero(state.owner == 0)), 1)

    def test_dead_or_single_survivor_observation_waits(self):
        obs = replace(observe(board(), 0), alive=np.array([True, False], dtype=bool))
        for kind in AI_KINDS:
            ai = create_controller(kind, seed=12)
            try:
                self.assertEqual(ai.act(obs), Action.wait())
            finally:
                ai.close()

    def test_factory_uses_reproducible_independent_seat_streams(self):
        state = board(7, 7, army=20)
        obs0, obs1 = observe(state, 0), observe(state, 1)
        first = make_controllers(["aggressive", "random"], 123)
        second = make_controllers(["aggressive", "random"], 123)
        try:
            self.assertEqual(first[0].act(obs0), second[0].act(obs0))
            self.assertEqual(first[1].act(obs1), second[1].act(obs1))
        finally:
            for c in (*first, *second):
                c.close()

    def test_all_baseline_sources_are_packaged_and_discoverable(self):
        self.assertEqual(ANONYMOUS_KINDS, ("anonymous-v1",))
        self.assertEqual(ALL_BASELINES, AI_KINDS + ANONYMOUS_KINDS)
        for kind in AI_KINDS:
            self.assertTrue(baseline_source(kind).is_file())
        for kind in ANONYMOUS_KINDS:
            source = baseline_source(kind)
            self.assertTrue(source.is_file())
            self.assertEqual(source, anonymous_source(kind) / f"{kind}.cpp")
            self.assertEqual(anonymous_execution(kind), {})
        self.assertNotIn("anonymous-v2", ALL_BASELINES)
        with self.assertRaises(ValueError):
            create_controller("anonymous-v2")

    def test_anonymous_v2_candidate_contains_only_sources_and_license(self):
        directory = _CANDIDATE
        self.assertTrue((directory / "anonymous-v2.cpp").is_file())
        self.assertTrue((directory / "LICENSE.txt").is_file())
        for path in directory.rglob("*"):
            self.assertTrue(path.is_file() and (path.name == "LICENSE.txt" or path.suffix in {".cpp", ".h"}))
            path.read_text(encoding="utf-8")

    def test_anonymous_v2_repeats_a_full_opening_with_interleaved_seats(self):
        seed = (1 << 42) + 71
        left = load_arena_policy(_CANDIDATE, seed=seed)
        right = load_arena_policy(_CANDIDATE, seed=seed)
        other = load_arena_policy(_CANDIDATE, player_id=1, seed=seed + 1)
        try:
            previous = []
            for attempt in range(2):
                state = board(17, 18, army=1)
                engine = CoreEngine(state, debug=True)
                left.reset(0, seed)
                right.reset(0, seed)
                other.reset(1, seed + 1)
                sequence = []
                for tick in range(105):
                    if state.terminated:
                        break
                    obs = observe(state, 0)
                    action = left.act(obs)
                    if tick % 2 == attempt:
                        other.act(observe(state, 1))
                    self.assertEqual(right.act(obs), action, f"tick {tick}")
                    sequence.append(int(action.encode()))
                    result = engine.step([action, Action.wait()]).moves[0]
                    self.assertTrue(result.valid, f"tick {tick}")
                    left.on_result(result)
                    right.on_result(result)
                self.assertGreater(len(sequence), 50)
                self.assertTrue(any(sequence[:50]))
                self.assertTrue(any(sequence[50:]))
                if attempt:
                    self.assertEqual(sequence, previous)
                previous = sequence
        finally:
            left.close()
            right.close()
            other.close()

    def test_anonymous_v2_captures_visible_general_and_resets(self):
        state = board()
        state.tick = 120
        state.owner[-1, -2] = 0
        state.army[-1, -2] = 4
        obs = observe(state, 0)
        ai = load_arena_policy(_CANDIDATE, seed=9)
        try:
            self.assertEqual(ai.act(obs), Action.move(28, Direction.RIGHT))
            ai.reset(0, 9)
            self.assertEqual(ai.act(observe(board(8, 7), 0)), Action.wait())
            self.assertEqual(ai.act(obs), Action.move(28, Direction.RIGHT))
        finally:
            ai.close()

    def test_anonymous_v2_reinforces_general_before_expanding(self):
        state = board(6, 6, army=3)
        state.tick = 124
        state.owner[0, 1], state.army[0, 1] = 1, 8
        state.owner[1, 0], state.army[1, 0] = 0, 7
        ai = load_arena_policy(_CANDIDATE, seed=5)
        try:
            self.assertEqual(ai.act(observe(state, 0)), Action.move(6, Direction.UP))
        finally:
            ai.close()


if __name__ == "__main__":
    unittest.main()
