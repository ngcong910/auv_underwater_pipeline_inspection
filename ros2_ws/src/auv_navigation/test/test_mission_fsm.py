"""Tests of the state table and the transition checker."""

import unittest

from auv_navigation.interfaces import GuidanceCommand, GuidanceModule
from auv_navigation.mission_fsm import (
    DESCRIPTIONS, is_allowed, MAIN_SEQUENCE, MissionDecision, MissionState, MissionStateMachine,
    RECOVERY_STATES, TRANSITIONS)

ALL = set(MissionState)
END_STATES = {MissionState.MISSION_COMPLETE, MissionState.ABORT_MISSION}


class TestTable(unittest.TestCase):
    """The table is complete and makes sense as a whole."""

    def test_every_state_is_described(self):
        self.assertEqual(set(TRANSITIONS), ALL)
        self.assertEqual(set(DESCRIPTIONS), ALL)
        self.assertEqual({state.value for state in ALL}, {
            'DEPLOYMENT', 'INITIALIZATION', 'STABILIZATION', 'DIVING', 'PIPELINE_SEARCH',
            'PIPELINE_ACQUIRE', 'PIPELINE_FOLLOW', 'INSPECTION', 'MISSION_COMPLETE',
            'PIPELINE_LOST', 'REACQUIRE_PIPELINE', 'SAFE_HOLD', 'ABORT_MISSION'})

    def test_every_state_can_be_reached(self):
        reached, open_states = set(), [MissionState.DEPLOYMENT]
        while open_states:
            state = open_states.pop()
            if state not in reached:
                reached.add(state)
                open_states += TRANSITIONS[state]
        self.assertEqual(reached, ALL)

    def test_only_the_end_states_have_no_way_out(self):
        self.assertEqual({state for state in ALL if not TRANSITIONS[state]}, END_STATES)

    def test_the_mission_can_always_be_aborted(self):
        for state in ALL - END_STATES:
            self.assertIn(MissionState.ABORT_MISSION, TRANSITIONS[state], state)

    def test_no_way_back_to_the_start(self):
        for targets in TRANSITIONS.values():
            self.assertNotIn(MissionState.DEPLOYMENT, targets)

    def test_no_state_lists_itself(self):
        for state, targets in TRANSITIONS.items():
            self.assertNotIn(state, targets)

    def test_sequence_of_the_specification(self):
        self.assertEqual([state.value for state in MAIN_SEQUENCE], [
            'DEPLOYMENT', 'INITIALIZATION', 'STABILIZATION', 'DIVING', 'PIPELINE_SEARCH',
            'PIPELINE_ACQUIRE', 'PIPELINE_FOLLOW', 'INSPECTION', 'MISSION_COMPLETE'])
        self.assertEqual(set(MAIN_SEQUENCE) | set(RECOVERY_STATES), ALL)
        for current, wanted in zip(MAIN_SEQUENCE, MAIN_SEQUENCE[1:]):
            self.assertTrue(is_allowed(current, wanted), f'{current} -> {wanted}')

    def test_no_step_of_the_sequence_can_be_skipped(self):
        """The only exception: the end of the pipeline may come without an inspection stop."""
        shortcuts = {(current, wanted) for index, current in enumerate(MAIN_SEQUENCE)
                     for wanted in MAIN_SEQUENCE[index + 2:] if is_allowed(current, wanted)}
        self.assertEqual(shortcuts, {
            (MissionState.PIPELINE_FOLLOW, MissionState.MISSION_COMPLETE)})

    def test_way_back_to_a_lost_pipeline(self):
        path = ['PIPELINE_FOLLOW', 'PIPELINE_LOST', 'REACQUIRE_PIPELINE', 'PIPELINE_ACQUIRE',
                'PIPELINE_FOLLOW']
        for current, wanted in zip(path, path[1:]):
            self.assertTrue(is_allowed(MissionState(current), MissionState(wanted)),
                            f'{current} -> {wanted}')


class TestStateMachine(unittest.TestCase):
    """Only listed changes are carried out."""

    def setUp(self):
        self.machine = MissionStateMachine(now=100.0)

    def test_start(self):
        self.assertIs(self.machine.state, MissionState.DEPLOYMENT)
        self.assertAlmostEqual(self.machine.time_in_state(103.0), 3.0)
        self.assertFalse(self.machine.finished)

    def test_allowed_change(self):
        self.assertTrue(self.machine.request(MissionState.INITIALIZATION, 105.0, 'sensors ok'))
        self.assertIs(self.machine.state, MissionState.INITIALIZATION)
        self.assertAlmostEqual(self.machine.time_in_state(105.5), 0.5)
        record = self.machine.history[-1]
        self.assertEqual((record.time, record.previous, record.current, record.reason), (
            105.0, MissionState.DEPLOYMENT, MissionState.INITIALIZATION, 'sensors ok'))

    def test_forbidden_change_is_refused(self):
        self.assertFalse(self.machine.request(MissionState.PIPELINE_FOLLOW, 101.0))
        self.assertIs(self.machine.state, MissionState.DEPLOYMENT)
        self.assertEqual(self.machine.history, ())

    def test_staying_does_not_restart_the_time(self):
        self.assertTrue(self.machine.request(MissionState.DEPLOYMENT, 107.0))
        self.assertAlmostEqual(self.machine.time_in_state(108.0), 8.0)
        self.assertEqual(self.machine.history, ())

    def test_end_state_is_only_left_with_restart(self):
        self.machine.request(MissionState.ABORT_MISSION, 101.0)
        self.assertTrue(self.machine.finished)
        for state in ALL - {MissionState.ABORT_MISSION}:
            self.assertFalse(self.machine.request(state, 102.0))
        self.machine.restart(103.0)
        self.assertIs(self.machine.state, MissionState.DEPLOYMENT)


class TestDecision(unittest.TestCase):
    """The node checks what the mission logic returns."""

    def test_good_decision(self):
        command = GuidanceCommand(heave=0.1)
        MissionDecision(MissionState.DIVING, GuidanceModule.NONE, command).check()

    def test_wrong_types_and_numbers(self):
        for decision in (MissionDecision('DIVING'),
                         MissionDecision(MissionState.DIVING, 'pipeline_search'),
                         MissionDecision(MissionState.DIVING, command=(0.1, 0.0)),
                         MissionDecision(MissionState.DIVING,
                                         command=GuidanceCommand(surge=float('nan')))):
            with self.subTest(decision=decision), self.assertRaises((TypeError, ValueError)):
                decision.check()


if __name__ == '__main__':
    unittest.main()
