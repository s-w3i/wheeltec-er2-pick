from types import SimpleNamespace

import numpy as np

from wheeltec_er2_pick.er2_grasp import bag_inspection_plan


def test_bag_search_changes_view_direction_after_unplannable_ik():
    aim = np.array([.6, 0., .25])
    path = object()
    tested_pitches = set()

    def solve(eye, group):
        forward = eye[:3, 2]
        displacement = aim - eye[:3, 3]
        distance = np.linalg.norm(displacement)
        assert distance >= .34
        np.testing.assert_allclose(forward, displacement / distance, atol=1e-12)
        assert abs(eye[2, 0]) < 1e-12  # The camera's right axis stays horizontal.
        tested_pitches.add(round(np.degrees(np.arcsin(-forward[2]))))
        return {'azimuth': np.arctan2(forward[1], forward[0])}

    def joints(group, solution, *, plan_only):
        assert plan_only
        if group == 'full_robot' and abs(solution['azimuth']) > .1:
            return path

    eye, result = bag_inspection_plan(aim, 0., np.eye(4), SimpleNamespace(solve=solve, joints=joints))
    assert tested_pitches == {30, 45, 60}
    assert result is path
    assert abs(eye[1, 2]) > .1
