import numpy as np
import pytest

from building_ingestion import find_route, generate_instructions
from building_ingestion.instructions import _smoothed_legs, turn_action
from building_ingestion.schemas import NavigationNode


@pytest.mark.parametrize(("incoming", "outgoing", "action"), [
    (0, 3, "continue_straight"),
    (0, 90, "turn_right"),  # East then down on a y-down plan.
    (0, -90, "turn_left"),
    (90, 0, "turn_left"),  # South then east.
    (270, 0, "turn_right"),
    (0, 180, "turn_around"),
    (350, 15, "slight_right"),
    (10, 345, "slight_left"),
])
def test_heading_convention(incoming, outgoing, action):
    assert turn_action(incoming, outgoing) == action


def test_short_noisy_segment_is_smoothed_only_when_chord_is_clear():
    points = [(2, 6), (9, 6), (10, 7), (17, 6)]
    nodes = [
        NavigationNode(node_id=f"node-{index}", floor_id="f1", region_id="region",
                       x=x, y=y, type="waypoint")
        for index, (x, y) in enumerate(points)
    ]
    mask = np.ones((20, 25), bool)
    legs = _smoothed_legs(nodes, mask)
    assert len(legs) == 1
    assert legs[0].heading == 0
    mask[6, 11] = False
    assert len(_smoothed_legs(nodes, mask)) > 1


def test_initial_heading_and_reversed_route(fixtures, simple_options):
    from building_ingestion import ingest_building

    building = ingest_building(fixtures / "simple_floor.png", "demo",
                               fixtures / "simple_floor.corrections.json", simple_options)
    building.floors[0].metres_per_pixel = 0.05
    forward = find_route(building, "101", "EXIT")
    reverse = find_route(building, "EXIT", "101")
    assert forward.steps[0].action == reverse.steps[0].action == "proceed"
    assert forward.cost == pytest.approx(reverse.cost)
    assert generate_instructions(forward, building, initial_heading=0)[0].action == "turn_right"
    assert generate_instructions(reverse, building, initial_heading=180)[0].action == "turn_around"
    assert any(step.distance_unit == "m" and "metres" in step.instruction for step in forward.steps)
