import pytest
from pydantic import ValidationError

from building_ingestion.schemas import Building, Floor, NavigationEdge


def test_schema_round_trip_and_export():
    building = Building(
        building_id="demo", name="Example",
        floors=[Floor(
            floor_id="f1", name="Ground", level=0, image_path="ground.png",
            width=32, height=24, extraction_status="review_required",
        )],
    )
    assert Building.model_validate_json(building.model_dump_json()) == building
    assert "navigation_edges" in Building.model_json_schema()["properties"]


@pytest.mark.parametrize("cost", [-1, float("nan"), float("inf")])
def test_edge_cost_is_finite_and_nonnegative(cost):
    with pytest.raises(ValidationError):
        NavigationEdge(source="a", target="b", cost=cost, type="corridor",
                       provenance="derived", review_status="reviewed")
