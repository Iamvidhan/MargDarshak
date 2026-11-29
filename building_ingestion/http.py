"""Optional FastAPI boundary for applications that own building storage."""

from asyncio import to_thread
from collections.abc import Callable

from .adapters import export_building_graph
from .errors import NavigationError
from .schemas import Building


def create_navigation_router(load_by_id: Callable[[str], Building | None]):
    """Create a router using the host application's building resolver."""
    from fastapi import APIRouter
    from fastapi.responses import JSONResponse

    router = APIRouter()

    def resolve_graph(building_id: str):
        building = load_by_id(building_id)
        return export_building_graph(building) if building is not None else None

    @router.get("/api/navigation/buildings/{building_id}/graph")
    async def get_building_graph(building_id: str):
        try:
            payload = await to_thread(resolve_graph, building_id)
            if payload is None:
                return JSONResponse(status_code=404, content={"error": {"code": "BUILDING_NOT_FOUND"}})
            return JSONResponse(content=payload)
        except NavigationError as exc:
            return JSONResponse(status_code=422, content={"error": {"code": exc.detail.code}})

    return router
