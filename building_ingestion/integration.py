"""Framework-independent adapter for callers that receive a JSON route request."""

from pydantic import ValidationError

from .errors import NavigationError
from .instructions import generate_instructions
from .routing import find_route
from .schemas import Building, RouteRequest, RouteResult


def route_from_request(building: Building, request: RouteRequest | dict) -> RouteResult:
    try:
        payload = RouteRequest.model_validate(request)
    except ValidationError as exc:
        issues = [
            ".".join(map(str, item["loc"])) + " " + item["msg"]
            for item in exc.errors(include_input=False, include_url=False)
        ]
        raise NavigationError("SCHEMA_INVALID", "Invalid route request.", issues=issues) from exc
    result = find_route(building, payload.start, payload.destination, payload.preferences)
    if payload.initial_heading is not None:
        result.steps = generate_instructions(result, building, payload.initial_heading)
    return result
