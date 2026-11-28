from typing import Literal

from pydantic import BaseModel, Field

ErrorCode = Literal[
    "INVALID_IMAGE", "OCR_UNAVAILABLE", "EXTRACTION_REVIEW_REQUIRED",
    "SCHEMA_INVALID", "UNKNOWN_LOCATION", "AMBIGUOUS_LOCATION",
    "NO_ROUTE", "INVALID_GRAPH", "ACCESSIBLE_ROUTE_UNAVAILABLE",
]


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    candidate_ids: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class NavigationError(ValueError):
    def __init__(
        self, code: ErrorCode, message: str, *,
        candidate_ids: list[str] | None = None, issues: list[str] | None = None,
    ):
        self.detail = ErrorDetail(
            code=code, message=message, candidate_ids=candidate_ids or [], issues=issues or [],
        )
        super().__init__(f"{code}: {message}")
