from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from .errors import NavigationError
from .schemas import Building
from .validation import validate_graph


def load_building(path: str | Path) -> Building:
    try:
        building = Building.model_validate_json(Path(path).read_bytes())
    except (OSError, ValidationError) as exc:
        raise NavigationError("SCHEMA_INVALID", f"Cannot load building JSON: {exc}") from exc
    validate_graph(building)
    return building


def save_building(building: Building, path: str | Path) -> None:
    validate_graph(building)
    output = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(building.model_dump_json() + "\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
