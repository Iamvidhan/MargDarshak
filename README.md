# MargDarshak

MargDarshak is a voice-first indoor navigation assistant. The `building_ingestion` Python package turns floor plans into validated navigation graphs and returns structured routes, spoken directions, and map polylines.

## Linux Mint setup

Install Python 3.11 or newer with venv support and Tesseract with English data. On a Mint release with a supported Python 3 package:

```bash
sudo apt install python3 python3-venv tesseract-ocr tesseract-ocr-eng
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
tesseract --list-langs
```

The package uses headless OpenCV and NumPy for image processing, Pillow for image headers and the OCR bridge, pytesseract for Tesseract, Pydantic for validated JSON, and NetworkX for graph operations. It runs on CPU.

## Run the demo

```bash
python -m building_ingestion.cli demo
python -m pytest -q
python -m pytest -q -m real_ocr
```

The demo renders fixture plans, runs Tesseract, validates and reloads each building, and draws a route around an obstacle plus two routes between floors. See `navigation-output/demo/summary.json` for the routes and instructions. Each scenario also writes a validation report, route JSON, overlay PNG, and debug masks. The demo includes a draft with detected openings awaiting review.

Run the stages individually:

```bash
python -m building_ingestion.cli generate-fixtures
python -m building_ingestion.cli ingest \
  --image navigation-output/fixtures/simple_floor.png --building-id demo \
  --convention tinted_v1 --corrections navigation-output/fixtures/simple_floor.corrections.json \
  --output navigation-output/building.json --debug-dir navigation-output/debug
python -m building_ingestion.cli validate --building navigation-output/building.json
python -m building_ingestion.cli route --building navigation-output/building.json \
  --from '101' --to 'EXIT' --output navigation-output/route.json --overlay navigation-output/route.png
```

For an unclassified plan, begin with `ingest --allow-draft --debug-dir navigation-output/debug` and review the candidates before approving walkable areas and doors.

- [Ingestion and corrections](docs/ingestion.md)
- [Building JSON schema](docs/building_schema.md)
- [Navigation API and integration](docs/navigation_api.md)
