# Navigation testing dashboard

A local React + TypeScript + Vite dashboard for exercising the existing Python engine.
Run it from this repository and keep both servers bound to loopback. Node.js 22,
Python 3.11+, and Tesseract with English language data are required.

## Linux

From the repository root, with the existing virtual environment:

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng
tesseract --list-langs
.venv/bin/python -m pip install -e '.[test,dashboard]' httpx
cd testing_frontend
npm ci
npx playwright install chromium
```

Run the backend from the repository root in terminal one:

```bash
.venv/bin/python -m uvicorn testing_frontend.server:app --host 127.0.0.1 --port 8000
```

Run the frontend from the repository root in terminal two:

```bash
cd testing_frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173. If Playwright reports missing Linux browser libraries,
run `npx playwright install-deps chromium` from `testing_frontend/`.

## Windows PowerShell

Install Tesseract for Windows with English data and add its installation directory
to PATH. Then run the following from the repository root:

```powershell
tesseract --list-langs
.\.venv\Scripts\python.exe -m pip install -e ".[test,dashboard]" httpx
cd testing_frontend
npm.cmd ci
npx.cmd playwright install chromium
```

Run the backend from the repository root in terminal one:

```powershell
.\.venv\Scripts\python.exe -m uvicorn testing_frontend.server:app --host 127.0.0.1 --port 8000
```

Run the frontend from the repository root in terminal two:

```powershell
cd testing_frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173. The same upload and diagnostics endpoints are used on both platforms.

## Try the dashboard

- Click **Load simple demo** to run real ingestion and route from 101 to EXIT.
- To upload a known routable example, generate fixtures with
  `python -m building_ingestion.cli generate-fixtures` using the virtual environment.
  Upload `navigation-output/fixtures/simple_floor.png`, select **Tinted fixture
  palette**, and attach `simple_floor.corrections.json`. The corrections file
  approves the actual openings. Upload a plan without corrections to inspect draft
  geometry and engine warnings.
- Use the map tabs to see the original image, OCR-ready preprocessing output,
  walls and explicitly blocked obstacles, OCR boxes, opening candidates, semantic
  regions, graph, and validation. Drag to pan or scroll to zoom. Red graph nodes
  are outside the largest weak component on the displayed floor. Select a node
  to inspect it or assign its region as a route endpoint.
- Use **Check graph export** to call the existing graph endpoint and compare
  returned fields, node IDs, coordinates, directed edge references and costs with
  the internal graph. **API traffic** shows the last 30 requests with statuses and
  client round-trip time. Multipart file fields show filename, size and MIME type.
  Binary diagnostic image requests are rendered on the canvas.
- Demo results are based on actual route calls or validation output.
  The expected invalid and unreachable outcomes pass only when the engine returns
  their expected error codes. The manual-review demo checks that no doorway
  edges were added for candidate openings.

## Run checks

From the repository root:

```bash
.venv/bin/python -m pytest -q
cd testing_frontend
npm test
npm run build
npm run e2e
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd testing_frontend
npm.cmd test
npm.cmd run build
npm.cmd run e2e
```

Playwright starts its own FastAPI and Vite servers on ports 8005 and 5175 and
tests against the real backend. Set `MARG_PYTHON` to a different interpreter path
if needed, or `MARG_CHROMIUM` to use a different installed Chromium executable.
The everyday Vite proxy defaults to port 8000 and accepts
`MARG_BACKEND_URL` for a different local address.

## Scope and units

Uploaded plans cover one floor per building and can include a matching corrections
file. The multi-floor demos ingest and display both fixture floors. Jobs and
buildings are temporary and tied to one local server process. The app has no
authentication, so keep it on loopback. Frontend HTTP timings are round trips,
while demo timings come from the backend. Graph costs stay relative. The map
uses image pixels, and instructions show metres only where the engine has a
measured scale. Unknown openings remain non-traversable. The agreed consumer
graph exposes horizontal arcs only. The internal building and route APIs
retain vertical transitions and accessibility information.

Unclassified uploads can produce a provisional graph when the wall mask encloses
usable space. Use **Walkable** to inspect the mask and **OCR** to review accepted
and rejected route labels. The wall count is the number of connected wall-mask
components, rather than a count of architectural wall segments. Candidate openings
remain excluded until a corrections file confirms them. See the
[ingestion guide](../docs/ingestion.md) for the fallback and correction behavior.

### Review an opening

Open **Openings** and approve a candidate only after inspecting the drawing,
or use **Mark doorway** to click one walkable pixel on each side of a visible
door. Use the zoom controls to position the endpoints. Confirming rebuilds a
new job with the existing correction schema and validates the crossing against
the detected walls and blocked areas. Failed corrections keep the current graph.
**Export corrections** downloads the accumulated annotations. Select a graph
component to inspect its nodes, or select a node on the canvas for precise
routing by graph ID. Inferred openings require explicit approval.
