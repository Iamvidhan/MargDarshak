# Optional architectural detection

From the repository root, install the optional extra into the existing environment.

```bash
uv pip install --python .venv/bin/python -e '.[dashboard,yolo]'
export MARG_YOLO_WEIGHTS=/absolute/path/to/floorcad-yolov8n-detect.pt
export MARG_YOLO_DEVICE=cpu
.venv/bin/python -m uvicorn testing_frontend.server:app --host 127.0.0.1 --port 8000
```

On Windows use `.venv/Scripts/python.exe` and set the variables with
`$env:MARG_YOLO_WEIGHTS = 'C:\path\to\floorcad-yolov8n-detect.pt'` and
`$env:MARG_YOLO_DEVICE = 'cpu'`. Device `auto` selects CUDA device 0 when
available, otherwise CPU. Use a checkpoint from a source you trust. PyTorch
checkpoints can contain executable pickle data. The server requires an existing
local checkpoint and loads it lazily. Weights are separate from this repository.

## Candidate checkpoints

- [FloorCAD YOLOv8n](https://huggingface.co/mudasir13cs/floorcad-yolov8n-detect)
  publishes [6.27 MB weights](https://huggingface.co/mudasir13cs/floorcad-yolov8n-detect/tree/main) under AGPL-3.0.
  Its model card describes rasterized CAD drawings and includes door, window,
  stair, elevator, bed, sofa, chair, table, toilet, sink and bathtub classes
  or variants. [FloorPlanCAD](https://floorplancad.github.io/) licenses its
  annotations CC BY-NC 4.0 and states that drawing rights belong to others.
- [3d-Floorplans](https://github.com/Executioner501/3d-Floorplans) publishes
  CubiCasa5K-trained YOLOv8 weights for wall, door and window only. The project
  lists MIT, while the [CubiCasa5K dataset license](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE)
  is CC BY-NC 4.0. It is a narrower candidate for opening evidence.
- Standard COCO checkpoints are outside this workflow. The loader checks for
  architectural opening labels.

## Inspection and review

Open **Objects** on an ingested floor, choose the confidence threshold and
optionally enable overlapping 640 px tiles, then run inference. Detection boxes
and available polygons use original image pixels. Tiles are translated before
class-specific suppression. The reported latency includes the model load on
the first invocation.

The initial OpenCV graph remains the baseline. A door detection has to match
exactly one existing geometric candidate and clear overlapping window evidence.
Review then uses the existing portal checks. A furniture proposal must fit
within one walkable region, occupy at most 20% of it, and clear protected
anchors and endpoints. Approval rebuilds with the existing blocked-polygon or
portal correction. Rejecting an observation leaves geometry untouched. Export
corrections to keep approved geometry. Inference and rejection records are held
in the local dashboard session.

Provisional room types are evidence alongside OCR names and corrections.
Large open-plan regions can have several plausible functions. Object evidence
alone does not confirm a room, change accessibility, or join floors.
