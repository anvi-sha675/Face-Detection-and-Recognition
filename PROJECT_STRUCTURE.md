# Project Structure — Face Detection & Recognition Module

This document describes every file and folder in the project in full detail:
what it is, what it contains, who creates it, when it is used, what it
depends on, and what depends on it.

> **Related docs:**
> - [`README.md`](README.md) — setup, installation, and usage guide
> - [`ARCHITECTURE.md`](ARCHITECTURE.md) — internal algorithms and flow diagrams

---

## Table of Contents

1. [Complete Directory Tree](#complete-directory-tree)
2. [Ownership and Lifecycle Map](#ownership-and-lifecycle-map)
3. [Folder Reference](#folder-reference)
4. [Source File Reference](#source-file-reference)
5. [Data File Reference](#data-file-reference)
6. [Model File Reference](#model-file-reference)
7. [Static Asset Folders](#static-asset-folders)
8. [Template Reference](#template-reference)
9. [Configuration and Dependency Reference](#configuration-and-dependency-reference)
10. [File Interaction Map](#file-interaction-map)

---

## Complete Directory Tree

```
FACEDETECTION-AND-FACEREC/
│
├── data/                                    ← runtime data directory
│   ├── dataset/                             ← training images
│   │   ├── person1/                         ← one folder per person
│   │   │   ├── joey.jpg                     ← training photo
│   │   │   ├── joey2.jpg
│   │   │   └── ...  (10–50 images)
│   │   └── person2/
│   │       ├── jenny.jpg
│   │       └── ...  (10–50 images)
│   │
│   ├── embeddings_lbph.yml                  ← [AUTO] trained LBPH model
│   └── label_map.json                       ← [AUTO] integer → name map
│
├── models/                                  ← model weights directory
│   └── haarcascade_frontalface_default.xml  ← [YOU PROVIDE] face detector
│
├── src/                                     ← Python source modules
│   ├── encode_faces.py                      ← training script
│   └── recognize.py                         ← inference module
│
├── static/                                  ← Flask static file directory
│   ├── uploads/                             ← [AUTO-CREATED] original uploads
│   │   └── photo_a3f2c1b0.jpg              ← example uploaded image
│   └── outputs/                            ← [AUTO-CREATED] annotated results
│       └── photo_a3f2c1b0.jpg             ← same filename as upload
│
├── templates/                               ← Flask Jinja2 templates
│   └── index.html                           ← single-page web UI
│
├── app.py                                   ← Flask entry point
├── requirements.txt                         ← Python package dependencies
├── README.md                                ← setup and usage guide
├── ARCHITECTURE.md                          ← internal architecture reference
└── PROJECT_STRUCTURE.md                     ← this file
```

---

## Ownership and Lifecycle Map

```
  ┌────────────────────────────────────────────────────────────────────────┐
  │  YOU CREATE / PROVIDE                                                  │
  ├────────────────────────────────────────────────────────────────────────┤
  │  data/dataset/<PersonName>/*.jpg   training photos (before Step 1)     │
  │  models/haarcascade_frontalface_default.xml  face detector XML         │
  └────────────────────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────────────────────┐
  │  AUTO-GENERATED  by encode_faces.py  (Step 1)                          │
  ├────────────────────────────────────────────────────────────────────────┤
  │  data/embeddings_lbph.yml   LBPH model weights                         │
  │  data/label_map.json        name lookup table                          │
  │                                                                        │
  │  Regenerated every time encode_faces.py is run.                        │
  │  Must stay in sync with each other — always regenerate together.       │
  └────────────────────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────────────────────┐
  │  AUTO-CREATED  by app.py  (at startup)                                 │
  ├────────────────────────────────────────────────────────────────────────┤
  │  static/uploads/   created via os.makedirs(..., exist_ok=True)         │
  │  static/outputs/   created via os.makedirs(..., exist_ok=True)         │
  └────────────────────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────────────────────┐
  │  WRITTEN AT RUNTIME  by app.py + recognize.py                          │
  ├────────────────────────────────────────────────────────────────────────┤
  │  static/uploads/<uuid>.jpg   one file per upload                       │
  │  static/outputs/<uuid>.jpg   one file per upload                       │
  └────────────────────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────────────────────┐
  │  SOURCE CODE  (do not modify unless tuning the system)                 │
  ├────────────────────────────────────────────────────────────────────────┤
  │  src/encode_faces.py   training logic                                  │
  │  src/recognize.py      inference logic                                 │
  │  app.py                Flask web server                                │
  │  templates/index.html  web UI template                                 │
  │  requirements.txt      dependency list                                 │
  └────────────────────────────────────────────────────────────────────────┘
```

---

## Folder Reference

### `data/`

Root directory for all runtime data. Not committed to version control if
the dataset is large — add `data/dataset/` to `.gitignore` and track only
`data/embeddings_lbph.yml` and `data/label_map.json`.

```
data/
├── dataset/              ← training images (you add photos here)
├── embeddings_lbph.yml   ← generated by encode_faces.py
└── label_map.json        ← generated by encode_faces.py
```

### `data/dataset/`

Training image root. Each immediate subdirectory represents one person.
The subdirectory name is used as the display label in bounding boxes.

```
dataset/
├── Alice/     ← folder name = "Alice" shown in bounding box
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...    ← 10–50 images per person recommended
└── Bob/
    ├── 001.jpg
    └── ...
```

Rules enforced by `encode_faces.py`:
- Only immediate subdirectories are scanned (no nested folders)
- All common image formats are read: `.jpg` `.jpeg` `.png` `.bmp` `.webp`
- Unreadable files (corrupt, wrong format) are silently skipped
- A person folder that yields zero usable face images is excluded from training

### `models/`

Contains model weight files used by the detectors. Currently only the Haar
cascade XML is needed.

```
models/
└── haarcascade_frontalface_default.xml   ← required
```

### `src/`

Python source modules for the core detection and recognition logic.
Both files share a common structure: constants → auto-discovery → model init → functions.

```
src/
├── encode_faces.py   ← standalone training script
└── recognize.py      ← importable inference module
```

### `static/`

Flask's static file directory. Files placed here are served directly by Flask
at the URL path `/static/<filename>`. Both subdirectories are created
automatically at startup if they do not exist.

```
static/
├── uploads/   ← served at /static/uploads/<filename>
└── outputs/   ← served at /static/outputs/<filename>
```

### `templates/`

Flask's Jinja2 template directory. Flask's `render_template()` looks here
by default. Currently contains only one template.

```
templates/
└── index.html   ← the only page in the web UI
```

---

## Source File Reference

---

### `src/encode_faces.py`

**Purpose:** One-time training script. Scans the dataset, detects faces, trains
the LBPH recogniser, and saves the model and name map to disk.

**Run:**
```bash
python src/encode_faces.py
```

**Re-run when:** Any person is added, removed, or renamed in `data/dataset/`.

**Reads:**
- `models/haarcascade_frontalface_default.xml` (or OpenCV fallback)
- `data/dataset/<PersonName>/*.jpg` (all person folders)

**Writes:**
- `data/embeddings_lbph.yml`
- `data/label_map.json`

**Does NOT import:** `recognize.py` or `app.py` — fully standalone.

**Constants:**

```python
DATASET_PATH    = "data/dataset"             # where to find training images
LBPH_PATH       = "data/embeddings_lbph.yml" # where to save the trained model
LABEL_MAP_PATH  = "data/label_map.json"      # where to save the name map
```

**LBPH parameters:**

```python
cv2.face.LBPHFaceRecognizer_create(
    radius    = 2,    # neighbourhood radius (pixels)
    neighbors = 16,   # sample points on the circle
    grid_x    = 8,    # horizontal histogram grid divisions
    grid_y    = 8     # vertical histogram grid divisions
)
```

**Functions defined:**

```
detect_faces(image_bgr)
  ├── Input:  BGR numpy array
  ├── Output: list of (x, y, w, h) — may be empty
  └── Logic:  two-pass Haar cascade detection

preprocess_face(image_bgr, box, target_size=(200,200))
  ├── Input:  BGR image, (x,y,w,h) box
  ├── Output: 200×200 greyscale numpy array, or None
  └── Logic:  20% padding → greyscale → CLAHE → resize
```

**Expected terminal output:**

```
Using cascade : models/haarcascade_frontalface_default.xml

Encoding dataset …

   Alice: 22 face(s) encoded
   Bob:   18 face(s) encoded

Training LBPH recogniser on 40 face(s) …

  Encoding complete!
  Persons  : 2
  Faces    : 40
  Skipped  : 0
  Saved    : data/embeddings_lbph.yml
           : data/label_map.json
```

---

### `src/recognize.py`

**Purpose:** Importable inference module. Loads the trained model at import time,
then exposes `recognize_image()` for detecting and labelling faces in any image.

**Imported by:** `app.py` at startup.

**Reads at import time (once):**
- `models/haarcascade_frontalface_default.xml`
- `data/embeddings_lbph.yml`
- `data/label_map.json`

**Reads per call:**
- The input image file passed to `recognize_image()`

**Writes per call:**
- The annotated output image (if `output_path` is provided)

**Does NOT import:** `encode_faces.py` or `app.py`.

**Constants:**

```python
LBPH_PATH       = "data/embeddings_lbph.yml"
LABEL_MAP_PATH  = "data/label_map.json"
RECOGNITION_THR = 80    # LBPH distance cutoff
                        # lower = stricter, higher = more lenient
                        # tune between 60–120
```
---

### `app.py`

**Purpose:** Flask web application entry point. Handles HTTP requests, file
validation, file storage, pipeline orchestration, and HTML rendering.

**Run:**
```bash
python app.py
```

**Imports:**
```python
from src.recognize import recognize_image   # primary import
# falls back to:
from recognize import recognize_image       # if src/ not in path
```

**Reads:**
- `templates/index.html` (via `render_template`)
- Uploaded image file (via `request.files["image"]`)

**Writes:**
- `static/uploads/<uuid>.jpg` (original upload)
- `static/outputs/<uuid>.jpg` (annotated result, via `recognize_image`)

**Creates at startup:**
- `static/uploads/` directory (if missing)
- `static/outputs/` directory (if missing)

**Constants:**

```python
UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"
ALLOWED_EXTS  = {"png", "jpg", "jpeg", "bmp", "webp"}

```

**Routes:**

```
GET  /   → render index.html with no image variables
POST /   → validate → save → recognise → render index.html with image paths
```

**Filename collision prevention:**

Every uploaded file gets a UUID suffix appended to its stem:

```python
stem, ext   = os.path.splitext(file.filename)         # "photo", ".jpg"
unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"   # "photo_a3f2c1b0.jpg"
```

This ensures two uploads of `photo.jpg` do not overwrite each other.

**Helper:**

```python
def allowed(filename) -> bool:
    # returns True if filename has a dot AND extension is in ALLOWED_EXTS
```

**Error handling:**

All errors in the POST handler are caught and shown via Flask's flash system.
The user is redirected back to `GET /` with a descriptive message.
The app never crashes on bad input — it always shows a friendly error.

**Server binding:**

```python
app.run(debug=True, host="0.0.0.0", port=5000)
# host="0.0.0.0" allows access from other devices on the same network
# Change debug=False for production deployment
```

---

## Data File Reference

---

### `data/embeddings_lbph.yml`

**Format:** OpenCV YAML (binary-encoded, not human-readable in a text editor)

**Size:** Grows with dataset size. Roughly 50–200 KB for 100 faces.

**Written by:** `recognizer.save(LBPH_PATH)` in `encode_faces.py`

**Read by:** `recognizer.read(LBPH_PATH)` in `recognize.py` at import time

**Contains:**
- LBPH model parameters (radius, neighbors, grid_x, grid_y)
- All 16,384-dimensional feature vectors for every training face
- Integer label ID for each stored face vector

**Regenerated:** Every run of `encode_faces.py` (full overwrite, not append)

**Must stay in sync with:** `label_map.json` — both are regenerated together.
If you replace one without the other, label IDs will be mismatched and
recognition will return wrong names.

**Do not edit manually.** Corruption renders the model unusable.

---

### `data/label_map.json`

**Format:** Plain JSON, human-readable and editable

**Written by:** `json.dump()` in `encode_faces.py`

**Read by:** `json.load()` in `recognize.py` at import time

**Example content:**
```json
{
  "0": "Alice",
  "1": "Bob",
  "2": "Jenny"
}
```

**Key format note:** JSON keys are always strings. `recognize.py` converts
them back to integers: `{int(k): v for k, v in data.items()}`

**Integer assignment:** Label IDs are assigned in alphabetical order of
person folder names. Alice=0, Bob=1, Jenny=2, etc.

**Safe to edit:** You can rename a person's display name here without
re-running `encode_faces.py`. The integer key must not change.

**Must stay in sync with:** `embeddings_lbph.yml` — integer IDs must match.

---

## Model File Reference

### `models/haarcascade_frontalface_default.xml`

**What it is:** OpenCV's pre-trained Haar cascade face detector. A 930 KB XML
file containing 38 stages of boosted weak classifiers trained to detect
frontal human faces.

**Source:** Ships with OpenCV. Available in `cv2.data.haarcascades`.

**Version:** The default XML has been stable across OpenCV versions for many
years. The one installed with `opencv-contrib-python` is compatible.

**Used by:** Both `encode_faces.py` and `recognize.py`

---

## Static Asset Folders

### `static/uploads/`

**Created by:** `os.makedirs("static/uploads", exist_ok=True)` in `app.py`

**Written by:** `file.save(input_path)` in `app.py` POST handler

**Served at:** `/static/uploads/<filename>` by Flask's built-in static server

**Naming:** `<original_stem>_<8-hex-uuid>.<ext>` e.g. `group_a3f2c1b0.jpg`

**Contents:** Original unmodified images as uploaded by the user.
Preserved for display in the "Original" panel of the web UI.

**Accumulates:** Files are never deleted automatically. Implement periodic
cleanup (e.g. a cron job or startup cleanup) if disk space is a concern.

---

### `static/outputs/`

**Created by:** `os.makedirs("static/outputs", exist_ok=True)` in `app.py`

**Written by:** `cv2.imwrite(output_path, image)` inside `recognize_image()`

**Served at:** `/static/outputs/<filename>` by Flask

**Naming:** Same UUID filename as the corresponding upload.
`static/uploads/group_a3f2c1b0.jpg` → `static/outputs/group_a3f2c1b0.jpg`

**Contents:** Annotated images with bounding boxes and name labels drawn by OpenCV.

**Relationship to uploads:** One-to-one mapping. Same UUID = same upload session.

---

## Template Reference

### `templates/index.html`

**Purpose:** Single-page Jinja2 template for the complete web UI.

**Rendered by:** `render_template("index.html", ...)` in `app.py`

**Template variables:**

| Variable       | Type            | Passed from         | Used for                         |
|----------------|-----------------|---------------------|----------------------------------|
| `input_image`  | `str` or `None` | `app.py` POST route | `src` attribute of original img  |
| `output_image` | `str` or `None` | `app.py` POST route | `src` attribute of result img    |

---

## Configuration and Dependency Reference

### `requirements.txt`

```
opencv-contrib-python==4.13.0.0
flask==3.1.1
numpy==2.2.5
```

**Why `opencv-contrib-python` and not `opencv-python`:**

| Package                   | Includes `cv2.face` module | Includes LBPH |
|---------------------------|----------------------------|---------------|
| `opencv-python`           |  No                       |  No            |
| `opencv-contrib-python`   |  Yes                      |  Yes           |

The `cv2.face.LBPHFaceRecognizer_create()` function used in both source files
is only available in the contrib build.

**Install:**
```bash
pip install -r requirements.txt
```

**Upgrade single package:**
```bash
pip install --upgrade opencv-contrib-python
```

**Check installed version:**
```bash
python -c "import cv2; print(cv2.__version__)"
```

---

## File Interaction Map

```
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                       FILE INTERACTION MAP                              │
  └─────────────────────────────────────────────────────────────────────────┘

  TRAINING PHASE:

    data/dataset/
    └── person1/img1.jpg ──────────────────────────────────────────────────┐
    └── person1/img2.jpg ─────────────────────────────────────────────┐   │
    └── person2/img1.jpg ───────────────────────────────────────┐     │   │
                                                                │     │   │
                                                                ▼     ▼   ▼
    models/haarcascade_frontalface_default.xml ──────►  encode_faces.py
                                                              │
                                              ┌───────────────┴──────────────┐
                                              ▼                              ▼
                                  data/embeddings_lbph.yml       data/label_map.json


  WEB LAYER:

    app.py
      │
      ├── imports ──────────────────────────────────────► recognize.py
      │                                                     (at startup)
      │
      ├── reads uploaded file ─────────────────────────► static/uploads/<uuid>.jpg
      │                                                     (saves original)
      │
      ├── calls recognize_image() ──────────────────────► recognize.py
      │                                                     (per request)
      │                                                         │
      │                                                         ▼
      │                                                   static/outputs/<uuid>.jpg
      │
      └── renders ─────────────────────────────────────► templates/index.html
                    (passes input_image + output_image paths)


  BROWSER VIEW:

    templates/index.html
      │
      ├── serves /static/uploads/<uuid>.jpg  ──────────► "Original" image panel
      └── serves /static/outputs/<uuid>.jpg  ──────────► "Result" image panel
```