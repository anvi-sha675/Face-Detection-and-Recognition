# Architecture — Face Detection & Recognition Module

This document covers the complete internal architecture of every source file
in the module: how they are structured, what algorithms they use, how data
flows between them, and how each function works step by step.

> **Related docs:**
> - [`README.md`](README.md) — setup, installation, usage
> - [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) — file and folder breakdown

---

## Table of Contents

1. [High-Level System Design](#high-level-system-design)
2. [Module Dependency Map](#module-dependency-map)
3. [Two-Phase Architecture](#two-phase-architecture)
4. [encode_faces.py — Internal Architecture](#encode_facespy--internal-architecture)
5. [recognize.py — Internal Architecture](#recognizepy--internal-architecture)
6. [app.py — Internal Architecture](#apppy--internal-architecture)
7. [templates/index.html — Render Logic](#templatesindexhtml--render-logic)
8. [Haar Cascade Detection — Deep Dive](#haar-cascade-detection--deep-dive)
9. [LBPH Recognition — Deep Dive](#lbph-recognition--deep-dive)
10. [Face Preprocessing Pipeline](#face-preprocessing-pipeline)
11. [Data Files — Structure and Lifecycle](#data-files--structure-and-lifecycle)
12. [Full End-to-End Flow](#full-end-to-end-flow)
13. [Error Paths](#error-paths)
14. [Decision Logic and Thresholds](#decision-logic-and-thresholds)

---

## High-Level System Design

```
╔══════════════════════════════════════════════════════════════════════════════╗
║               FACE DETECTION & RECOGNITION MODULE                            ║
║                                                                              ║
║   ┌─────────────────────────────────────────────────────────────────────┐    ║
║   │  OFFLINE  (run once before starting the web app)                    │    ║
║   │                                                                     │    ║
║   │   Training images  ──>  encode_faces.py  ──>  trained model files   │    ║
║   └─────────────────────────────────────────────────────────────────────┘    ║
║                                                                              ║
║   ┌─────────────────────────────────────────────────────────────────────┐    ║
║   │  ONLINE  (runs on every web request)                                │    ║
║   │                                                                     │    ║
║   │   Browser  ──>  app.py  ──>  recognize.py  ──>  annotated result    │    ║
║   └─────────────────────────────────────────────────────────────────────┘    ║
║                                                                              ║
║   SHARED RESOURCES (read by both phases):                                    ║
║     models/haarcascade_frontalface_default.xml   face detector               ║
║     data/embeddings_lbph.yml                     trained recognition model   ║
║     data/label_map.json                          integer → name mapping      ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## Module Dependency Map

```
  app.py
    │
    ├── imports ──> src/recognize.py
    │                    │
    │                    ├── reads ──> data/embeddings_lbph.yml
    │                    ├── reads ──> data/label_map.json
    │                    └── reads ──> models/haarcascade_frontalface_default.xml
    │
    ├── renders ──> templates/index.html
    ├── writes  ──> static/uploads/<uuid>.jpg
    └── writes  ──> static/outputs/<uuid>.jpg

  src/encode_faces.py   (standalone script, not imported by app.py)
    │
    ├── reads  ──> data/dataset/<Person>/*.jpg
    ├── reads  ──> models/haarcascade_frontalface_default.xml
    ├── writes ──> data/embeddings_lbph.yml
    └── writes ──> data/label_map.json
```

---

## Two-Phase Architecture

```
╔══════════════════════════════════════════════════════════════════════════════╗
║  PHASE 1 — TRAINING                                                          ║
║  Command: python src/encode_faces.py                                         ║
║  Runs: Once. Re-run when dataset changes.                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  data/dataset/                                                               ║
║  ├── Alice/img01.jpg ──┐                                                     ║
║  ├── Alice/img02.jpg ──┤                                                     ║
║  ├── Bob/img01.jpg   ──┼──>  encode_faces.py                                 ║
║  ├── Bob/img02.jpg   ──┤         │                                           ║
║  └── ...             ──┘         │  1. detect face in each image             ║
║                                  │  2. crop + preprocess face                ║
║                                  │  3. assign integer label ID               ║
║                                  │  4. collect all faces + labels            ║
║                                  │  5. train LBPH recogniser                 ║
║                                  │  6. save model + name map                 ║
║                                  v                                           ║
║                         data/embeddings_lbph.yml  ← LBPH weights             ║
║                         data/label_map.json       ← {0:"Alice", 1:"Bob"}     ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  PHASE 2 — INFERENCE                                                         ║
║  Command: python app.py                                                      ║
║  Runs: On every image uploaded via the web interface.                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  Browser POST /                                                              ║
║       │ (image file)                                                         ║
║       v                                                                      ║
║  app.py                                                                      ║
║    validate → UUID name → save to static/uploads/                            ║
║       │                                                                      ║
║       v                                                                      ║
║  recognize.py                                                                ║
║    loads: embeddings_lbph.yml + label_map.json + haarcascade.xml             ║
║    for each face detected:                                                   ║
║      preprocess → LBPH predict → threshold check → draw box                  ║
║       │                                                                      ║
║       v                                                                      ║
║  annotated image → static/outputs/                                           ║
║       │                                                                      ║
║       v                                                                      ║
║  app.py renders index.html with both image paths                             ║
║       │                                                                      ║
║       v                                                                      ║
║  Browser displays original + annotated side by side                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## encode_faces.py — Internal Architecture

### Startup sequence

```
python src/encode_faces.py
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  CONSTANTS (top of file)                                    │
  │                                                             │
  │  DATASET_PATH   = "data/dataset"                            │
  │  LBPH_PATH      = "data/embeddings_lbph.yml"                │
  │  LABEL_MAP_PATH = "data/label_map.json"                     │
  └─────────────────────────────────────────────────────────────┘
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  CASCADE DISCOVERY  (auto-fallback chain)                   │
  │                                                             │
  │  candidates = [                                             │
  │    "models/haarcascade_frontalface_default.xml",  ← try 1   │
  │    cv2.data.haarcascades + "haarcascade..."       ← try 2   │
  │  ]                                                          │
  │  CASCADE_PATH = first candidate that exists on disk         │
  │  if none found → raise FileNotFoundError → EXIT             │
  └─────────────────────────────────────────────────────────────┘
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  MODEL INIT                                                 │
  │                                                             │
  │  face_cascade = cv2.CascadeClassifier(CASCADE_PATH)         │
  │                                                             │
  │  recognizer   = cv2.face.LBPHFaceRecognizer_create(         │
  │                   radius=2,                                 │
  │                   neighbors=16,                             │
  │                   grid_x=8,                                 │
  │                   grid_y=8                                  │
  │                 )                                           │
  └─────────────────────────────────────────────────────────────┘
```

### Dataset scan and face collection loop

```
  faces    = []      ← list of 200×200 greyscale face arrays
  labels   = []      ← list of integer label IDs (parallel to faces)
  label_map = {}     ← {0: "Alice", 1: "Bob", ...}
  label_id = 0
  skipped  = 0

  for person in sorted(os.listdir("data/dataset/")):
        │
        │  skip non-directories
        │
        v
  label_map[label_id] = person    <- reserve slot for this person
  person_faces = 0

    for img_name in sorted(os.listdir(person_path)):
          │
          v
    img = cv2.imread(img_path)
          │
          ├── None? ──> skipped += 1 ──> continue
          │
          v
    boxes = detect_faces(img)
          │
          ├── len == 0? ──> fallback:
          │                   gray  = cv2.cvtColor(img, GRAY)
          │                   clahe = CLAHE(clipLimit=2.0, grid(8,8))
          │                   face  = cv2.resize(clahe.apply(gray), (200,200))
          │
          └── len  > 0? ──> largest = max(boxes, key = w × h)
                            face    = preprocess_face(img, largest)
                            if face is None → skipped += 1 → continue
          │
          v
    faces.append(face)
    labels.append(label_id)
    person_faces += 1

  ── end image loop ──

  person_faces > 0?
    YES → print " person: N face(s)"
          label_id += 1              <- only increment if person had faces
    NO  → print " person: skipping"
          del label_map[label_id]    <- remove reserved slot

  ── end person loop ──
```

### Training and saving

```
  len(faces) == 0? ──> print ERROR ──> exit(1)
  len(label_map) < 2? ──> print WARNING (recognition meaningless with 1 person)

  recognizer.train(faces, np.array(labels))
        │
        v
  os.makedirs("data", exist_ok=True)
  recognizer.save("data/embeddings_lbph.yml")
        │
        v
  json.dump(
    {str(k): v for k, v in label_map.items()},   ← JSON keys must be strings
    open("data/label_map.json", "w"),
    indent=2
  )
        │
        v
  print summary (persons, faces, skipped, saved paths)
  EXIT
```

### Function: `detect_faces(image_bgr)`

```
  INPUT:  BGR colour image (numpy array)
  OUTPUT: list of (x, y, w, h) tuples — may be empty

  gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

  Pass 1:
    faces = face_cascade.detectMultiScale(
      gray,
      scaleFactor  = 1.1,    ← enlarge window by 10% each step
      minNeighbors = 5,      ← require 5 overlapping detections
      minSize      = (40,40) ← ignore boxes smaller than 40×40
      flags        = CASCADE_SCALE_IMAGE
    )

  if len(faces) == 0:
    Pass 2 (fallback — finer search):
      faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor  = 1.05,   ← finer 5% steps
        minNeighbors = 3,      ← more lenient
        minSize      = (20,20) ← catches smaller faces
        flags        = CASCADE_SCALE_IMAGE
      )

  return faces if len(faces) > 0 else []
```

---

## recognize.py — Internal Architecture

### Module-level startup (runs at import time)

```
  import recognize  (or  from src.recognize import recognize_image)
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  CONSTANTS                                                  │
  │  LBPH_PATH      = "data/embeddings_lbph.yml"                │
  │  LABEL_MAP_PATH = "data/label_map.json"                     │
  │  RECOGNITION_THR = 80                                       │
  └─────────────────────────────────────────────────────────────┘
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  CASCADE DISCOVERY  (same fallback chain as encode_faces)   │
  │  CASCADE_PATH = first existing candidate                    │
  │  if none → raise FileNotFoundError                          │
  └─────────────────────────────────────────────────────────────┘
        │
        v
  ┌─────────────────────────────────────────────────────────────┐
  │  MODEL LOADING  (once, at import)                           │
  │                                                             │
  │  face_cascade = cv2.CascadeClassifier(CASCADE_PATH)         │
  │                                                             │
  │  recognizer = cv2.face.LBPHFaceRecognizer_create(           │
  │                 radius=2, neighbors=16,                     │
  │                 grid_x=8, grid_y=8                          │
  │               )                                             │
  │  recognizer.read("data/embeddings_lbph.yml")                │
  │                 ↑ loads pre-trained weights from disk       │
  │                                                             │
  │  label_map = {                                              │
  │    int(k): v                                                │
  │    for k, v in json.load("data/label_map.json").items()     │
  │  }                                                          │
  │  # {0: "Alice", 1: "Bob", ...}                              │
  └─────────────────────────────────────────────────────────────┘
```

### Function: `detect_faces(image_bgr)` — identical to encode_faces.py

```
  Same two-pass Haar detection as encode_faces.py.
  Returns list of (x, y, w, h). May be empty.
```

### Function: `draw_label(image, text, x1, y1, x2, y2, color)`

```
  INPUT:  image (BGR), label text, box coords, BGR colour tuple
  OUTPUT: image modified in-place

  Step 1: draw bounding box
    cv2.rectangle(image, (x1,y1), (x2,y2), color, thickness=2)

  Step 2: measure text size
    (tw, th), baseline = cv2.getTextSize(
      text, cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.65, thickness=2
    )

  Step 3: position label (above box, or below if face is near top)
    label_y1 = y1 - th - 12   if  y1 - th - 12 >= 0
             = y2              otherwise  (label goes below box)
    label_y2 = label_y1 + th + 12

  Step 4: draw filled label background
    cv2.rectangle(image,
      (x1, label_y1), (x1 + tw + 8, label_y2),
      color, thickness=-1                         ← filled
    )

  Step 5: draw white text over background
    cv2.putText(image, text,
      (x1+4, label_y2-6),
      cv2.FONT_HERSHEY_SIMPLEX, 0.65,
      (255, 255, 255), thickness=2, lineType=LINE_AA
    )

  Visual result:
    ┌──────────────────┐
    │ Alice  87.3%     │  ← filled colour background
    ├──────────────────┤  ← top of bounding box
    │                  │
    │   face region    │  ← 2px coloured border
    │                  │
    └──────────────────┘
```

---

## app.py — Internal Architecture

### Startup sequence

```
  python app.py
        │
        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  IMPORTS                                                    │
  │                                                             │
  │  try:                                                       │
  │    from src.recognize import recognize_image  ← normal      │
  │  except ModuleNotFoundError:                                │
  │    from recognize import recognize_image      ← fallback    │
  │      (for when app.py and recognize.py are in same folder)  │
  └─────────────────────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  APP INIT                                                   │
  │                                                             │
  │  app = Flask(__name__)                                      │
  │  app.secret_key = os.environ.get("SECRET_KEY",              │
  │                     "change-me-in-production")              │
  │                                                             │
  │  UPLOAD_FOLDER = "static/uploads"                           │
  │  OUTPUT_FOLDER = "static/outputs"                           │
  │  ALLOWED_EXTS  = {png, jpg, jpeg, bmp, webp}                │
  │                                                             │
  │  os.makedirs(UPLOAD_FOLDER, exist_ok=True)  ← auto-create   │
  │  os.makedirs(OUTPUT_FOLDER, exist_ok=True)  ← auto-create   │
  └─────────────────────────────────────────────────────────────┘
```

### Route: `GET /`

```
  Browser: GET /
        │
        ▼
  index()
    input_image  = None
    output_image = None
    return render_template("index.html",
      input_image=None, output_image=None)
        │
        ▼
  Browser: renders upload form only (no result images shown)
```

### Route: `POST /`

```
  Browser: POST /  (multipart/form-data with "image" field)
        │
        ▼
  index()
        │
        ▼
  ── VALIDATION ────────────────────────────────────────────────
  "image" not in request.files?
    → flash("No file selected", "warning")
    → redirect(url_for("index"))  ← back to GET /

  request.files["image"].filename == ""?
    → flash("No file selected", "warning")
    → redirect

  allowed(filename)?
    → checks extension against ALLOWED_EXTS
    → NO: flash("Unsupported file type", "danger") → redirect

  ── FILE NAMING ───────────────────────────────────────────────
  stem, ext   = os.path.splitext(file.filename)
  unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
    e.g. "photo_a3f2c1b0.jpg"
    ↳ prevents collisions if same filename uploaded twice

  input_path  = "static/uploads/" + unique_name
  output_path = "static/outputs/" + unique_name

  ── SAVE & PROCESS ────────────────────────────────────────────
  file.save(input_path)        ← save original

  try:
    recognize_image(input_path, output_path=output_path)
  except FileNotFoundError as e:
    flash(str(e), "danger") → redirect
  except Exception as e:
    flash(f"Recognition failed: {e}", "danger") → redirect

  ── RESPONSE ──────────────────────────────────────────────────
  input_image  = input_path    ← "static/uploads/photo_a3f2c1b0.jpg"
  output_image = output_path   ← "static/outputs/photo_a3f2c1b0.jpg"

  return render_template("index.html",
    input_image=input_image,
    output_image=output_image)
        │
        ▼
  Browser: renders upload form + original image + annotated image
```

### Helper: `allowed(filename)`

```
  returns True  if  "." in filename
               AND  extension.lower() in {"png","jpg","jpeg","bmp","webp"}
  returns False otherwise
```

---

## templates/index.html — Render Logic

```
      ┌─────────────────────┐  ┌─────────────────────┐
      │  Original           │  │  Result             │
      │  <img src="/static/ │  │  <img src="/static/ │
      │    uploads/...jpg"> │  │    outputs/...jpg"> │
      └─────────────────────┘  └─────────────────────┘

```

---

## Haar Cascade Detection — Deep Dive

```
╔══════════════════════════════════════════════════════════════════════════╗
║                  HAAR CASCADE DETECTION INTERNALS                        ║
╚══════════════════════════════════════════════════════════════════════════╝

  INPUT: any-size BGR image
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 1: GREYSCALE CONVERSION                            │
  │                                                          │
  │  Haar cascade operates on single-channel images only.    │
  │  cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)                   │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 2: INTEGRAL IMAGE  (pre-computation)               │
  │                                                          │
  │  Before scanning, an integral image is computed once.    │
  │  integral[x][y] = sum of all pixels above and left of    │
  │  (x,y) in the original image.                            │
  │                                                          │
  │  This allows any rectangular sum to be computed in O(1)  │
  │  using only 4 lookups — makes feature evaluation fast.   │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 3: MULTI-SCALE SLIDING WINDOW                      │
  │                                                          │
  │  The base detection window is 24×24 px.                  │
  │  It is scaled up at each step:                           │
  │                                                          │
  │  Pass 1: each step × 1.1  (10% larger each iteration)    │
  │  Pass 2: each step × 1.05 (5%  larger each iteration)    │
  │                                                          │
  │  At each scale, the window slides across the entire      │
  │  image with a stride of ~10% of the window size.         │
  │                                                          │
  │  Total windows evaluated: thousands per image            │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 4: HAAR FEATURE EVALUATION                         │
  │                                                          │
  │  Three feature types inside each window:                 │
  │                                                          │
  │  (A) Edge features     (B) Line features                 │
  │                                                          │
  │  (C) Diagonal features                                   │
  │                                                          │
  │  Each feature value = white_sum − dark_sum               │
  │  Computed in O(1) using integral image                   │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 5: CASCADE CLASSIFIER  (38 stages)                 │
  │                                                          │
  │  Each stage is a boosted ensemble of weak classifiers.   │
  │                                                          │
  │  Stage 1 (2 features) ──► FAIL? ──YES──► REJECT (fast)   │
  │     │ PASS                                               │
  │  Stage 2 (5 features) ──► FAIL? ──YES──► REJECT          │
  │     │ PASS                                               │
  │  Stage 3 ...                                             │
  │     │                                                    │
  │  Stage 38 (200+ features) ──► PASS ──► FACE CONFIRMED    │
  │                                                          │
  │  ~99% of windows rejected at stage 1 or 2                │
  │  Only ~0.01% of windows reach stage 38                   │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  STEP 6: NON-MAXIMUM SUPPRESSION                         │
  │                                                          │
  │  Multiple overlapping detections of the same face are    │
  │  merged. minNeighbors controls how many overlapping      │
  │  rectangles must agree before a detection is accepted.   │
  │                                                          │
  │  minNeighbors=5 → strict, fewer false positives          │
  │  minNeighbors=3 → lenient, catches more faces            │
  └──────────────────────────────────────────────────────────┘
       │
       ▼
  List of (x, y, w, h) bounding boxes
       │
       ├── encoding phase → pick LARGEST box (max w×h)
       └── recognition phase → use ALL boxes
```

---

## Face Preprocessing Pipeline

```
  This pipeline is IDENTICAL in encode_faces.py and recognize.py.
  Consistency is critical — if preprocessing differs between training
  and inference, recognition accuracy drops significantly.

  INPUT: BGR image + (x, y, w, h) bounding box
        │
        ▼
  ┌───────────────────────────────────────────────────────────┐
  │  1. ADD PADDING                                           │
  │                                                           │
  │  pad_x = w × 0.20                                         │
  │  pad_y = h × 0.20                                         │
  │                                                           │
  │  Before padding:          After padding:                  │
  │  ┌──────────────┐         ┌──────────────────┐            │
  │  │   face box   │    →    │  ┌──────────────┐│            │
  │  │  (tight fit) │         │  │   face box   ││            │
  │  └──────────────┘         │  └──────────────┘│            │
  │                           └──────────────────┘            │
  │                           includes forehead, chin, sides  │
  │                                                           │
  │  Clamped to image bounds using max(0,...) min(iw,...)     │
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  ┌───────────────────────────────────────────────────────────┐
  │  2. CROP                                                  │
  │  crop = image[y1:y2, x1:x2]                               │
  │  if crop.size == 0 → return None (skip this face)         │
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  ┌───────────────────────────────────────────────────────────┐
  │  3. GREYSCALE CONVERSION                                  │
  │  gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)            │
  │  LBPH only needs intensity values, not colour             │
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  ┌───────────────────────────────────────────────────────────┐
  │  4. CLAHE NORMALISATION                                   │
  │                                                           │
  │  clahe = cv2.createCLAHE(                                 │
  │    clipLimit    = 2.0,   ← cap contrast amplification     │
  │    tileGridSize = (8,8)  ← divide into 64 local regions   │
  │  )                                                        │
  │  gray = clahe.apply(gray)                                 │
  │                                                           │
  │  Effect: compensates for uneven lighting, shadows,        │
  │  overexposure — without amplifying noise.                 │              
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  ┌───────────────────────────────────────────────────────────┐
  │  5. RESIZE                                                │
  │  face = cv2.resize(gray, (200, 200))                      │
  │  Standardises all face images to the same size            │
  │  LBPH requires consistent input dimensions                │
  └───────────────────────────────────────────────────────────┘
        │
        ▼
  OUTPUT: 200×200 greyscale numpy array (dtype uint8)
```

---

## Full End-to-End Flow

```
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  USER JOURNEY: from browser to annotated result                      ║
  ╚══════════════════════════════════════════════════════════════════════╝

  [1] User opens http://localhost:5000
      │
      │  GET /
      ▼
  [2] app.py → render_template("index.html", input=None, output=None)
      │
      ▼
  [3] Browser displays upload form

  [4] User selects an image and clicks "Upload & Recognise"
      │
      │  POST /  (multipart/form-data, field "image")
      ▼
  [5] app.py validates:
        file present? yes
        extension allowed? yes
      │
      ▼
  [6] app.py generates unique filename:
        "photo_a3f2c1b0.jpg"
      │
      ▼
  [7] app.py saves original:
        static/uploads/photo_a3f2c1b0.jpg
      │
      ▼
  [8] app.py calls:
        recognize_image(
          "static/uploads/photo_a3f2c1b0.jpg",
          output_path="static/outputs/photo_a3f2c1b0.jpg"
        )
      │
      ▼
  [9] recognize.py: cv2.imread(image_path)
      │
      ▼
  [10] recognize.py: detect_faces(image)
         Two-pass Haar cascade scan
         Returns: [(x1,y1,w1,h1), (x2,y2,w2,h2), ...]
      │
      │  0 faces? → write "No face detected" text → jump to [15]
      ▼
  [11] For each face box:
         preprocess_face(image, box)
           → 20% padded crop
           → BGR to grey
           → CLAHE
           → resize 200×200
      │
      ▼
  [12] recognizer.predict(face_200x200)
         returns (label_id, lbph_distance)
      │
      ▼
  [13] lbph_distance < 80?
         YES → name = label_map[label_id], confidence = 100 − dist, GREEN
         NO  → name = "Unknown", confidence = 0, RED
      │
      ▼
  [14] draw_label(image, label, coords, color)
         rectangle + filled background + white text
      │
      ▼  (repeat [11]–[14] for every detected face)
      │
      ▼
  [15] cv2.imwrite("static/outputs/photo_a3f2c1b0.jpg", annotated_image)
      │
      ▼
  [16] app.py receives return (annotated numpy array)
      │
      ▼
  [17] app.py calls:
        render_template("index.html",
          input_image  = "static/uploads/photo_a3f2c1b0.jpg",
          output_image = "static/outputs/photo_a3f2c1b0.jpg"
        )
      │
      ▼
  [18] index.html renders:
        ┌──────────────────────┐  ┌──────────────────────┐
        │  Original            │  │  Result              │
        │  (no annotations)    │  │  ┌────────────────┐  │
        │                      │  │  │ Alice  87.3%   │  │
        │  <img src="/static/  │  │  └────────────────┘  │
        │   uploads/photo_...> │  │  <img src="/static/  │
        │                      │  │   outputs/photo_...> │
        └──────────────────────┘  └──────────────────────┘
      │
      ▼
  [19] User sees both images side by side
```

---

## Decision Logic and Thresholds

```
  LBPH distance → confidence % conversion:

    confidence_pct = max(0.0, 100.0 − lbph_distance)

    distance =   0  →  confidence = 100.0%  (impossible in practice)
    distance =  20  →  confidence =  80.0%  (very strong match)
    distance =  40  →  confidence =  60.0%  (good match)
    distance =  60  →  confidence =  40.0%  (acceptable match)
    distance =  79  →  confidence =  21.0%  (just under threshold)
    distance =  80  →  UNKNOWN (at threshold boundary)
    distance = 100  →  UNKNOWN (well above threshold)
    distance = 200  →  UNKNOWN (completely different face)

  RECOGNITION_THR tuning impact:

    THR = 60   very strict   → fewer false positives, more "Unknown"
    THR = 80   default       → balanced for typical datasets
    THR = 100  lenient       → more matches, risk of mis-identification
    THR = 120  very lenient  → nearly always returns a name (unreliable)

  Box colour mapping:

    lbph_distance < THR  →  BGR (0, 200, 0)   = GREEN
    lbph_distance ≥ THR  →  BGR (0, 0, 210)   = RED
    no face found        →  text in BGR (0, 0, 255) = RED text
```