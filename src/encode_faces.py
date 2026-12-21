import cv2
import os
import pickle
import numpy as np

DATASET_PATH   = "data/dataset"
EMBEDDING_PATH = "data/embeddings.pkl"
LBPH_PATH      = "data/embeddings_lbph.yml"

_CASCADE_CANDIDATES = [
    os.path.join("models", "haarcascade_frontalface_default.xml"),
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
]
CASCADE_PATH = next((p for p in _CASCADE_CANDIDATES if os.path.exists(p)), None)

if CASCADE_PATH is None:
    raise FileNotFoundError(
        "haarcascade_frontalface_default.xml not found.\n"
        "Copy it into the models/ folder or reinstall opencv-python."
    )

print(f"Using cascade: {CASCADE_PATH}")

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=2, neighbors=16, grid_x=8, grid_y=8
)

def detect_faces(image_bgr):
    """
    Return list of (x, y, w, h) face boxes detected in a BGR image.
    Uses a two-pass approach: normal scale first, then a larger
    scaleFactor for smaller/further faces.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    if len(faces) == 0:
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(20, 20),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

    return faces if len(faces) > 0 else []


def preprocess_face(image_bgr, box, target_size=(200, 200)):
    """
    Crop face with 20 % padding → greyscale → CLAHE normalisation → resize.
    Returns a greyscale face image or None if crop is invalid.
    """
    (x, y, w, h) = box
    ih, iw = image_bgr.shape[:2]

    pad_x = int(w * 0.20)
    pad_y = int(h * 0.20)
    x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x); y2 = min(ih, y + h + pad_y)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)
    return cv2.resize(gray, target_size)


faces     = []   # preprocessed face images
labels    = []   # integer label ids
label_map = {}   # {int_id: "PersonName"}
label_id  = 0
skipped   = 0

print("\nEncoding dataset …\n")

for person in sorted(os.listdir(DATASET_PATH)):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person
    person_faces = 0

    for img_name in sorted(os.listdir(person_path)):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"    [skip] cannot read {img_path}")
            skipped += 1
            continue

        boxes = detect_faces(img)

        if len(boxes) == 0:
            # No face detected – use whole image as fallback
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            face  = clahe.apply(gray)
            face  = cv2.resize(face, (200, 200))
        else:
            # Use the largest detected face (closest to camera)
            largest = max(boxes, key=lambda b: b[2] * b[3])
            face = preprocess_face(img, largest)
            if face is None:
                skipped += 1
                continue

        faces.append(face)
        labels.append(label_id)
        person_faces += 1

    if person_faces > 0:
        print(f"  ✓ {person}: {person_faces} face(s) encoded")
        label_id += 1
    else:
        print(f"  ✗ {person}: no usable images – skipping")
        del label_map[label_id]

if len(faces) == 0:
    print("\nERROR: No faces collected.")
    print("Check that data/dataset/<PersonName>/ folders contain clear face images.")
    exit(1)

if len(label_map) < 2:
    print("\nWARNING: Only one person in the dataset.")
    print("Add at least one more person for recognition to be meaningful.")

print(f"\nTraining LBPH recogniser on {len(faces)} face(s) …")
recognizer.train(faces, np.array(labels))

os.makedirs(os.path.dirname(EMBEDDING_PATH), exist_ok=True)
recognizer.save(LBPH_PATH)

with open(EMBEDDING_PATH, "wb") as f:
    pickle.dump({"label_map": label_map}, f)

print("\n Encoding complete!")
print(f"  Persons  : {len(label_map)}")
print(f"  Faces    : {len(faces)}")
print(f"  Skipped  : {skipped}")
print(f"  Saved to : {LBPH_PATH}")