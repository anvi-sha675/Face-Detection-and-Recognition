import cv2
import pickle
import numpy as np
import os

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

# Lower  → stricter match (fewer false positives, may miss valid faces)
# Higher → looser  match (more matches, may mis-identify faces)
# Tune between 60–120 depending on your dataset size and lighting variation.
RECOGNITION_THR = 80

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=2, neighbors=16, grid_x=8, grid_y=8
)
recognizer.read(LBPH_PATH)

with open(EMBEDDING_PATH, "rb") as f:
    data = pickle.load(f)

label_map: dict = data["label_map"]   


def detect_faces(image_bgr):
    """
    Two-pass Haar detection. Returns list of (x, y, w, h).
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
    Crop with 20 % padding → greyscale → CLAHE → resize.
    Returns (face_gray, padded_box) or (None, box) on failure.
    """
    (x, y, w, h) = box
    ih, iw = image_bgr.shape[:2]

    pad_x = int(w * 0.20)
    pad_y = int(h * 0.20)
    x1 = max(0, x - pad_x);  y1 = max(0, y - pad_y)
    x2 = min(iw, x + w + pad_x); y2 = min(ih, y + h + pad_y)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None, (x1, y1, x2, y2)

    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)
    return cv2.resize(gray, target_size), (x1, y1, x2, y2)


def draw_label(image, text, x1, y1, x2, y2, color):
    """Draw bounding box + filled label background + white text."""
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    label_y1 = y1 - th - 12 if y1 - th - 12 >= 0 else y2
    label_y2 = label_y1 + th + 12

    cv2.rectangle(image, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
    cv2.putText(
        image, text,
        (x1 + 4, label_y2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (255, 255, 255), 2, cv2.LINE_AA,
    )

def recognize_image(image_path, output_path=None):
    """
    Detect and recognise all faces in *image_path*.
    Annotates the image with bounding boxes and name labels.

    - Green box → known person
    - Red box   → unknown

    Saves the result to *output_path* if provided.
    Returns the annotated BGR image.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    boxes = detect_faces(image)

    if len(boxes) == 0:
        
        cv2.putText(
            image, "No face detected",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (0, 0, 255), 2, cv2.LINE_AA,
        )
    else:
        for box in boxes:
            face_img, (fx1, fy1, fx2, fy2) = preprocess_face(image, box)

            if face_img is None:
                continue

            label_id, lbph_dist = recognizer.predict(face_img)

            if lbph_dist < RECOGNITION_THR:
                name      = label_map.get(label_id, "Unknown")
                conf_pct  = max(0.0, 100.0 - lbph_dist)
                color     = (0, 200, 0)        # green
            else:
                name      = "Unknown"
                conf_pct  = 0.0
                color     = (0, 0, 210)        # red

            label = f"{name}  {conf_pct:.1f}%"
            draw_label(image, label, fx1, fy1, fx2, fy2, color)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image)

    return image