
# Face Detection and Recognition

A Python-based Face Detection and Recognition System that combines computer vision and facial recognition techniques to detect faces and identify individuals from facial data.

## Overview

This project implements a face detection and recognition application using Python. It provides a structured approach to face encoding, recognition, and image processing, with a web-based interface for interacting with the system.

## Features

- **Face Detection:** Detects human faces from input images.
- **Face Encoding:** Extracts and stores facial embeddings for recognition.
- **Face Recognition:** Identifies individuals using stored facial embeddings.
- **Web Interface:** Browser-based interface for interacting with the application.
- **Modular Architecture:** Separates encoding, recognition, and utility functionalities.
- **Model Integration:** Includes model configuration and face detection resources.

## Tech Stack

- **Language:** Python
- **Computer Vision:** OpenCV
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Face Recognition:** Facial Embeddings
- **Model Configuration:** Haar Cascade and Caffe

## Project Structure

```text
Face-Detection-and-Recognition/
│
├── data/
│   └── dataset/
│
├── models/
│   └── deploy.prototxt
│
├── src/
│   ├── encode_faces.py
│   ├── recognize.py
│   └── utils.py
│
├── static/
│   ├── outputs/
│   └── uploads/
│
├── templates/
│   └── index.html
│
├── app.py
├── haarcascade_frontalface_default.xml
├── requirements.txt
├── .gitignore
├── README.md
├── ARCHITECTURE_README.md
├── FACE_RECOGNITION_README.md
└── PROJECT_STRUCTURE.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Face-Detection-and-Recognition.git
cd Face-Detection-and-Recognition
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

Open the local URL displayed in the terminal to access the application.

## Core Modules

| File | Description |
|---|---|
| `app.py` | Main application entry point |
| `encode_faces.py` | Facial encoding functionality |
| `recognize.py` | Face recognition functionality |
| `utils.py` | Helper functions and utilities |
| `index.html` | Web application interface |
| `haarcascade_frontalface_default.xml` | Haar Cascade face detection resource |
| `deploy.prototxt` | Model architecture configuration |

## Documentation

- `ARCHITECTURE_README.md` – System architecture and design.
- `FACE_RECOGNITION_README.md` – Face recognition implementation details.
- `PROJECT_STRUCTURE.md` – Project directory organization.

## Future Enhancements

- Real-time face detection and recognition.
- Improved recognition accuracy under different lighting conditions.
- Multiple face recognition support.
- Face database management.
- Enhanced user interface and recognition reports.

## License

This project is available for educational and learning purposes.

---

**Developed using Python and Computer Vision.**

