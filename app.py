import os
import uuid
from flask import Flask, render_template, request, flash, redirect, url_for

try:
    from src.recognize import recognize_image
except ModuleNotFoundError:
    from recognize import recognize_image

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")

UPLOAD_FOLDER    = os.path.join("static", "uploads")
OUTPUT_FOLDER    = os.path.join("static", "outputs")
ALLOWED_EXTS     = {"png", "jpg", "jpeg", "bmp", "webp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS


@app.route("/", methods=["GET", "POST"])
def index():
    input_image = output_image = None

    if request.method == "POST":
        if "image" not in request.files or request.files["image"].filename == "":
            flash("No file selected.", "warning")
            return redirect(url_for("index"))

        file = request.files["image"]

        if not allowed(file.filename):
            flash(f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTS)}", "danger")
            return redirect(url_for("index"))

        stem, ext   = os.path.splitext(file.filename)
        unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"

        input_path  = os.path.join(UPLOAD_FOLDER, unique_name)
        output_path = os.path.join(OUTPUT_FOLDER, unique_name)

        file.save(input_path)

        try:
            recognize_image(input_path, output_path=output_path)
        except FileNotFoundError as e:
            flash(str(e), "danger")
            return redirect(url_for("index"))
        except Exception as e:
            flash(f"Recognition failed: {e}", "danger")
            return redirect(url_for("index"))

        input_image  = input_path
        output_image = output_path

    return render_template("index.html",
                           input_image=input_image,
                           output_image=output_image)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)