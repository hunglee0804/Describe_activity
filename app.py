import base64
import tempfile
import os
from flask import Flask, render_template, request, redirect, url_for
from help import caption


app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    if "image" not in request.files:
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        return redirect(url_for("index"))

    
    # Read image bytes ONCE
    image_bytes = file.read()

    # Convert to Base64 for display
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_ext = os.path.splitext(file.filename)[1].replace(".", "")

    # Create temporary file for ML
    with tempfile.NamedTemporaryFile(delete=True, suffix=f".{image_ext}") as tmp:
        tmp.write(image_bytes)
        tmp.flush()

        result = caption(tmp.name)

    return render_template(
        "generate.html",
        result=result,
        image_data=encoded_image,
        image_ext=image_ext
    )



@app.route("/preview")
def preview():
    return render_template("preview.html")


if __name__ == "__main__":
    app.run(debug=True)
