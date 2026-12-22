
from flask import Flask, request, render_template_string
from pathlib import Path
from werkzeug.utils import secure_filename

from predict_image import predict_image

app = Flask(__name__)

BASE = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>DeepGuard AI - Image Analysis</title>
    <style>
        body {
            background: #101827;
            color: white;
            font-family: Arial;
            text-align: center;
            padding: 60px;
        }

        h1 {
            color: #38bdf8;
        }

        .card {
            background: #1e293b;
            padding: 30px;
            border-radius: 15px;
            max-width: 500px;
            margin: auto;
        }

        button {
            background: #0284c7;
            color: white;
            border: none;
            padding: 12px 25px;
            cursor: pointer;
            border-radius: 8px;
        }

        input {
            margin: 20px;
        }

        img {
            max-width: 100%;
            margin-top: 20px;
            border-radius: 10px;
        }
    </style>
</head>

<body>

<h1>DeepGuard AI</h1>
<h2>Image Authenticity Detection</h2>

<div class="card">

<form method="POST" enctype="multipart/form-data">

    <input type="file" name="image" accept=".jpg,.jpeg,.png,.webp" required>

    <br>

    <button type="submit">Analyse Image</button>

</form>

{% if result %}

    <h2>Analysis Result</h2>

    <h3>{{ result.prediction | upper }}</h3>

    {% for label, score in result.scores.items() %}
        <p>{{ label | upper }}: {{ score }}%</p>
    {% endfor %}

    <p>These scores are model estimates, not proof.</p>

    <img src="{{ image_url }}">

{% endif %}

{% if error %}
    <p>{{ error }}</p>
{% endif %}

</div>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    image_url = None
    error = None

    if request.method == "POST":

        uploaded_file = request.files.get("image")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select an image."

        else:
            filename = secure_filename(
                uploaded_file.filename
            )

            extension = Path(filename).suffix.lower()

            if extension not in ALLOWED_EXTENSIONS:
                error = "Unsupported image format."

            else:
                try:
                    save_path = UPLOAD_FOLDER / filename

                    uploaded_file.save(save_path)

                    result = predict_image(save_path)

                    image_url = "/static/uploads/" + filename

                except Exception as e:
                    error = f"Analysis failed: {e}"

    return render_template_string(
        HTML,
        result=result,
        image_url=image_url,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
