from flask import Flask, request, jsonify
from deepface import DeepFace
import tempfile
import os

app = Flask(__name__)

@app.route("/emotion", methods=["POST"])
def analyze_emotion():
    if "file" not in request.files:
        return jsonify({"error": "No file received"}), 400

    file = request.files["file"]

    # save temporary image
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        file.save(tmp.name)
        img_path = tmp.name

    try:
        result = DeepFace.analyze(img_path, actions=["emotion"])
        emotion = result["dominant_emotion"]
        os.unlink(img_path)
        return jsonify({"emotion": emotion})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def home():
    return "Emotion API is running!"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)