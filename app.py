from flask import Flask, render_template, request
import whisper
from transformers import pipeline
import os

import os

os.environ["PATH"] += os.pathsep + r"C:\Users\HP\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin"

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load Models
model = whisper.load_model("base")
sentiment_pipeline = pipeline("sentiment-analysis")

@app.route("/", methods=["GET", "POST"])
def index():

    transcription = ""
    sentiment = ""
    error_message = ""

    if request.method == "POST":
        audio = request.files.get("audio")

        if not audio or audio.filename == "":
            error_message = "Please upload an audio file."
        else:
            try:
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], audio.filename)
                audio.save(filepath)

                result = model.transcribe(filepath)
                transcription = result.get("text", "").strip()

                if transcription:
                    sentiment_result = sentiment_pipeline(transcription)
                    sentiment = sentiment_result[0].get("label", "")
                else:
                    error_message = "Could not extract speech from this file."
            except Exception as exc:
                error_message = f"Audio processing failed: {exc}"

    return render_template("index.html",
                           transcription=transcription,
                           sentiment=sentiment,
                           error_message=error_message)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)