from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import uuid
from app.pipeline import extract_audio, run_pipeline
from app.database import save_results

app = FastAPI(title="Urdu Transcription API")

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/transcribe")
async def transcribe_clip(file: UploadFile = File(...)):
    unique_id = str(uuid.uuid4())[:8]
    clip_name = f"{unique_id}_{file.filename}"
    input_path = os.path.join(UPLOAD_DIR, clip_name)
    audio_path = os.path.join(UPLOAD_DIR, f"{unique_id}_clean.wav")

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        extract_audio(input_path, audio_path)
        segments = run_pipeline(audio_path, clip_name)
        save_results(clip_name, segments)

        return JSONResponse(content={
            "status": "success",
            "clip_name": clip_name,
            "total_segments": len(segments),
            "total_words": sum(len(s['words']) for s in segments),
            "segments": segments
        })

    except Exception as e:
        import traceback
        print("=== ERROR ===")
        print(traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": str(e)})

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)
        if os.path.exists(audio_path):
            os.remove(audio_path)