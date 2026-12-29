import os
import re
import subprocess
import tempfile
import threading
import time
import wave
from collections import defaultdict, deque

import numpy as np

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/models/model")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "large-v3-turbo")
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "fr")
CPU_THREADS = int(os.environ.get("CPU_THREADS", "16"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "2"))
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", "4"))
MAX_UPLOAD_BYTES = int(float(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
RATE_LIMIT_PER_5MIN = int(os.environ.get("RATE_LIMIT_PER_5MIN", "60"))

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

model = WhisperModel(
    MODEL_DIR,
    device="cpu",
    compute_type="int8",
    cpu_threads=CPU_THREADS,
    num_workers=NUM_WORKERS,
)

semaphore = threading.BoundedSemaphore(MAX_CONCURRENT)
rate_lock = threading.Lock()
request_log = defaultdict(deque)

app = FastAPI(
    title="MedicalCity Voice — OpenWhispr Self-Hosted STT",
    version="1.0.0",
    docs_url="/docs",
    openapi_url="/openapi.json",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _rate_limited(ip: str) -> bool:
    now = time.time()
    cutoff = now - 300
    with rate_lock:
        q = request_log[ip]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_5MIN:
            return True
        q.append(now)
        if len(request_log) > 10000:
            for k in list(request_log.keys())[:2000]:
                if not request_log[k]:
                    request_log.pop(k, None)
    return False


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "ready": True, "model": MODEL_LABEL, "backend": "faster-whisper-int8-cpu"}


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{"id": MODEL_LABEL, "object": "model", "created": 1700000000, "owned_by": "medicalcity"}],
    }


def _safe_ext(filename: str) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    return ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext or "") else ".webm"


def _transcribe_sync(data: bytes, filename: str, language: str | None, prompt: str | None) -> str:
    ext = _safe_ext(filename)
    in_fd, in_path = tempfile.mkstemp(suffix=ext)
    wav_path = in_path + ".wav"
    try:
        with os.fdopen(in_fd, "wb") as f:
            f.write(data)
        conv = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-i", in_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if conv.returncode != 0:
            raise ValueError("Audio illisible ou format non reconnu par ffmpeg.")

        lang = (language or "").strip().lower()
        if lang in ("", "auto"):
            lang = None if DEFAULT_LANGUAGE.lower() == "auto" else DEFAULT_LANGUAGE
        elif lang.startswith("auto") or not re.fullmatch(r"[a-z]{2,3}(-[a-zA-Z0-9]+)?", lang):
            lang = None

        with wave.open(wav_path, "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

        fr_default_prompt = os.environ.get(
            "FR_INITIAL_PROMPT",
            "Transcription médicale en français. Termes fréquents : INR, AVK, warfarine, AOD, paracétamol, metformine, fibrillation auriculaire.",
        ).strip()
        effective_prompt = (prompt or "").strip() or (fr_default_prompt if lang == "fr" else None)
        common = dict(
            language=lang,
            beam_size=5,
            condition_on_previous_text=False,
            initial_prompt=effective_prompt,
        )
        try:
            segments, _info = model.transcribe(pcm, vad_filter=True, vad_parameters={"min_silence_duration_ms": 400}, **common)
            parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        except Exception:
            segments, _info = model.transcribe(pcm, vad_filter=False, **common)
            parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(p for p in parts if p).strip()
    finally:
        for p in (in_path, wav_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


@app.post("/audio/transcriptions")
@app.post("/v1/audio/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    response_format: str | None = Form(None),
):
    import asyncio

    ip = request.client.host if request.client else "unknown"
    xff = request.headers.get("x-forwarded-for")
    if xff:
        ip = xff.split(",")[0].strip()
    if _rate_limited(ip):
        return JSONResponse(status_code=429, content={"error": {"message": "Trop de requêtes, réessayez dans quelques minutes.", "type": "rate_limit_error"}})

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=413, content={"error": {"message": f"Fichier trop volumineux (maximum {int(MAX_UPLOAD_BYTES / 1024 / 1024)} Mo).", "type": "invalid_request_error"}})
    if not data:
        return JSONResponse(status_code=400, content={"error": {"message": "Fichier audio vide.", "type": "invalid_request_error"}})

    loop = asyncio.get_running_loop()
    acquired = await loop.run_in_executor(None, semaphore.acquire, True, 240.0)
    if not acquired:
        return JSONResponse(status_code=503, content={"error": {"message": "Serveur de transcription saturé, réessayez.", "type": "server_overloaded"}})
    try:
        text = await asyncio.to_thread(_transcribe_sync, data, file.filename or "audio.webm", language, prompt)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": {"message": str(e), "type": "invalid_request_error"}})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": {"message": f"Erreur de transcription : {e}", "type": "server_error"}})
    finally:
        semaphore.release()

    if (response_format or "").lower() == "text":
        return PlainTextResponse(text)
    return {"text": text}
