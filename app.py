"""FastAPI Speech-to-Text (Gemini) and Text-to-Speech (edge-tts) API server."""

from __future__ import annotations

import base64
import hmac
import os
import shutil
import subprocess
from pathlib import Path

import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.8-flash,gemini-3.7-flash,gemini-3.1-flash-lite",
    ).split(",")
    if m.strip()
]
USE_VERTEXAI = os.getenv("USE_VERTEXAI", "false").strip().lower() in {"1", "true", "yes"}
DEFAULT_TTS_VOICE = os.getenv("DEFAULT_TTS_VOICE", "en-US-AriaNeural").strip()
DEVICE_TOKEN = os.getenv("DEVICE_TOKEN", "").strip()  # shared secret for write endpoints
MAX_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB inline limit

# Audio format expected by the ESP32 PCM5102A DAC (I2S1).
ESP32_SAMPLE_RATE = 16_000  # Hz
ESP32_CHANNELS = 1
ESP32_BITS = 16

# Spoken reply must match the language the user used (English or Tamil).
ROBOT_SYSTEM_PROMPT = (
    "You are a friendly robot assistant. Reply in the SAME language the user spoke: "
    "Tamil or English (or the same mix they used). "
    "When responding in Tamil, write ONLY in Tamil script (Tamil Unicode letters such as வணக்கம்), "
    "never romanized Latin letters. "
    "Reply in 2-4 natural, conversational sentences. Plain text only, no markdown, no bullet points. "
    "Be warm, helpful, and speak like a real person talking to a friend."
)

TAMIL_TTS_VOICE = "ta-IN-PallaviNeural"  # natural Tamil (India) female voice

AUDIO_EXTENSION_MIME_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
}

app = FastAPI(
    title="Free Voice API (STT + TTS + Voice Chat)",
    description="Speech-to-Text powered by Gemini and Text-to-Speech powered by edge-tts.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def require_device_token(request: Request, call_next):
    """Protect API-writing endpoints when DEVICE_TOKEN is configured."""
    if DEVICE_TOKEN and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        supplied = request.headers.get("X-Device-Token", "")
        if not hmac.compare_digest(supplied, DEVICE_TOKEN):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing device token"})
    return await call_next(request)


STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_cached_voices: list[dict[str, str]] | None = None


class TTSRequest(BaseModel):
    """Request payload for the Text-to-Speech endpoint."""

    text: str = Field(..., min_length=1, max_length=5000, description="Text to synthesize into speech.")
    voice: str = Field(default=DEFAULT_TTS_VOICE, description="edge-tts voice ShortName.")
    rate: str = Field(default="+0%", description="Speaking rate adjustment, e.g. '+10%' or '-10%'.")
    pitch: str = Field(default="+0Hz", description="Pitch adjustment, e.g. '+5Hz' or '-5Hz'.")


class STTSchema(BaseModel):
    """Structured output schema for Speech-to-Text transcription."""

    transcript: str


class VoiceChatSchema(BaseModel):
    """Structured output schema for single-pass audio transcription + reply."""

    transcript: str
    reply: str


def _get_genai_client() -> genai.Client:
    """Create a Google Gen AI client configured for AI Studio or optional Vertex AI mode."""
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing. Add it to your .env file.",
        )
    http_options = types.HttpOptions(
        timeout=25_000,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    if USE_VERTEXAI:
        return genai.Client(vertexai=True, api_key=GEMINI_API_KEY, http_options=http_options)
    return genai.Client(api_key=GEMINI_API_KEY, http_options=http_options)


def _model_candidates() -> list[str]:
    """Return ordered unique Gemini model candidates starting with GEMINI_MODEL."""
    seen: set[str] = set()
    ordered: list[str] = []
    for name in [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _generate_with_fallback(
    client: genai.Client,
    contents: list[object],
    config: types.GenerateContentConfig | None = None,
) -> tuple[types.GenerateContentResponse, str]:
    """Call generate_content with fallback models if a model returns transient overload/not-found."""
    last_exc: Exception | None = None
    for model_name in _model_candidates():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return response, model_name
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(code in msg for code in ("503", "UNAVAILABLE", "429", "404", "NOT_FOUND")):
                continue
            raise
    raise last_exc or RuntimeError("No Gemini model candidates available.")


def _resolve_audio_mime_type(content_type: str | None, filename: str | None) -> str:
    """Normalize uploaded audio content type or infer it from the filename extension."""
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type == "video/webm":
            return "audio/webm"
        if base_type.startswith("audio/"):
            return base_type

    if filename:
        ext = Path(filename).suffix.lower()
        if ext in AUDIO_EXTENSION_MIME_MAP:
            return AUDIO_EXTENSION_MIME_MAP[ext]

    return "audio/wav"


async def _read_audio_upload(file: UploadFile) -> tuple[bytes, str]:
    """Read and validate an uploaded audio file, returning (bytes, mime_type)."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.",
        )
    mime_type = _resolve_audio_mime_type(file.content_type, file.filename)
    return audio_bytes, mime_type


async def _synthesize_speech(text: str, voice: str, rate: str, pitch: str) -> bytes:
    """Synthesize text into MP3 bytes using edge-tts."""
    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text must not be blank.")

    audio_buffer = bytearray()
    try:
        communicate = edge_tts.Communicate(
            text=cleaned,
            voice=voice or DEFAULT_TTS_VOICE,
            rate=rate or "+0%",
            pitch=pitch or "+0Hz",
        )
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.extend(chunk["data"])
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Text-to-Speech failed: {exc}") from exc

    if not audio_buffer:
        raise HTTPException(status_code=502, detail="Text-to-Speech produced no audio.")
    return bytes(audio_buffer)


def _is_tamil(text: str) -> bool:
    """Detect Tamil script (Unicode U+0B80-U+0BFF) in a reply."""
    return any("\u0b80" <= char <= "\u0bff" for char in text)


def _b64_header(value: str) -> str:
    """Encode UTF-8 text into an ASCII-safe HTTP header value."""
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _ffmpeg_executable() -> str | None:
    """Find ffmpeg on PATH, or fall back to the static binary in imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _mp3_to_pcm16(mp3_bytes: bytes, sample_rate: int = ESP32_SAMPLE_RATE) -> bytes:
    """Convert edge-tts MP3 into raw mono 16-bit PCM at the requested sample rate."""
    ffmpeg = _ffmpeg_executable()
    if not ffmpeg:
        raise HTTPException(
            status_code=500,
            detail="ffmpeg is unavailable. Install ffmpeg or add imageio-ffmpeg to requirements.",
        )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", "pipe:0",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", str(ESP32_CHANNELS),
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            command,
            input=mp3_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PCM conversion failed: {exc}") from exc

    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[:500]
        raise HTTPException(status_code=502, detail=f"PCM conversion failed: {detail}")
    return proc.stdout


async def _run_voice_chat(
    file: UploadFile,
    voice: str | None,
    system_prompt: str,
    auto_voice: bool = False,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> tuple[dict[str, str], bytes]:
    """Shared speech-in -> Gemini -> edge-tts flow. Returns (metadata, mp3_bytes)."""
    audio_bytes, mime_type = await _read_audio_upload(file)
    client = _get_genai_client()

    instruction = (
        f"{system_prompt}\n\n"
        "Listen to the attached audio. Return JSON with:\n"
        "- 'transcript': verbatim transcription of what the user said (use native Tamil script for Tamil, not romanized letters)\n"
        "- 'reply': your natural spoken reply to the user"
    )

    try:
        response, used_model = _generate_with_fallback(
            client=client,
            contents=[
                instruction,
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VoiceChatSchema,
            ),
        )
        parsed = VoiceChatSchema.model_validate_json(response.text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Voice chat generation failed: {exc}") from exc

    reply_text = parsed.reply.strip() or "I did not catch that. Could you repeat it?"

    if auto_voice and _is_tamil(reply_text):
        # Tamil script must always use a Tamil voice, even when the client sent
        # an English voice override such as en-US-JennyNeural from the ESP32.
        chosen_voice = TAMIL_TTS_VOICE
    elif voice and voice.strip():
        chosen_voice = voice.strip()
    else:
        chosen_voice = DEFAULT_TTS_VOICE

    mp3_bytes = await _synthesize_speech(
        text=reply_text,
        voice=chosen_voice,
        rate=rate,
        pitch=pitch,
    )

    metadata = {
        "transcript": parsed.transcript.strip(),
        "reply": reply_text,
        "model": used_model,
        "voice": chosen_voice,
    }
    return metadata, mp3_bytes


@app.get("/", include_in_schema=False)
async def serve_ui() -> Response:
    """Serve the interactive test UI when present, otherwise a simple status page."""
    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    return HTMLResponse(
        "<!doctype html><html><head><title>Voice API</title></head>"
        "<body><h1>Voice API is running</h1>"
        "<p><a href='/health'>/health</a> &middot; <a href='/docs'>/docs</a></p>"
        "</body></html>"
    )


@app.get("/health")
async def health() -> dict[str, object]:
    """Return server status and Gemini configuration state."""
    return {
        "status": "ok",
        "gemini_configured": bool(GEMINI_API_KEY),
        "device_token_required": bool(DEVICE_TOKEN),
        "auth_mode": "vertexai" if USE_VERTEXAI else "ai_studio",
        "model": GEMINI_MODEL,
        "default_voice": DEFAULT_TTS_VOICE,
        "pcm_endpoint": True,
        "ffmpeg_available": bool(_ffmpeg_executable()),
        "pcm_format": {
            "sample_rate": ESP32_SAMPLE_RATE,
            "channels": ESP32_CHANNELS,
            "bits": ESP32_BITS,
        },
    }


@app.get("/voices")
async def list_voices(
    lang: str | None = Query(default=None, description="Optional locale prefix filter, e.g. 'en' or 'hi'."),
) -> dict[str, object]:
    """Return available edge-tts voices, optionally filtered by language prefix."""
    global _cached_voices
    if _cached_voices is None:
        raw_voices = await edge_tts.list_voices()
        _cached_voices = [
            {
                "name": v["ShortName"],
                "locale": v["Locale"],
                "gender": v["Gender"],
                "friendly_name": v["FriendlyName"],
            }
            for v in raw_voices
        ]

    voices = _cached_voices
    if lang:
        prefix = lang.strip().lower()
        voices = [v for v in voices if v["locale"].lower().startswith(prefix)]

    return {"count": len(voices), "voices": voices}


@app.post("/stt")
async def speech_to_text(
    file: UploadFile = File(..., description="Audio file (.wav, .mp3, .webm, .ogg, .m4a)."),
    language: str | None = Form(default=None, description="Optional language hint, e.g. 'English'."),
    prompt: str | None = Form(default=None, description="Optional extra instruction for transcription."),
) -> dict[str, str]:
    """Transcribe spoken audio to text using Gemini."""
    audio_bytes, mime_type = await _read_audio_upload(file)
    client = _get_genai_client()

    instruction_parts = [
        "Listen carefully to the attached audio and transcribe all spoken speech verbatim with proper punctuation.",
        "Return JSON with a single field 'transcript'.",
        "If there is no intelligible speech (only silence or background noise), set 'transcript' to an empty string \"\".",
    ]
    if language:
        instruction_parts.append(f"Expected spoken language: {language}.")
    if prompt:
        instruction_parts.append(f"Additional context: {prompt}")

    try:
        response, used_model = _generate_with_fallback(
            client=client,
            contents=[
                " ".join(instruction_parts),
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=STTSchema,
            ),
        )
        parsed = STTSchema.model_validate_json(response.text)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Speech-to-Text failed: {exc}") from exc

    transcript = parsed.transcript.strip()
    return {
        "text": transcript,
        "mime_type": mime_type,
        "bytes": str(len(audio_bytes)),
        "model": used_model,
    }


@app.post("/tts")
async def text_to_speech(payload: TTSRequest) -> Response:
    """Convert text to an MP3 audio stream using edge-tts."""
    mp3_bytes = await _synthesize_speech(
        text=payload.text,
        voice=payload.voice,
        rate=payload.rate,
        pitch=payload.pitch,
    )
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={"Content-Disposition": 'inline; filename="speech.mp3"'},
    )


@app.post("/voice-chat")
async def voice_chat(
    file: UploadFile = File(..., description="Spoken audio question or prompt."),
    voice: str = Form(default=DEFAULT_TTS_VOICE),
    system_prompt: str = Form(
        default="You are a helpful, concise voice assistant. Reply naturally in 1 to 3 short sentences without markdown."
    ),
) -> dict[str, str]:
    """Transcribe user speech, generate a Gemini response, and synthesize spoken audio."""
    metadata, mp3_bytes = await _run_voice_chat(
        file=file,
        voice=voice,
        system_prompt=system_prompt,
        auto_voice=False,
    )
    return {
        **metadata,
        "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
        "mime_type": "audio/mpeg",
    }


@app.post("/voice-chat-pcm")
async def voice_chat_pcm(
    file: UploadFile = File(..., description="Spoken audio question or prompt (16 kHz mono WAV from ESP32)."),
    voice: str | None = Form(
        default=None,
        description="Optional edge-tts voice. Omit to auto-select Tamil for Tamil replies, English otherwise.",
    ),
    system_prompt: str = Form(default=ROBOT_SYSTEM_PROMPT),
    sample_rate: int = Form(
        default=ESP32_SAMPLE_RATE,
        description="PCM sample rate: 16000, 24000, 44100 or 48000.",
    ),
    rate: str = Form(default="+0%", description="edge-tts speaking rate, e.g. '-5%'."),
    pitch: str = Form(default="+0Hz", description="edge-tts pitch adjustment."),
) -> Response:
    """Low-latency voice chat returning raw mono 16-bit PCM for the ESP32 DAC.

    Transcript and reply are returned in base64-encoded headers so they stay
    UTF-8 safe for Tamil text without forcing JSON parsing on the microcontroller.
    """
    if sample_rate not in (16000, 24000, 44100, 48000):
        raise HTTPException(
            status_code=400,
            detail="sample_rate must be one of 16000, 24000, 44100, 48000.",
        )

    metadata, mp3_bytes = await _run_voice_chat(
        file=file,
        voice=voice,
        system_prompt=system_prompt,
        auto_voice=True,
        rate=rate,
        pitch=pitch,
    )
    pcm_bytes = _mp3_to_pcm16(mp3_bytes, sample_rate)

    return Response(
        content=pcm_bytes,
        media_type="application/octet-stream",
        headers={
            "X-Transcript-B64": _b64_header(metadata["transcript"]),
            "X-Reply-B64": _b64_header(metadata["reply"]),
            "X-Model": metadata["model"],
            "X-Voice": metadata["voice"],
            "X-Sample-Rate": str(sample_rate),
            "X-Channels": str(ESP32_CHANNELS),
            "X-Bits": str(ESP32_BITS),
        },
    )
