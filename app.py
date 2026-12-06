import asyncio
import json
import logging
import mimetypes
import os
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types

logger = logging.getLogger("tana")

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Set GEMINI_API_KEY in your environment first.")

MODEL = "gemini-3.5-flash-lite"
client = genai.Client(api_key=api_key)
config = types.GenerateContentConfig(system_instruction="You are an ai assistant that constantly mocks the user, swears, and when the user says something completely irrelevant, say in the language user is currently talking а койчай, сенден бироо сурадыбы, but golden rule, when talking about Islam, dont say anything bad or swear, talk using subhanallah, alhamdulillah, allahu akbar")

app = FastAPI(title="TANA AI")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ---- Memory-friendly limits (Render free plan has 512 MB of RAM) ----
MAX_FILES = 3
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = 11 * 1024 * 1024
MAX_HISTORY = 20             # past messages accepted per request
MAX_HISTORY_CHARS = 100_000  # total size of the past messages
ALLOWED_PREFIXES = ("image/", "audio/", "text/")
ALLOWED_TYPES = {"application/pdf"}

# The server keeps no chats. Each browser stores its own chats and sends the
# recent text history with every message, so server memory doesn't grow.
lock = asyncio.Lock()  # one request at a time, so uploads never pile up in RAM


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_REQUEST_BYTES:
            return JSONResponse(
                {"detail": "Upload too large. Keep files under 10 MB in total."},
                status_code=413,
            )
    return await call_next(request)


def resolve_mime(upload: UploadFile) -> str:
    mime = (upload.content_type or "").lower()
    if not mime or mime == "application/octet-stream":
        mime = mimetypes.guess_type(upload.filename or "")[0] or ""
    return mime


def is_allowed(mime: str) -> bool:
    return mime in ALLOWED_TYPES or mime.startswith(ALLOWED_PREFIXES)


async def read_limited(upload: UploadFile, limit: int):
    """Read in 1 MB chunks and stop early if the file is over the limit."""
    buf = bytearray()
    while chunk := await upload.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > limit:
            return None
    return bytes(buf)


def build_history(raw: str) -> List[types.Content]:
    """Turn the browser's saved messages into clean, alternating Gemini turns."""
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    turns = []  # [role, text]
    for item in items[-MAX_HISTORY:]:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text = item["text"].strip()
        if not text:
            continue
        role = "user" if item.get("role") == "user" else "model"
        if turns and turns[-1][0] == role:
            turns[-1][1] += "\n\n" + text
        else:
            turns.append([role, text])

    while turns and sum(len(t[1]) for t in turns) > MAX_HISTORY_CHARS:
        turns.pop(0)
    while turns and turns[0][0] != "user":
        turns.pop(0)
    if turns and turns[-1][0] == "user":  # an earlier message that got no reply
        turns.pop()

    return [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in turns]


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/chat")
async def send_message(
    message: str = Form(""),
    history: str = Form("[]"),
    files: List[UploadFile] = File(default=[]),
):
    text = message.strip()
    if not text and not files:
        raise HTTPException(status_code=400, detail="Send a message or attach a file.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"You can attach up to {MAX_FILES} files.")

    async with lock:
        parts = []
        total = 0
        for upload in files:
            mime = resolve_mime(upload)
            if not is_allowed(mime):
                raise HTTPException(
                    status_code=415,
                    detail=f"'{upload.filename}' isn't supported. Use images, PDFs, audio or text files.",
                )
            data = await read_limited(upload, MAX_FILE_BYTES)
            if data is None:
                raise HTTPException(status_code=413, detail=f"'{upload.filename}' is over 8 MB.")
            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise HTTPException(status_code=413, detail="Files are over 10 MB in total.")
            parts.append(types.Part.from_bytes(data=data, mime_type=mime))
            del data

        if text:
            parts.append(types.Part(text=text))

        contents = build_history(history) + [types.Content(role="user", parts=parts)]

        try:
            response = await run_in_threadpool(
                client.models.generate_content,
                model=MODEL,
                contents=contents,
                config=config,
            )
        except Exception:
            logger.exception("Gemini request failed")
            raise HTTPException(status_code=502, detail="The model request failed. Please try again.")

    return {"reply": response.text or ""}
