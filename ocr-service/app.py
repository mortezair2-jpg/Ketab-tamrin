from __future__ import annotations

import base64
import io
import os
import re
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

MAX_IMAGE_BYTES = 7 * 1024 * 1024
MODEL_CACHE = Path(os.environ.get("OCR_MODEL_CACHE", "/opt/ocr-models"))
BINA_REPO = "Reza2kn/Bina-0.2-RizehPizeh"
BINA_ACCEPT_SCORE = float(os.environ.get("BINA_ACCEPT_SCORE", "0.80"))
ALLOWED_ORIGINS = [
    "https://hamrah-farsi-ali.pages.dev",
    "https://*.hamrah-farsi-ali.pages.dev",
]

app = FastAPI(title="Hamrah Farsi Hybrid OCR", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://hamrah-farsi-ali.pages.dev"],
    allow_origin_regex=r"https://[a-z0-9-]+\.hamrah-farsi-ali\.pages\.dev",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_models: dict[str, Any] | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


class OCRRequest(BaseModel):
    image: str = Field(min_length=32)
    page: int | None = Field(default=None, ge=1, le=120)


def decode_data_url(value: str) -> Image.Image:
    match = re.fullmatch(r"data:image/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\r\n]+)", value)
    if not match:
        raise ValueError("فرمت تصویر ارسالی معتبر نیست.")
    raw = base64.b64decode(re.sub(r"\s+", "", match.group(1)), validate=True)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("حجم تصویر خالی یا بیش از ۷ مگابایت است.")
    image = Image.open(io.BytesIO(raw))
    image = ImageOps.exif_transpose(image)
    if image.width < 80 or image.height < 80 or image.width * image.height > 20_000_000:
        raise ValueError("ابعاد تصویر خارج از محدوده مجاز است.")
    return image.convert("RGB")


def normalize_for_compare(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("ي", "ی").replace("ك", "ک").replace("\u0640", "")
    value = re.sub(r"[\u064B-\u065F\u0670]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def load_ocr_models() -> dict[str, Any]:
    global _models
    if _models is not None:
        return _models
    with _model_lock:
        if _models is not None:
            return _models

        from huggingface_hub import snapshot_download
        from ketab_ocr.book.convert import load_models
        from ketab_ocr.book.layout.analyze import analyze_page

        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        bina_dir = MODEL_CACHE / "bina-0.2-rizehpizeh"
        if not (bina_dir / "inference").exists():
            snapshot_download(
                repo_id=BINA_REPO,
                local_dir=str(bina_dir),
                allow_patterns=[
                    "inference/**",
                    "bina_text_recognition.py",
                    "config.yml",
                    "persian_arabic_bina02_dict.txt",
                    "LICENSE",
                    "MODEL_PROVENANCE.json",
                ],
            )
        sys.path.insert(0, str(bina_dir))
        from bina_text_recognition import BinaTextRecognition

        # Ketab supplies printed-Persian recognition, line detection and page layout/order.
        ketab = load_models(english=False, threads=2)
        # Bina is the handwriting-capable line recognizer; its published input is a tight horizontal line crop.
        bina = BinaTextRecognition(str(bina_dir / "inference"), device="cpu")
        _models = {"ketab": ketab, "bina": bina, "analyze_page": analyze_page}
    return _models


def _bina_read(model: Any, crop: Image.Image) -> tuple[str, float]:
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        crop.save(tmp.name, format="PNG")
        results = list(model.predict(tmp.name))
    if not results:
        return "", 0.0
    first = results[0]
    if isinstance(first, dict):
        return str(first.get("text", "")).strip(), float(first.get("score", 0.0) or 0.0)
    return str(getattr(first, "text", "")).strip(), float(getattr(first, "score", 0.0) or 0.0)


def recognize_page(image: Image.Image, page_number: int | None = None) -> dict[str, Any]:
    models = load_ocr_models()
    with _inference_lock:
        analyzed = models["analyze_page"](models["ketab"], f"page-{page_number or 'upload'}", image)
        page = analyzed.page
        output_lines: list[dict[str, Any]] = []
        assembled: list[str] = []
        for line_index in page.order:
            line = page.lines[line_index]
            x0, y0, x1, y1 = [int(v) for v in line.box]
            pad_x = max(2, round((x1 - x0) * 0.015))
            pad_y = max(2, round((y1 - y0) * 0.12))
            crop = image.crop((
                max(0, x0 - pad_x), max(0, y0 - pad_y),
                min(image.width, x1 + pad_x), min(image.height, y1 + pad_y),
            ))
            try:
                bina_text, bina_score = _bina_read(models["bina"], crop)
            except Exception:
                bina_text, bina_score = "", 0.0

            ketab_text = str(line.text or "").strip()
            same = normalize_for_compare(ketab_text) == normalize_for_compare(bina_text)
            # Do not silently trust either model when they disagree and Bina is below its configurable
            # acceptance threshold. Keep both candidates in the response for review.
            use_bina = bool(bina_text and (same or bina_score >= BINA_ACCEPT_SCORE))
            chosen = bina_text if use_bina else ketab_text
            needs_review = bool(not bina_text or not ketab_text or (not same and bina_score < BINA_ACCEPT_SCORE))
            if line.start and assembled:
                assembled.append("")
            assembled.append(chosen)
            output_lines.append({
                "box": [x0, y0, x1, y1],
                "role": str(line.role),
                "start": bool(line.start),
                "text": chosen,
                "ketab_text": ketab_text,
                "bina_text": bina_text,
                "bina_score": round(bina_score, 4),
                "selected_engine": "bina" if use_bina else "ketab",
                "needs_review": needs_review,
            })

        text = "\n".join(assembled).strip()
        return {
            "text": text,
            "model": "Ketab-OCR-v10 + Bina-0.2-RizehPizeh",
            "page": page_number,
            "reading_order": "right-to-left-regions",
            "line_count": len(output_lines),
            "needs_review": any(item["needs_review"] for item in output_lines) or not output_lines,
            "lines": output_lines,
        }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "hamrah-farsi-hybrid-ocr",
        "models_loaded": _models is not None,
        "printed_engine": "Ketab OCR v10 (ONNX)",
        "handwriting_engine": "Bina 0.2 RizehPizeh (PaddlePaddle)",
    }


@app.post("/v1/ocr")
async def ocr(request: OCRRequest) -> dict[str, Any]:
    try:
        image = decode_data_url(request.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return await run_in_threadpool(recognize_page, image, request.page)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"موتور OCR آماده یا قابل اجرا نیست: {exc}") from exc
