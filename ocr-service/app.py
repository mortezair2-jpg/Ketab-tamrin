from __future__ import annotations

import base64
import io
import os
import re
import numpy as np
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
        from ketab_ocr.book.layout.analyze import structure
        from ketab_ocr.book.lines.detect import detect
        from ketab_ocr.book.geometry import iou
        from paddleocr import TextDetection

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

        # Ketab supplies printed-line recognition and semantic page-layout regions.
        ketab = load_models(english=False, threads=2)
        # PP-OCRv6 medium detector is trained for printed and handwritten text localization.
        page_detector = TextDetection(model_name="PP-OCRv6_medium_det", device="cpu")
        # Bina is the Persian printed/handwritten line recognizer.
        bina = BinaTextRecognition(str(bina_dir / "inference"), device="cpu")
        _models = {
            "ketab": ketab,
            "bina": bina,
            "page_detector": page_detector,
            "detect": detect,
            "structure": structure,
            "iou": iou,
        }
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


def _handwriting_boxes(detector: Any, image: Image.Image) -> list[tuple[tuple[float, float, float, float], float]]:
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name, format="PNG")
        results = list(detector.predict(input=tmp.name, batch_size=1))
    found: list[tuple[tuple[float, float, float, float], float]] = []
    if not results:
        return found
    result = results[0]
    try:
        polygons = result["dt_polys"]
        scores = result.get("dt_scores", [])
    except Exception:
        return found
    for index, polygon in enumerate(polygons):
        try:
            points = [[float(p[0]), float(p[1])] for p in polygon]
            if len(points) < 4:
                continue
            box = (
                max(0.0, min(p[0] for p in points)),
                max(0.0, min(p[1] for p in points)),
                min(float(image.width), max(p[0] for p in points)),
                min(float(image.height), max(p[1] for p in points)),
            )
            score = float(scores[index]) if len(scores) > index else 1.0
            if box[2] - box[0] >= 3 and box[3] - box[1] >= 3:
                found.append((box, score))
        except (TypeError, ValueError, IndexError):
            continue
    return found


def _reasonable_persian(text: str) -> bool:
    letters = re.findall(r"[\w]", text or "", flags=re.UNICODE)
    persian = re.findall(r"[\u0600-\u06FF]", text or "")
    return len(persian) >= 2 and len(persian) / max(1, len(letters)) >= 0.55


def recognize_page(image: Image.Image, page_number: int | None = None) -> dict[str, Any]:
    models = load_ocr_models()
    with _inference_lock:
        gray_image = image.convert("L")
        gray = np.asarray(gray_image)
        # Ketab finds printed lines and page regions; PP-OCRv6 adds line boxes that may be handwritten.
        base = models["detect"](models["ketab"], gray_image)
        boxes = list(base.boxes)
        ketab_texts = list(base.texts)
        detector_scores = [0.0] * len(boxes)

        for candidate_box, candidate_score in _handwriting_boxes(models["page_detector"], image):
            overlaps = [(models["iou"](candidate_box, existing), idx) for idx, existing in enumerate(boxes)]
            best_overlap, best_index = max(overlaps, default=(0.0, -1))
            if best_overlap >= 0.25:
                detector_scores[best_index] = max(detector_scores[best_index], candidate_score)
            else:
                boxes.append(candidate_box)
                ketab_texts.append("")
                detector_scores.append(candidate_score)

        bina_reads: list[tuple[str, float]] = []
        for box in boxes:
            x0, y0, x1, y1 = [int(v) for v in box]
            pad_x = max(2, round((x1 - x0) * 0.015))
            pad_y = max(2, round((y1 - y0) * 0.12))
            crop = image.crop((
                max(0, x0 - pad_x), max(0, y0 - pad_y),
                min(image.width, x1 + pad_x), min(image.height, y1 + pad_y),
            ))
            try:
                bina_reads.append(_bina_read(models["bina"], crop))
            except Exception:
                bina_reads.append(("", 0.0))

        # Feed the best available text hints into Ketab's region-aware reading-order rules.
        ordering_texts = [
            ketab_texts[i] if ketab_texts[i] else bina_reads[i][0]
            for i in range(len(boxes))
        ]
        layout = models["structure"](
            boxes, ordering_texts, base.regions, gray, models["ketab"].couplets
        )

        output_lines: list[dict[str, Any]] = []
        assembled: list[str] = []
        for line_index in layout.order:
            ketab_text = str(ketab_texts[line_index] or "").strip()
            bina_text, bina_score = bina_reads[line_index]
            bina_text = str(bina_text or "").strip()
            same = normalize_for_compare(ketab_text) == normalize_for_compare(bina_text)

            # Prefer Bina when it is the only recognizer with a result or when its line score
            # clears the configurable threshold. Keep disagreements visible instead of hiding them.
            use_bina = bool(bina_text and (not ketab_text or same or bina_score >= BINA_ACCEPT_SCORE))
            chosen = bina_text if use_bina else ketab_text
            needs_review = bool(
                not chosen
                or (not bina_text and not _reasonable_persian(ketab_text))
                or (ketab_text and bina_text and not same and bina_score < BINA_ACCEPT_SCORE)
            )
            if line_index in layout.starts and assembled:
                assembled.append("")
            assembled.append(chosen)
            x0, y0, x1, y1 = [int(v) for v in boxes[line_index]]
            output_lines.append({
                "box": [x0, y0, x1, y1],
                "role": str(layout.roles[line_index]),
                "start": line_index in layout.starts,
                "text": chosen,
                "ketab_text": ketab_text,
                "bina_text": bina_text,
                "bina_score": round(bina_score, 4),
                "detector_score": round(detector_scores[line_index], 4),
                "selected_engine": "bina" if use_bina else "ketab",
                "needs_review": needs_review,
            })

        text = "\n".join(assembled).strip()
        return {
            "text": text,
            "model": "Ketab-OCR-v10 + PP-OCRv6 detector + Bina-0.2-RizehPizeh",
            "page": page_number,
            "reading_order": "Ketab-layout-regions-right-to-left",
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
