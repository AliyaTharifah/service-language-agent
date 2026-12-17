import os
import re
import torch
import torch.nn.functional as F
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification

_HERE = Path(__file__).parent.resolve()
load_dotenv(_HERE / ".env")

MODEL_REPO = os.getenv("MODEL_REPO", str(_HERE.parent / "saved_indobert_politeness"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

ID2LABEL = {0: "Kurang Santun", 1: "Santun"}

app_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(MODEL_REPO)
    if not model_path.is_absolute():
        model_path = (_HERE / model_path).resolve()

    if model_path.exists():
        source = str(model_path)
    else:
        source = MODEL_REPO

    try:
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source)
        model.eval()
        app_state["tokenizer"] = tokenizer
        app_state["model"] = model
        app_state["model_loaded"] = True
    except Exception as exc:
        app_state["model_loaded"] = False
        app_state["model_error"] = str(exc)

    yield

    app_state.clear()


app = FastAPI(title="Service Communication Language Agent", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")

def classify_politeness(text: str) -> dict:
    if not app_state.get("model_loaded"):
        raise HTTPException(
            status_code=503,
            detail=f"Model belum berhasil dimuat: {app_state.get('model_error', 'alasan tidak diketahui')}",
        )

    tokenizer = app_state["tokenizer"]
    model = app_state["model"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = F.softmax(logits, dim=-1).squeeze()
    prob_kurang = probs[0].item()
    prob_santun = probs[1].item()

    pred_id = int(torch.argmax(probs).item())
    label = ID2LABEL[pred_id]
    confidence = probs[pred_id].item()

    return {
        "label": label,
        "confidence": confidence,
        "prob_santun": prob_santun,
        "prob_kurang_santun": prob_kurang,
    }

def rewrite_to_polite(text: str, feedback: str = "") -> dict:
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY belum diatur. Tambahkan ke file .env atau variabel lingkungan Spaces.",
        )

    try:
        from google import genai 
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="Paket google-genai belum terinstal. Jalankan: pip install google-genai",
        )

    feedback_note = ""
    if feedback:
        feedback_note = f"\n\nCatatan dari evaluasi sebelumnya (gunakan untuk perbaikan lebih lanjut): {feedback}"

    prompt = (
        "Kamu adalah asisten penyunting pesan layanan kampus berbahasa Indonesia.\n"
        "Tugasmu: identifikasi masalah nada pada kalimat berikut, lalu tulis ulang agar santun, jelas, dan formal "
        "tanpa mengubah inti informasinya.\n\n"
        f"Kalimat:\n{text}"
        f"{feedback_note}\n\n"
        "Format output WAJIB persis seperti ini (tanpa tanda kutip, tanpa tambahan teks lain):\n"
        "ANALISIS: <1 kalimat singkat tentang masalah nada>\n"
        "PERBAIKAN: <1-2 kalimat hasil perbaikan yang santun>"
    )

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    raw = response.text.strip()

    analisis = ""
    perbaikan = ""

    for line in raw.splitlines():
        if line.startswith("ANALISIS:"):
            analisis = line[len("ANALISIS:"):].strip()
        elif line.startswith("PERBAIKAN:"):
            perbaikan = line[len("PERBAIKAN:"):].strip()

    if not perbaikan:
        perbaikan = raw

    return {"analysis": analisis, "revised_text": perbaikan}

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


class CheckRequest(BaseModel):
    text: str
    threshold: float = 0.85
    max_retries: int = 3


@app.post("/api/check")
async def check_politeness(payload: CheckRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Teks tidak boleh kosong.")

    threshold = max(0.0, min(1.0, payload.threshold))
    max_retries = max(1, min(10, payload.max_retries))

    # Evaluasi awal
    try:
        initial_result = classify_politeness(text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal mengevaluasi teks: {exc}")

    initial = {
        "text": text,
        "label": initial_result["label"],
        "confidence": round(initial_result["confidence"] * 100, 1),
        "prob_santun": round(initial_result["prob_santun"] * 100, 1),
        "prob_kurang_santun": round(initial_result["prob_kurang_santun"] * 100, 1),
    }

    if initial_result["label"] == "Santun" and initial_result["confidence"] >= threshold:
        return {
            "status": "APPROVED",
            "initial": initial,
            "final_text": text,
            "analysis": "",
            "iterations": [],
        }

    # Loop perbaikan
    iterations = []
    current_text = text
    feedback = ""
    final_analysis = ""
    status = "MAX_RETRIES_REACHED"

    for attempt in range(1, max_retries + 1):
        try:
            rewrite_result = rewrite_to_polite(current_text, feedback)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal menghubungi Gemini: {exc}")

        candidate = rewrite_result["revised_text"]
        final_analysis = rewrite_result["analysis"]

        try:
            eval_result = classify_politeness(candidate)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal mengevaluasi kandidat: {exc}")

        iteration_log = {
            "attempt": attempt,
            "candidate": candidate,
            "label": eval_result["label"],
            "confidence": round(eval_result["confidence"] * 100, 1),
            "prob_santun": round(eval_result["prob_santun"] * 100, 1),
            "prob_kurang_santun": round(eval_result["prob_kurang_santun"] * 100, 1),
            "analysis": final_analysis,
        }
        iterations.append(iteration_log)

        if eval_result["label"] == "Santun" and eval_result["confidence"] >= threshold:
            status = "REVISED_AND_VALIDATED"
            current_text = candidate
            break

        feedback = (
            f"Percobaan {attempt}: kandidat masih diklasifikasikan '{eval_result['label']}' "
            f"dengan kepercayaan {round(eval_result['confidence'] * 100, 1)}% "
            f"(butuh minimal {round(threshold * 100, 1)}%). Tingkatkan kesantunan lebih lanjut."
        )
        current_text = candidate

    return {
        "status": status,
        "initial": initial,
        "final_text": current_text,
        "analysis": final_analysis,
        "iterations": iterations,
    }
