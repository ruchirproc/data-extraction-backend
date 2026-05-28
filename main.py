import base64
import json
import uuid
import os
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import AzureOpenAI
import openpyxl
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# Load .env for local development (no-op in production)
load_dotenv()

# ─── Config (all values must come from environment variables) ─────────────────
ENDPOINT         = os.environ["AZURE_ENDPOINT"]
DEPLOYMENT       = os.environ["AZURE_DEPLOYMENT"]
SUBSCRIPTION_KEY = os.environ["AZURE_API_KEY"]
API_VERSION      = os.environ.get("AZURE_API_VERSION", "2024-12-01-preview")

# Excel lives one level up (same folder as patient_data_extraction.py)
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "..", "patient_database.xlsx")

# ─── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(title="Patient Data Extraction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Excel helpers ────────────────────────────────────────────────────────────
HEADERS = [
    "Image ID", "Processed At", "Image File",
    "Patient Name", "Address", "Phone",
    "ZIP", "Email", "DOB", "SSN",
    "Insurance ID", "Other PII",
    "Diagnosis", "Medications", "Doctor / Provider",
    "Facility", "Visit Date", "Other Clinical Info",
    "Full Raw Text",
]


def _style_header_row(ws):
    header_fill = PatternFill("solid", fgColor="1F4E79")
    for cell in ws[1]:
        cell.font      = Font(bold=True, color="FFFFFF")
        cell.fill      = header_fill
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[1].height = 30


def load_or_create_excel():
    if os.path.exists(EXCEL_PATH):
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Patient Database"
        ws.append(HEADERS)
        _style_header_row(ws)
        col_widths = [14, 20, 22, 22, 28, 18, 12, 24, 14, 16,
                      18, 22, 24, 24, 22, 22, 14, 24, 50]
        for i, w in enumerate(col_widths, start=1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        wb.save(EXCEL_PATH)
    return wb, ws


def save_to_excel(image_id: str, image_file: str, timestamp: str,
                  pii: dict, non_pii: dict, full_text: str):
    wb, ws = load_or_create_excel()

    def val(d, k):
        v = d.get(k)
        if not v or str(v).strip().lower() in ("null", "none", "n/a", "not found", ""):
            return "N/A"
        return str(v)

    row = [
        image_id, timestamp, image_file,
        val(pii, "patient_name"),
        val(pii, "address"),
        val(pii, "phone"),
        val(pii, "zip"),
        val(pii, "email"),
        val(pii, "dob"),
        val(pii, "ssn"),
        val(pii, "insurance_id"),
        val(pii, "other_pii"),
        val(non_pii, "diagnosis"),
        val(non_pii, "medications"),
        val(non_pii, "doctor"),
        val(non_pii, "facility"),
        val(non_pii, "visit_date"),
        val(non_pii, "other"),
        full_text,
    ]
    ws.append(row)
    wb.save(EXCEL_PATH)

# ─── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are a medical document OCR and PII extraction assistant.

Your tasks:
1. Extract ALL text from the image exactly as it appears.
2. Identify every field that could be used to identify or reach a patient.
3. Separate clinical / non-identifying data.

Return ONLY a valid JSON object — no markdown, no explanation — with this exact structure:

{
  "full_text": "<complete raw text from the image, newline-separated>",
  "pii_fields": {
    "patient_name":   "<full name or null>",
    "address":        "<street, city, state or null>",
    "phone":          "<phone number or null>",
    "zip":            "<zip / postal code or null>",
    "email":          "<email address or null>",
    "dob":            "<date of birth or null>",
    "ssn":            "<social security number or null>",
    "insurance_id":   "<member / insurance ID or null>",
    "other_pii":      "<any other identifying info (MRN, patient ID, etc.) or null>"
  },
  "non_pii_data": {
    "diagnosis":   "<diagnosis / ICD codes or null>",
    "medications": "<medications / prescriptions or null>",
    "doctor":      "<doctor or provider name or null>",
    "facility":    "<hospital / clinic name or null>",
    "visit_date":  "<appointment or visit date or null>",
    "other":       "<any other clinical detail or null>"
  }
}
"""

# ─── Azure OpenAI call ────────────────────────────────────────────────────────
def call_azure_ocr(image_bytes: bytes, mime: str) -> dict:
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    client = AzureOpenAI(
        api_version=API_VERSION,
        azure_endpoint=ENDPOINT,
        api_key=SUBSCRIPTION_KEY,
    )

    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url":    f"data:{mime};base64,{image_b64}",
                            "detail": "high",
                        },
                    },
                    {
                        "type": "text",
                        "text": "Extract all text and identify every PII field. Return JSON only.",
                    },
                ],
            },
        ],
        max_completion_tokens=16384,
        response_format={"type": "json_object"},
    )

    return json.loads(response.choices[0].message.content)

# ─── API route ────────────────────────────────────────────────────────────────
@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    # Validate file type
    allowed = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    content_type = file.content_type or ""
    if content_type not in allowed:
        ext = (file.filename or "").rsplit(".", 1)[-1].lower()
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "png": "image/png", "gif": "image/gif", "webp": "image/webp"}
        content_type = mime_map.get(ext, "image/png")

    image_bytes = await file.read()

    try:
        extracted = call_azure_ocr(image_bytes, content_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Azure OpenAI error: {str(e)}")

    image_id  = f"IMG-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filename  = file.filename or "unknown"

    pii      = extracted.get("pii_fields", {})
    non_pii  = extracted.get("non_pii_data", {})
    full_text = extracted.get("full_text", "")

    try:
        save_to_excel(image_id, filename, timestamp, pii, non_pii, full_text)
    except Exception as e:
        # Don't fail the request just because Excel write failed
        print(f"[WARN] Excel save failed: {e}")

    return {
        "image_id":    image_id,
        "processed_at": timestamp,
        "image_file":  filename,
        "full_text":   full_text,
        "pii_fields":  pii,
        "non_pii_data": non_pii,
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}
