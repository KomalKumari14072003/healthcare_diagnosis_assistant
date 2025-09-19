import json
import os
import re
import tempfile
import pdfplumber
import docx
import pytesseract
from PIL import Image
import requests

from firebase_functions import https_fn
from firebase_functions.options import set_global_options
from firebase_admin import initialize_app

# -------- Firebase Init --------
set_global_options(max_instances=10)
initialize_app()

# Gemini API setup (load from environment for security)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)


# -------- Build Gemini Prompt --------
def build_healthcare_prompt(extracted_text: str):
    prompt_text = (
        "You are the 'Healthcare Diagnosis Assistant', an advanced medical AI system designed to assist with:\n"
        "- Symptom analysis\n"
        "- Drug interaction checking\n"
        "- Treatment recommendations\n"
        "- Medical research integration\n\n"
        "Your key use cases include:\n"
        "- Diagnosis support\n"
        "- Treatment planning\n"
        "- Medical research\n"
        "- Patient monitoring\n\n"
        "Instructions:\n"
        "Analyze the input text thoroughly and generate a comprehensive, evidence-based medical analysis. "
        "Your output must be **strictly valid JSON** only. No markdown, no explanations outside JSON.\n\n"
        "The output format must strictly be:\n"
        "{\n"
        '  "analysis": "<Provide a DETAILED and EVIDENCE-BASED analysis.>",\n'
        '  "recommendations": [ "At least 3 to 5 actionable recommendations." ],\n'
        '  "urgency_level": "low | moderate | high | critical"\n'
        "}\n\n"
        "Guidelines:\n"
        "- Always use up-to-date clinical standards and evidence.\n"
        "- Be concise but comprehensive.\n"
        "- Mark urgency as \"critical\" if there are red-flag symptoms.\n"
        "- Always recommend follow-up with a licensed healthcare provider.\n\n"
        f"Patient Input:\n{extracted_text}"
    )

    return {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt_text}],
            }
        ]
    }


# -------- Call Gemini API --------
def query_gemini(prompt: str):
    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY environment variable")

    headers = {"Content-Type": "application/json"}
    url = f"{GEMINI_API_URL}?key={GEMINI_API_KEY}"
    payload = build_healthcare_prompt(prompt)

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise ValueError("Unexpected response format from Gemini API")


# -------- File Extractors --------
def extract_text_from_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs]).strip()


def extract_text_from_image(file_path):
    image = Image.open(file_path)
    return pytesseract.image_to_string(image).strip()


# -------- Cloud Function --------
@https_fn.on_request()
def healthcare_assistant(req: https_fn.Request) -> https_fn.Response:
    try:
        extracted_text = ""

        # ----- 1. Handle File Upload -----
        if req.files:
            file = next(iter(req.files.values()))
            suffix = os.path.splitext(file.filename)[1].lower()

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                file.save(tmp.name)
                temp_path = tmp.name

            try:
                if suffix == ".pdf":
                    extracted_text = extract_text_from_pdf(temp_path)
                elif suffix == ".docx":
                    extracted_text = extract_text_from_docx(temp_path)
                elif suffix in [".png", ".jpg", ".jpeg"]:
                    extracted_text = extract_text_from_image(temp_path)
                elif suffix in [".txt", ".log"]:
                    with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                        extracted_text = f.read()
                else:
                    return https_fn.Response(
                        json.dumps({"error": "Unsupported file format"}),
                        status=400,
                        content_type="application/json",
                    )
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        # ----- 2. Handle JSON Input -----
        if not extracted_text and req.is_json:
            data = req.get_json(silent=True)
            if data and "text" in data:
                extracted_text = data["text"]

        # ----- 3. Handle Plain Text -----
        if not extracted_text:
            raw_text = req.data.decode("utf-8").strip()
            if raw_text:
                extracted_text = raw_text

        # ----- 4. Validate -----
        if not extracted_text:
            return https_fn.Response(
                json.dumps({"error": "No input provided"}),
                status=400,
                content_type="application/json",
            )

        extracted_text = extracted_text[:10000]

        # ----- 5. Call Gemini API -----
        ai_response = query_gemini(extracted_text)

        # Cleanup JSON fences
        clean_response = re.sub(r"```json|```", "", ai_response).strip()
        json_result = json.loads(clean_response)

        return https_fn.Response(
            json.dumps(json_result), status=200, content_type="application/json"
        )

    except json.JSONDecodeError:
        return https_fn.Response(
            json.dumps({"error": "Invalid JSON received from API"}),
            status=500,
            content_type="application/json",
        )
    except Exception as e:
        return https_fn.Response(
            json.dumps({"error": str(e)}),
            status=500,
            content_type="application/json",
        )
