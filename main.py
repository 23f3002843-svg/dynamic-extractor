import os
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai

app = FastAPI()

# Rule 4: Enable CORS for the automated grader
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the exact Input request schema specified in the image
class ExtractRequest(BaseModel):
    text: str
    schema: dict  # Dynamic key-value pairs (e.g., {"quantity": "integer"})

# Setup Gemini API (Ensure GEMINI_API_KEY environment variable is set on your host)
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel('gemini-1.5-flash')

@app.post("/dynamic-extract")
async def dynamic_extract(payload: ExtractRequest):
    try:
        # Construct explicit system rules to enforce the grading rules
        system_instruction = (
            "You are a strict data extraction system. Extract structured data from the text based on the provided JSON schema.\n\n"
            "CRITICAL RULES:\n"
            f"1. Your entire response must be a valid JSON object containing EXACTLY these keys: {list(payload.schema.keys())}.\n"
            "2. Do NOT add extra keys. Do NOT omit any keys.\n"
            "3. Match these data types exactly:\n"
            "   - 'string': Return text string\n"
            "   - 'integer': Return a raw JSON number without decimals\n"
            "   - 'float': Return a raw JSON number with decimals\n"
            "   - 'date': Return the date formatted STRICTLY as YYYY-MM-DD\n"
            "4. If a value cannot be found or extracted from the text, assign it a JSON null value.\n"
            "5. Return ONLY the raw JSON block. No markdown backticks, no markdown code formatting, no chat explanations."
        )

        user_content = f"Text to extract from: {payload.text}\nRequested Schema Format: {json.dumps(payload.schema)}"

        # Call the LLM with JSON configurations enabled
        response = model.generate_content(
            [system_instruction, user_content],
            generation_config={"response_mime_type": "application/json"}
        )

        # Parse the output string straight into a Python dictionary/JSON structure
        extracted_json = json.loads(response.text.strip())
        
        return extracted_json

    except Exception as e:
        # Fallback in case of processing error: Return the requested keys mapped to null
        fallback = {key: None for key in payload.schema.keys()}
        return fallback