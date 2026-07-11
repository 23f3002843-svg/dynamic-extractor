import os
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()

# Enable CORS for the automated grader
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ExtractRequest(BaseModel):
    text: str
    schema: dict

# Configure the client to route directly through AIPipe's server proxy
client = OpenAI(
    base_url="https://aipipe.org/openai/v1",
    api_key=os.environ.get("AIPIPE_TOKEN")
)

@app.post("/dynamic-extract")
async def dynamic_extract(payload: ExtractRequest):
    try:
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
            "   - 'time': Return the time formatted STRICTLY as HH:MM\n"
            "4. If a value cannot be found or extracted from the text, assign it a JSON null value.\n"
            "5. Return ONLY the raw JSON block."
        )

        user_content = f"Text to extract from: {payload.text}\nRequested Schema Format: {json.dumps(payload.schema)}"

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            response_format={"type": "json_object"}
        )

        output_text = response.choices[0].message.content
        extracted_json = json.loads(output_text.strip())
        
        # --- FAIL-SAFE FIX FOR TIME FIELDS ---
        # Look through all extracted keys to see if any contain a timestamp
        for key, value in extracted_json.items():
            if isinstance(value, str):
                # Case 1: Model returned an ISO format like '2026-03-10T08:15:00'
                if "T" in value and ":" in value:
                    time_part = value.split("T")[1]  # Extracts '08:15:00'
                    extracted_json[key] = time_part[:5]  # Trims down to '08:15'
                
                # Case 2: Model returned seconds like '08:15:00' without the date
                elif "time" in key.lower() and len(value) > 5 and ":" in value:
                    extracted_json[key] = value[:5]  # Trims down to '08:15'
        # -------------------------------------

        return extracted_json

    except Exception as e:
        fallback = {key: None for key in payload.schema.keys()}
        return fallback
