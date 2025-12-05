from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client with API key from .env
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

# Pydantic model for input
class CaseInput(BaseModel):
    text: str

@app.post("/classify")
def classify_case(input: CaseInput):
    prompt = f"""
    Classify this customer message into a structured JSON.
    Return ONLY valid JSON.

    Fields:
    - category: (Billing, Technical, Account, Claim, Payment)
    - priority: (High, Medium, Low)
    - recommended_route: queue name

    Message: {input.text}
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

