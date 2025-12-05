# Case Triage AI

A lightweight GenAI microservice for customer case triage and document-based Q&A, built with FastAPI, OpenAI, and Chroma vector store.

## 🚀 Architecture Overview

Your app exposes **two main endpoints**:

1️⃣ **Case Classification**
- Endpoint: `/classify`
- Input: customer message
- Output:
```json
{
  "category": "Billing",
  "priority": "Medium",
  "recommended_route": "FinanceQueue"
}

2️⃣ RAG  Q&
A
Endpoint: /ask
- Upload 2–3 PDFs, index them with Chroma, and answer questions grounded in the documents.
- Customer → FastAPI → OpenAI (LLM) → Chroma Vector Store → Answer


🛠️ Project Structure

case-triage-ai/
│── app.py           # Case classification API
│── rag.py           # RAG Q&A API
│── load_docs.py     # PDF loader for Chroma
│── requirements.txt
│── data/            # Sample PDFs
│── chroma_db/       # Vector database (ignored in git)

📦 Setup Instructions

1. Create & activate environment

conda create -n ai_m5_main python=3.11 -y
conda activate ai_m5_main

2. Install dependencies

pip install -r requirements.txt

3. Add your OpenAI API key in .env

OPENAI_API_KEY=sk-xxxx

4. OPENAI_API_KEY=sk-xxxx
python load_docs.py

5. Run APIs

- Classification:
uvicorn app:app --reload

- RAG
uvicorn rag:app --reload --port 8001

🧪 Sample Requests

Case Classification

curl -X POST "http://localhost:8000/classify" \
     -H "Content-Type: application/json" \
     -d '{"text": "I was charged twice for my premium plan. Please fix this."}'

RAG Query

curl -X POST "http://localhost:8001/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "What is the refund policy?"}'

Expected Output

{
  "answer": "All invoices are emailed to the registered account contact. Payments are due within 30 days..."
}


