
# Case Triage AI

A lightweight GenAI microservice for **customer case triage** and **document-based Q&A**, built with **FastAPI**, **OpenAI**, and **Chroma vector store**.

---

## 🚀 Architecture Overview

Your app exposes **two main endpoints**:

### 1️⃣ Case Classification (`/classify`)
- **Input:** Customer message
- **Output:**
```json
{
  "category": "Billing",
  "priority": "Medium",
  "recommended_route": "FinanceQueue"
}
```

### 2️⃣ RAG Q&A (`/ask`)
- Upload 2–3 PDFs, index them with Chroma, and answer questions grounded in the documents.
- Flow:  
`Customer → FastAPI → OpenAI LLM → Chroma Vector Store → Answer`

```
     +---------+         +-----------+       +------------+
     | Customer|  --->   | FastAPI   | --->  | OpenAI LLM |
     +---------+         +-----------+       +------------+
                                |
                                v
                          +-------------+
                          | Chroma DB   |
                          +-------------+
```

---

## 🛠️ Project Structure

```
case-triage-ai/
│── app.py           # Case classification API
│── rag.py           # RAG Q&A API
│── load_docs.py     # PDF loader for Chroma
│── requirements.txt
│── data/            # Sample PDFs
│── chroma_db/       # Vector database (ignored in git)
│── .gitignore       # Ignored caches, secrets, large files
│── README.md
```

---

## 📦 Setup Instructions

1. **Create & activate environment**
```bash
conda create -n ai_m5_main python=3.11 -y
conda activate ai_m5_main
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Add your OpenAI API key in `.env`**
```bash
OPENAI_API_KEY=sk-xxxx
```

4. **Load documents into Chroma**
```bash
python load_docs.py
```

5. **Run APIs**
- **Case Classification:**
```bash
uvicorn app:app --reload
```
- **RAG Q&A:**
```bash
uvicorn rag:app --reload --port 8001
```

---

## 🧪 Sample Requests

### Case Classification
```bash
curl -X POST "http://localhost:8000/classify"      -H "Content-Type: application/json"      -d '{"text": "I was charged twice for my premium plan. Please fix this."}'
```

### RAG Query
```bash
curl -X POST "http://localhost:8001/ask"      -H "Content-Type: application/json"      -d '{"query": "What is the refund policy?"}'
```

**Expected Output**
```json
{
  "answer": "All invoices are emailed to the registered account contact. Payments are due within 30 days of the invoice date. Late payments may incur a 5% service fee. Refunds are processed within 7 business days."
}
```

---

## ⚠️ Notes
- `.env` and other secrets are **excluded from Git** via `.gitignore`.
- The `chroma_db/` folder contains your vector store and is **not tracked** by git.
- Keep your OpenAI key safe and never push it to public repositories.

---

## 🎯 Portfolio Highlight
This project demonstrates:
- How **Pega can orchestrate** an LLM via REST for case triage.
- Implementing a simple **RAG pipeline** with Chroma for grounded answers.
- Deterministic JSON outputs suitable for **Pega orchestration**.
