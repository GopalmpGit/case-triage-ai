import os
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import fitz  # PyMuPDF

# Load OpenAI key
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env")

# Folders to scan
folders = ["docs", "data"]

# Initialize embeddings
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

# Initialize Chroma vectorstore (new version auto-persists)
vectordb = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

all_docs = []

for folder in folders:
    for file in os.listdir(folder):
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder, file)
            print(f"Processing {pdf_path} ...")
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                text = doc[page_num].get_text()
                if text.strip():
                    all_docs.append(Document(page_content=text))

if not all_docs:
    print("No documents found to load.")
else:
    vectordb.add_documents(all_docs)  # No persist() needed
    print(f"Loaded {len(all_docs)} pages into Chroma.")

