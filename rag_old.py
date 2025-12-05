import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import fitz  # PyMuPDF

# Modern LangChain imports
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ------------------------
# Load .env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env")

app = FastAPI(title="Case Triage RAG API")

# Initialize LLM
llm = ChatOpenAI(
    openai_api_key=OPENAI_API_KEY,
    model_name="gpt-3.5-turbo",
    temperature=0
)

# Initialize embeddings
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

# Initialize Chroma vectorstore
vectordb = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Load all PDFs automatically
folders = ["docs", "data"]
all_docs = []

for folder in folders:
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.lower().endswith(".pdf"):
                pdf_path = os.path.join(folder, file)
                print(f"Processing {pdf_path} ...")
                doc = fitz.open(pdf_path)
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text()
                    if text.strip():
                        all_docs.append(Document(page_content=text))

if all_docs:
    vectordb.add_documents(all_docs)
    print(f"Loaded {len(all_docs)} pages into Chroma.")
else:
    print("No PDFs found to load.")

# Setup retriever and RAG chain
retriever = vectordb.as_retriever()
system_prompt = (
    "Use the following pieces of retrieved context to answer the question: {context}\n"
    "If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_template(system_prompt)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ------------------------
# FastAPI endpoints
class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def query_case(request: QueryRequest):
    try:
        result = qa_chain.invoke(request.query)
        return {"answer": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Case Triage RAG API is running."}

# ------------------------

# Test retiever function

def test_retriever(query: str, top_k: int = 3):
    """
    Test the Chroma retriever and print top_k relevant documents.
    """
    if not retriever:
        print("Retriever is not initialized.")
        return

    try:
        # Call the protected method with required argument
        docs = retriever._get_relevant_documents(query=query, run_manager=None)[:top_k]

        print(f"Retrieved {len(docs)} documents for query: '{query}'\n")
        for i, doc in enumerate(docs, 1):
            content_preview = doc.page_content[:300].replace("\n", " ")
            print(f"Document {i}: {content_preview}...\n")
        
        return docs

    except Exception as e:
        print(f"Error retrieving documents: {e}")
        return None

# ------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag:app", host="127.0.0.1", port=8001, reload=True)

