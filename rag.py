import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- Explicit Modern Imports ---
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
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
try:
    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
    retriever = vectordb.as_retriever()

    # Define prompt template
    system_prompt = (
        "Use the following context to answer the question. "
        "If you don't know, say so. Don't make up an answer.\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_template(system_prompt)

    # Helper to format docs for prompt
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Full RAG chain
    qa_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

except Exception as e:
    print(f"Warning: RAG system not initialized. Error: {e}")
    qa_chain = None

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def query_case(request: QueryRequest):
    if not qa_chain:
        raise HTTPException(status_code=503, detail="RAG system is not initialized.")
    try:
        # Use retriever.get_relevant_documents through the chain
        result = qa_chain.invoke(request.query)
        return {"answer": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Case Triage RAG API is running."}

# For testing purposes
def test_retriever(query: str, top_k: int = 3):
    if not retriever:
        print("Retriever is not initialized.")
        return
    try:
        docs = retriever.get_relevant_documents(query)[:top_k]
        print(f"Retrieved {len(docs)} documents for query: '{query}'\n")
        for i, doc in enumerate(docs, 1):
            print(f"Document {i}: {doc.page_content[:200]}...\n")
        return docs
    except Exception as e:
        print(f"Error retrieving documents: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag:app", host="127.0.0.1", port=8001, reload=True)

