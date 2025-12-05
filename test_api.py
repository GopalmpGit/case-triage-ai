from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "API is running without LangChain imports."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_api:app", host="127.0.0.1", port=8001, reload=True)

