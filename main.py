from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_engine import EnterpriseRAG

# 1. Initialize our Web Server and our AI Engine
app = FastAPI(title="Enterprise AI Knowledge API")
rag = EnterpriseRAG()

# 2. Define what a user query should look like (Data validation)
class QueryRequest(BaseModel):
    question: str

# 3. Create the 'Ingest' Route (To process uploaded PDFs)
@app.post("/api/v1/ingest")
def trigger_ingestion():
    try:
        message = rag.ingest_documents()
        return {"status": "success", "message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. Create the 'Query' Route (To ask questions)
@app.post("/api/v1/query")
def ask_question(payload: QueryRequest):
    try:
        answer = rag.query(payload.question)
        return {"query": payload.question, "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))