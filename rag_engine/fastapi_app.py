from fastapi import FastAPI
from pydantic import BaseModel

from rag_engine.utils.retriever import retrieve_context
from rag_engine.utils.llm import generate_answer

app = FastAPI(title="InterviewRAG - RAG Engine")

class QueryRequest(BaseModel):
    question: str
    constraints: str | None = None
    top_k: int = 5

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/rag/answer")
def rag_answer(req: QueryRequest):
    try:
        sources = retrieve_context(req.question, k=req.top_k)  # list[dict]
        context_texts = [s["text"] for s in sources]

        answer = generate_answer(
            question=req.question,
            context=context_texts,
            constraints=req.constraints
        )

        return {
            "question": req.question,
            "constraints": req.constraints,
            "answer": answer,
            "sources": sources
        }
    except Exception as e:
        return {"error": str(e), "type": type(e).__name__}
