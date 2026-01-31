import os
import requests
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from .models import InterviewQA

RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8001/rag/answer")

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def ask_question(request):
    question = request.data.get("question", "")
    constraints = request.data.get("constraints", "")
    top_k = int(request.data.get("top_k", 5))

    if not question.strip():
        return Response({"detail": "question is required"}, status=400)

    r = requests.post(RAG_API_URL, json={
        "question": question,
        "constraints": constraints or None,
        "top_k": top_k
    }, timeout=120)

    if r.status_code != 200:
        return Response({"detail": "RAG engine error", "status_code": r.status_code}, status=502)

    data = r.json()
    qa = InterviewQA.objects.create(
        user=request.user,
        question=question,
        constraints=constraints or None,
        answer=data.get("answer", "")
    )

    return Response({
        "id": qa.id,
        "question": qa.question,
        "constraints": qa.constraints,
        "answer": qa.answer,
        "created_at": qa.created_at,
        "context_used": data.get("context_used", [])
    })
