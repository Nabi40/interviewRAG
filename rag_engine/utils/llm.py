from __future__ import annotations
from transformers import pipeline

PRIMARY = "meta-llama/Meta-Llama-3-8B-Instruct"         # gated
FALLBACK = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"         # free

_gen = None
_loaded_model = None

def _load(model_name: str):
    return pipeline(
        "text-generation",
        model=model_name,
        device=-1,  # CPU
    )

def get_generator():
    global _gen, _loaded_model
    if _gen is not None:
        return _gen

    try:
        _gen = _load(PRIMARY)
        _loaded_model = PRIMARY
    except Exception:
        _gen = _load(FALLBACK)
        _loaded_model = FALLBACK

    return _gen

def generate_answer(question: str, context: list[str], constraints: str | None = None) -> str:
    prompt = f"""You are a senior system design interviewer.

Context:
{chr(10).join(context)}

Question: {question}
Constraints: {constraints or "None"}

Answer format:
1) Requirements
2) High-level architecture
3) Data flow
4) Scaling/bottlenecks
5) Trade-offs
"""
    gen = get_generator()
    out = gen(
    prompt,
    max_new_tokens=350,
    do_sample=True,
    temperature=0.5,
    top_p=0.9,
    repetition_penalty=1.15,
    no_repeat_ngram_size=3,
    return_full_text=False,   # ✅ this removes the prompt from output
    )
    
    return out[0]["generated_text"].strip()

