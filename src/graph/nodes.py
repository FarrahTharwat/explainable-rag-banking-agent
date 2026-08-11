"""
LangGraph nodes: retrieve -> answer -> attribute -> (respond / escalate).

- retrieve: detects input language, pulls top-k relevant chunks for the query
- answer: generates a grounded answer as a set of discrete, addressable claims
  (via Gemini's structured JSON output), matching the input language
- attribute: for each claim, checks it against its cited source chunk via
  embedding similarity and scores groundedness (this is the live
  explainability layer -- cheap, runs on every query)
- escalate: routes low-confidence answers to a "needs human review" flag

Note: chain-of-thought ablation (perturbing/removing claims to test whether
they're load-bearing) is NOT a graph node. It's a separate, heavier offline
evaluation process that belongs in src/eval/, run against the eval set to
validate answer_node's reasoning is faithful. It reuses answer_node but is
never called live -- see src/eval/run_eval.py for the (lighter, live-path)
eval that IS wired up today.
"""

import json
import os
import re



from google import genai
import numpy as np
from langdetect import detect, LangDetectException

from src.rag.embed import get_embedding_model
from src.rag.vector_store import retrieve as vector_retrieve

ATTRIBUTION_THRESHOLD = 0.55
ESCALATE_CONFIDENCE = 0.55
GEMINI_MODEL_NAME = 'gemini-3.6-flash'


def retrieve_node(state: dict) -> dict:
    """Detect input language and pull the top-k relevant chunks for the query."""
    query = state["query"]
    k = state.get("k", 5)

    try:
        language = "ar" if detect(query) == "ar" else "en"
    except LangDetectException:
        language = "en"

    chunks = vector_retrieve(query, k=k)
    for i, c in enumerate(chunks):
        c["chunk_id"] = f"chunk_{i}"

    return {**state, "language": language, "chunks": chunks}


def _build_answer_prompt(query: str, language: str, chunks: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[{c['chunk_id']}] ({c['metadata'].get('section', '')})\n{c['text']}"
        for c in chunks
    )
    lang_instruction = "Answer in Arabic." if language == "ar" else "Answer in English."

    return f"""You are a banking compliance assistant. Answer the user's question \
using ONLY the source excerpts below. {lang_instruction}

Break your answer into discrete claims. Each claim must be a single factual \
statement, and must cite exactly one source excerpt id it is drawn from. \
If the excerpts do not contain enough information to answer, return an empty \
claims list rather than guessing.

Source excerpts:
{context_block}

Question: {query}

Respond with JSON only, matching this shape:
{{"claims": [{{"id": "c1", "text": "...", "source_chunk_id": "chunk_0"}}]}}
"""


def _call_gemini(prompt: str) -> dict:
    """
    Calls Gemini 2.5 Flash with an enforced JSON schema so the response is
    guaranteed to be addressable, independently-removable claim objects
    (needed for both live attribution and the offline ablation study).
    Falls back to prompted (unenforced) JSON if the schema call fails for
    any reason, e.g. an older SDK version.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not set -- copy .env.example to .env and add your key "
            "(https://aistudio.google.com/apikey)."
        )

    # Use the modern client (no global configure)
    client = genai.Client(api_key=api_key)

    # JSON schema for the expected claim objects
    schema = {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "source_chunk_id": {"type": "string"},
                    },
                    "required": ["id", "text", "source_chunk_id"],
                },
            }
        },
        "required": ["claims"],
    }

    # GEMINI_MODEL_NAME should be defined elsewhere, e.g. "gemini-2.5-flash"
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        return json.loads(response.text)
    except Exception:
        # Fallback: prompt already contains JSON formatting instructions,
        # so we just request generation without enforced schema.
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        # Strip optional markdown code fences
        text = re.sub(
            r"^```(json)?|```$", "", response.text.strip(), flags=re.MULTILINE
        ).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse fallback JSON: {e}") from e


def answer_node(state: dict) -> dict:
    """Generate a grounded answer as a set of discrete, addressable claims."""
    chunks = state.get("chunks", [])
    if not chunks:
        return {**state, "claims": [], "answer_text": ""}

    prompt = _build_answer_prompt(state["query"], state["language"], chunks)
    parsed = _call_gemini(prompt)
    claims = parsed.get("claims", [])

    answer_text = " ".join(c["text"] for c in claims)
    return {**state, "claims": claims, "answer_text": answer_text}


def attribute_node(state: dict) -> dict:
    """
    For each claim, score how well it's actually supported by its cited
    source chunk (cosine similarity between claim text and chunk text).
    Overall confidence is the weakest claim's score -- one badly-grounded
    claim should be enough to flag the whole answer, not get averaged away.
    """
    claims = state.get("claims", [])
    chunks_by_id = {c["chunk_id"]: c for c in state.get("chunks", [])}

    if not claims:
        return {**state, "attributions": [], "confidence": 0.0, "escalate": True}

    model = get_embedding_model()
    claim_vectors = np.array(model.encode([c["text"] for c in claims], normalize_embeddings=True))

    attributions = []
    scores = []
    for claim, vec in zip(claims, claim_vectors):
        chunk = chunks_by_id.get(claim.get("source_chunk_id"))
        if chunk is None:
            attributions.append({**claim, "score": 0.0, "supported": False})
            scores.append(0.0)
            continue

        chunk_vector = model.encode([chunk["text"]], normalize_embeddings=True)[0]
        score = float(np.dot(vec, chunk_vector))
        attributions.append({**claim, "score": score, "supported": score >= ATTRIBUTION_THRESHOLD})
        scores.append(score)

    confidence = float(min(scores)) if scores else 0.0
    escalate = confidence < ESCALATE_CONFIDENCE

    return {**state, "attributions": attributions, "confidence": confidence, "escalate": escalate}
