# assistant_hf.py
# RAG-lite (strict doc-only) helper that answers ONLY when your CSV contains relevant info.

import os
import re
import sys
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# ---------- Config ----------
CSV_PATH = "documents.csv"     # must have columns: title | text
CSV_SEP = "|"                  # we use pipe to avoid comma/quote parsing issues
ENCODING = "utf-8-sig"
MIN_SCORE = 0.30              # retrieval confidence threshold (0..1)
STRICT_DOC_ONLY = True         # True => refuse if docs don't cover the question
MAX_TOKENS = 250
TEMPERATURE = 0.5

# Try chat-friendly, small/free-ish models first.
MODEL_CANDIDATES = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "google/gemma-2-2b-it",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "tiiuae/falcon-7b-instruct",
]
# ----------------------------


def fail(msg: str):
    print(f"[ERROR] {msg}")
    sys.exit(1)


# 1) Load token from .env
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
if not HF_TOKEN:
    fail("HUGGINGFACE_API_TOKEN missing. Put it in a .env file.")

# 2) Load documents
try:
    df = pd.read_csv(CSV_PATH, sep=CSV_SEP, encoding=ENCODING)
except FileNotFoundError:
    fail(f"Cannot find {CSV_PATH}. Place your CSV (with 'title|text') in this folder.")
except Exception as e:
    fail(f"Failed to read {CSV_PATH}: {e}")

# normalize column names
df.columns = [c.strip().lower() for c in df.columns]
if "text" not in df.columns or "title" not in df.columns:
    fail(f"CSV must contain columns 'title' and 'text'. Found: {df.columns.tolist()}")

# Make sure text/title are strings
df["title"] = df["title"].astype(str)
df["text"] = df["text"].astype(str)


# ---------- Retrieval (keyword scoring) ----------
def tokenize(q: str):
    """lowercase tokens with length >=4"""
    return [t for t in re.findall(r"\w+", q.lower()) if len(t) >= 4]


def score_doc(row_title: str, row_text: str, tokens):
    """
    Simple keyword score: fraction of query tokens found in title+text.
    """
    blob = (row_title + " " + row_text).lower()
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if t in blob)
    return hits / len(tokens)


def find_best_document(query: str, min_score: float = MIN_SCORE):
    tokens = tokenize(query)
    if not tokens:
        return None, 0.0

    best_idx = None
    best_score = 0.0

    for i, row in df.iterrows():
        s = score_doc(row["title"], row["text"], tokens)
        if s > best_score:
            best_score = s
            best_idx = i

    if best_idx is None or best_score < min_score:
        return None, best_score

    return df.iloc[best_idx], best_score
# -------------------------------------------------


# 3) HF client
client = InferenceClient(token=HF_TOKEN, timeout=60)
print("Using model candidates:", ", ".join(MODEL_CANDIDATES))


def _extract_chat_text(resp):
    msg = resp.choices[0].message
    return msg["content"] if isinstance(msg, dict) else getattr(msg, "content", str(msg))


def generate_with_hf(prompt: str, max_new_tokens=MAX_TOKENS, temperature=TEMPERATURE):
    """
    Try chat_completion first (most small instruct models support it),
    then fallback to text_generation if the model allows it.
    """
    import traceback
    last_err = None

    for model in MODEL_CANDIDATES:
        # Try chat
        try:
            print(f"Trying chat: {model}")
            resp = client.chat_completion(
                model=model,
                messages=[
                    {"role": "system",
                     "content": "You are a careful assistant. Use only the provided document. "
                                "If the document does not contain the answer, reply exactly: Not found in documents."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            print(f"[using chat model: {model}]")
            return _extract_chat_text(resp).strip()
        except Exception as e_chat:
            last_err = f"chat fail {model}: {e_chat}"

        # Fallback: text-generation
        try:
            print(f"Trying text-generation: {model}")
            out = client.text_generation(
                prompt,
                model=model,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
            )
            print(f"[using text model: {model}]")
            return out.strip()
        except Exception as e_text:
            last_err = f"text fail {model}: {e_text}\n{traceback.format_exc()}"
            print(f"Failed {model} → {last_err}")
            continue

    raise RuntimeError(f"All candidate models failed.\nLast error detail:\n{last_err}")


def ask_ai(query: str):
    """
    Strict doc-only QA/summary:
    - If no document scores above MIN_SCORE => "Not found in documents."
    - Otherwise ask the model to answer ONLY using that document.
    - If the question starts with 'summarize', produce a short summary instead.
    """
    row, score = find_best_document(query, min_score=MIN_SCORE)
    print(f"[retrieval score: {score:.2f}]")

    if row is None:
        if STRICT_DOC_ONLY:
            return "Not found in documents."
        else:
            # open-domain fallback (not doc-grounded)
            prompt = f"Answer concisely:\nQuestion: {query}"
            return generate_with_hf(prompt)

    doc_title = row["title"]
    doc_text = row["text"]

    is_summary = query.lower().startswith(("summarize", "summary", "tl;dr"))
    if is_summary:
        user_prompt = (
            "Summarize the document in 120–160 words for the given request. "
            "Use only the document content. If the document is not relevant, reply exactly: Not found in documents.\n\n"
            f"Request: {query}\n\nDocument Title: {doc_title}\nDocument:\n\"\"\"{doc_text}\"\"\""
        )
    else:
        user_prompt = (
            "Answer the question using only the document. "
            "If the document lacks the answer, reply exactly: Not found in documents.\n\n"
            f"Question: {query}\n\nDocument Title: {doc_title}\nDocument:\n\"\"\"{doc_text}\"\"\""
        )

    return generate_with_hf(user_prompt)


if __name__ == "__main__":
    try:
        while True:
            q = input("\nAsk your question (or 'exit'): ").strip()
            if q.lower() == "exit":
                break
            print("\nAI Assistant:", ask_ai(q))
    except KeyboardInterrupt:
        print("\nBye!")
