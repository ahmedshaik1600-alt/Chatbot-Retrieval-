"""
RAG Chatbot Backend
===================
Retrieval-Augmented Generation using:
  - TF-IDF + Cosine Similarity for document retrieval
  - Anthropic Claude for answer generation
  - Flask REST API

Install: pip install flask flask-cors scikit-learn numpy anthropic
Run:     python rag_backend.py
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import anthropic

app = Flask(__name__)
CORS(app)

# ── Knowledge Base ─────────────────────────────────────────────────────────────
# Each entry: { "id", "title", "content", "source" }
KNOWLEDGE_BASE = [
    {
        "id": "kb_001",
        "title": "What is Retrieval-Augmented Generation (RAG)?",
        "content": (
            "Retrieval-Augmented Generation (RAG) is an AI framework that combines a retrieval system "
            "with a language model. Instead of relying solely on parametric knowledge stored in the model "
            "weights, RAG retrieves relevant documents from an external knowledge base at query time and "
            "uses them as context for the language model to generate a grounded, accurate answer. "
            "RAG reduces hallucinations and keeps answers up to date without retraining the model."
        ),
        "source": "AI Architecture Guide",
    },
    {
        "id": "kb_002",
        "title": "How does TF-IDF work?",
        "content": (
            "TF-IDF stands for Term Frequency-Inverse Document Frequency. It is a numerical statistic "
            "used to reflect how important a word is to a document in a collection. TF measures how "
            "frequently a term appears in a document. IDF measures how rarely the term appears across "
            "all documents, penalising common words like 'the' and 'is'. The product of TF and IDF "
            "gives each word a weight. Documents are converted to vectors of these weights, enabling "
            "cosine similarity search to find the most relevant passages for a query."
        ),
        "source": "Information Retrieval Textbook",
    },
    {
        "id": "kb_003",
        "title": "What is cosine similarity?",
        "content": (
            "Cosine similarity measures the cosine of the angle between two vectors in a multi-dimensional "
            "space. It is used to determine how similar two documents are irrespective of their size. "
            "A cosine similarity of 1.0 means the vectors are identical in direction (most similar), "
            "while 0 means they are orthogonal (no similarity). In text retrieval, document and query "
            "vectors are compared using cosine similarity to rank the most relevant results."
        ),
        "source": "Information Retrieval Textbook",
    },
    {
        "id": "kb_004",
        "title": "What is a vector database?",
        "content": (
            "A vector database stores data as high-dimensional numerical vectors (embeddings) and enables "
            "fast similarity search. Unlike traditional databases that rely on exact matches, vector "
            "databases use approximate nearest neighbour (ANN) algorithms such as HNSW or IVF to find "
            "the most semantically similar vectors at scale. Popular vector databases include Pinecone, "
            "Weaviate, Qdrant, and ChromaDB. They are a core component of production RAG systems."
        ),
        "source": "Database Engineering Blog",
    },
    {
        "id": "kb_005",
        "title": "What are embeddings in NLP?",
        "content": (
            "Embeddings are dense vector representations of text that capture semantic meaning. Words, "
            "sentences, or documents with similar meanings are mapped to nearby points in the vector "
            "space. Modern embedding models such as OpenAI text-embedding-3, Cohere Embed, or "
            "sentence-transformers generate embeddings of hundreds to thousands of dimensions. "
            "Unlike TF-IDF, neural embeddings capture synonymy and semantic relationships."
        ),
        "source": "NLP Foundations",
    },
    {
        "id": "kb_006",
        "title": "What is chunking in RAG?",
        "content": (
            "Chunking is the process of splitting large documents into smaller, manageable pieces before "
            "indexing them in a retrieval system. Good chunk size is critical: too small and chunks lack "
            "context; too large and retrieval precision drops. Common strategies include fixed-size "
            "chunking (e.g. 512 tokens), sentence-based chunking, and recursive character splitting. "
            "Overlapping chunks (e.g. 10–20% overlap) help preserve context across chunk boundaries."
        ),
        "source": "RAG Best Practices Guide",
    },
    {
        "id": "kb_007",
        "title": "What is prompt engineering?",
        "content": (
            "Prompt engineering is the practice of designing and refining input prompts to get better "
            "outputs from large language models. Techniques include few-shot prompting (providing "
            "examples), chain-of-thought (asking the model to reason step by step), role prompting "
            "(assigning a persona), and instruction tuning. In RAG systems the system prompt typically "
            "instructs the model to answer only from the retrieved context and to cite sources."
        ),
        "source": "LLM Engineering Handbook",
    },
    {
        "id": "kb_008",
        "title": "What is the difference between semantic and keyword search?",
        "content": (
            "Keyword search (BM25, TF-IDF) matches exact or near-exact terms between query and documents. "
            "It is fast, interpretable, and works well when queries use the same vocabulary as the "
            "documents. Semantic search uses dense embeddings to match by meaning, handling synonyms "
            "and paraphrases that keyword search misses. Hybrid search combines both approaches — "
            "retrieving candidates with keyword search and re-ranking with semantic similarity — and "
            "typically outperforms either method alone."
        ),
        "source": "Search Engineering Blog",
    },
    {
        "id": "kb_009",
        "title": "What is hallucination in large language models?",
        "content": (
            "Hallucination in LLMs refers to the model generating content that is factually incorrect, "
            "fabricated, or not grounded in the provided context. It occurs because language models are "
            "trained to produce fluent and plausible text, not to verify facts. RAG mitigates "
            "hallucinations by supplying retrieved evidence as context, allowing the model to ground "
            "its answers in real documents. However, models can still hallucinate by ignoring the "
            "context or misinterpreting it."
        ),
        "source": "LLM Reliability Research",
    },
    {
        "id": "kb_010",
        "title": "What is re-ranking in retrieval pipelines?",
        "content": (
            "Re-ranking is a second-stage retrieval step that re-orders an initial set of candidate "
            "documents by relevance before passing them to the language model. A fast first-stage "
            "retriever (TF-IDF or ANN) returns the top-k candidates, then a more powerful cross-encoder "
            "model scores each candidate against the query and produces a final ranked list. Re-ranking "
            "significantly improves retrieval quality at the cost of extra compute. Popular re-rankers "
            "include Cohere Rerank and ColBERT."
        ),
        "source": "Advanced RAG Techniques",
    },
    {
        "id": "kb_011",
        "title": "What is the context window of a language model?",
        "content": (
            "The context window is the maximum number of tokens a language model can process in a single "
            "forward pass, including both the input prompt and the generated output. Models like GPT-4 "
            "support 128k tokens, while Claude supports up to 200k tokens. In RAG, the context window "
            "limits how many retrieved chunks can be included. Strategies for large documents include "
            "summarisation, map-reduce patterns, and selecting only the most relevant chunks."
        ),
        "source": "LLM Engineering Handbook",
    },
    {
        "id": "kb_012",
        "title": "What is fine-tuning vs RAG?",
        "content": (
            "Fine-tuning updates a model's weights by training on domain-specific data, embedding "
            "knowledge directly into the model. RAG instead retrieves external knowledge at inference "
            "time without changing model weights. Fine-tuning is best for teaching style, format, or "
            "stable domain knowledge. RAG is better for factual, frequently updated, or large knowledge "
            "bases. Many production systems combine both: a fine-tuned model with RAG for dynamic "
            "knowledge retrieval."
        ),
        "source": "ML Systems Design",
    },
]

# ── Build Vector Index ─────────────────────────────────────────────────────────
print("Building TF-IDF index…")
corpus = [f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_BASE]
vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
tfidf_matrix = vectorizer.fit_transform(corpus)
print(f"✅ Indexed {len(KNOWLEDGE_BASE)} documents | vocab size: {len(vectorizer.vocabulary_)}")

# ── Anthropic client ───────────────────────────────────────────────────────────
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return top_k most relevant documents for the query."""
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] > 0.01:   # minimum relevance threshold
            doc = KNOWLEDGE_BASE[idx]
            results.append({**doc, "score": round(float(scores[idx]), 4)})
    return results


def build_prompt(query: str, docs: list[dict]) -> str:
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(
            f"[Source {i}: {doc['source']} — "{doc['title']}"]\n{doc['content']}"
        )
    context = "\n\n".join(context_parts)
    return (
        "You are a helpful AI assistant. Answer the user's question using ONLY the provided context. "
        "Be concise and accurate. If the context does not contain enough information, say so clearly. "
        "Do not make up facts.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    query = (data or {}).get("query", "").strip()
    history = (data or {}).get("history", [])   # list of {role, content}

    if not query:
        return jsonify({"error": "No query provided"}), 400

    # Retrieve
    retrieved_docs = retrieve(query, top_k=3)

    if not retrieved_docs:
        return jsonify({
            "answer": "I couldn't find relevant information in the knowledge base for your question.",
            "sources": [],
        })

    # Generate
    prompt = build_prompt(query, retrieved_docs)

    messages = []
    for h in history[-6:]:   # last 3 turns
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": prompt})

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=messages,
    )

    answer = response.content[0].text.strip()

    sources = [
        {
            "id":     doc["id"],
            "title":  doc["title"],
            "source": doc["source"],
            "score":  doc["score"],
            "snippet": doc["content"][:180] + "…",
        }
        for doc in retrieved_docs
    ]

    return jsonify({"answer": answer, "sources": sources})


@app.route("/documents", methods=["GET"])
def list_documents():
    return jsonify({
        "count": len(KNOWLEDGE_BASE),
        "documents": [{"id": d["id"], "title": d["title"], "source": d["source"]} for d in KNOWLEDGE_BASE],
    })


@app.route("/documents", methods=["POST"])
def add_document():
    """Dynamically add a document and rebuild the index."""
    global tfidf_matrix, vectorizer, corpus
    data = request.get_json()
    required = {"title", "content", "source"}
    if not required.issubset(data or {}):
        return jsonify({"error": f"Missing fields: {required - set(data.keys())}"}), 400

    new_doc = {
        "id": f"kb_{len(KNOWLEDGE_BASE) + 1:03d}",
        "title":   data["title"],
        "content": data["content"],
        "source":  data["source"],
    }
    KNOWLEDGE_BASE.append(new_doc)
    corpus = [f"{doc['title']}. {doc['content']}" for doc in KNOWLEDGE_BASE]
    tfidf_matrix = vectorizer.fit_transform(corpus)

    return jsonify({"message": "Document added", "id": new_doc["id"]}), 201


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "documents": len(KNOWLEDGE_BASE)})


if __name__ == "__main__":
    app.run(port=5051, debug=False)
