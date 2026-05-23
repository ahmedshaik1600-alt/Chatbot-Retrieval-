# RAG Chatbot

A Retrieval-Augmented Generation chatbot with:
- **TF-IDF + Cosine Similarity** retrieval
- **Claude** for answer generation
- **12-document** AI/NLP knowledge base

## Files

| File | Description |
|------|-------------|
| `rag_chatbot.jsx` | React frontend (works standalone via Claude API) |
| `rag_backend.py` | Python/Flask backend with full RAG pipeline |
| `requirements.txt` | Python dependencies |

## Quick Start (Frontend only)

Open `rag_chatbot.jsx` in the Claude artifacts panel — it runs entirely in-browser.

## Run the Python Backend

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python rag_backend.py
# → http://localhost:5051
```

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| POST | `/chat` | `{ "query": "..." }` → answer + sources |
| GET | `/documents` | List all knowledge base documents |
| POST | `/documents` | Add a new document dynamically |
| GET | `/health` | Health check |

## How RAG Works

1. **Retrieve** — TF-IDF vectorises the query and all documents; cosine similarity ranks the top-3 matches
2. **Augment** — Retrieved document text is injected into the prompt as context
3. **Generate** — Claude generates a grounded answer using only the provided context

## Extending the Knowledge Base

Add entries to `KNOWLEDGE_BASE` in `rag_backend.py`:

```python
{
    "id": "kb_013",
    "title": "Your document title",
    "content": "Your document content...",
    "source": "Your source name",
}
```

Or POST to `/documents` at runtime.
