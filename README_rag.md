# RAG Chatbot

A Retrieval-Augmented Generation chatbot using TF-IDF retrieval + Claude generation.

## Files
- `rag_chatbot.jsx` — React chat UI (runs in-browser via Claude API)
- `rag_backend.py` — Flask backend with full RAG pipeline
- `requirements.txt` — Python dependencies

## Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python rag_backend.py
# → http://localhost:5051
```

## API
```bash
# Chat
curl -X POST http://localhost:5051/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is RAG?"}'

# List documents
curl http://localhost:5051/documents

# Add a document
curl -X POST http://localhost:5051/documents \
  -H "Content-Type: application/json" \
  -d '{"title":"My Doc","content":"...","source":"My Source"}'
```

## How It Works
1. **Retrieve** — TF-IDF cosine similarity finds top-3 relevant docs
2. **Augment** — Retrieved docs injected into the prompt as context
3. **Generate** — Claude answers using only the provided context
