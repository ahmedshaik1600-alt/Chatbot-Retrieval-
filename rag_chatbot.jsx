import { useState, useRef, useEffect, useCallback } from "react";

// ── Inline RAG engine (runs entirely in-browser via Claude API) ───────────────
const KNOWLEDGE_BASE = [
  { id: "kb_001", title: "What is RAG?", source: "AI Architecture Guide", content: "Retrieval-Augmented Generation (RAG) is an AI framework that combines a retrieval system with a language model. Instead of relying solely on parametric knowledge stored in model weights, RAG retrieves relevant documents from an external knowledge base at query time and uses them as context for the LLM to generate grounded, accurate answers. RAG reduces hallucinations and keeps answers up to date without retraining the model." },
  { id: "kb_002", title: "How does TF-IDF work?", source: "Information Retrieval Textbook", content: "TF-IDF stands for Term Frequency-Inverse Document Frequency. TF measures how frequently a term appears in a document. IDF measures how rarely it appears across all documents, penalising common words like 'the'. The product gives each word a weight. Documents are converted to vectors of these weights, enabling cosine similarity search to find the most relevant passages for a query." },
  { id: "kb_003", title: "What is cosine similarity?", source: "Information Retrieval Textbook", content: "Cosine similarity measures the cosine of the angle between two vectors in multi-dimensional space. A value of 1.0 means the vectors are identical in direction (most similar), while 0 means no similarity. In text retrieval, document and query TF-IDF vectors are compared using cosine similarity to rank the most relevant results." },
  { id: "kb_004", title: "What is a vector database?", source: "Database Engineering Blog", content: "A vector database stores data as high-dimensional numerical vectors (embeddings) and enables fast similarity search. Unlike traditional databases, vector databases use approximate nearest neighbour (ANN) algorithms like HNSW or IVF to find semantically similar vectors at scale. Popular options include Pinecone, Weaviate, Qdrant, and ChromaDB. They are a core component of production RAG systems." },
  { id: "kb_005", title: "What are embeddings in NLP?", source: "NLP Foundations", content: "Embeddings are dense vector representations of text capturing semantic meaning. Words or sentences with similar meanings are mapped to nearby points in vector space. Modern embedding models like OpenAI text-embedding-3 or sentence-transformers generate vectors of hundreds to thousands of dimensions. Unlike TF-IDF, neural embeddings capture synonymy and semantic relationships." },
  { id: "kb_006", title: "What is chunking in RAG?", source: "RAG Best Practices Guide", content: "Chunking splits large documents into smaller pieces before indexing. Good chunk size is critical: too small and chunks lack context; too large and retrieval precision drops. Common strategies include fixed-size chunking (e.g. 512 tokens), sentence-based chunking, and recursive character splitting. Overlapping chunks (10–20% overlap) help preserve context across chunk boundaries." },
  { id: "kb_007", title: "What is prompt engineering?", source: "LLM Engineering Handbook", content: "Prompt engineering is the practice of designing input prompts to get better outputs from large language models. Techniques include few-shot prompting, chain-of-thought reasoning, role prompting, and instruction tuning. In RAG systems the system prompt instructs the model to answer only from retrieved context and cite sources." },
  { id: "kb_008", title: "Semantic vs keyword search", source: "Search Engineering Blog", content: "Keyword search (BM25, TF-IDF) matches exact terms between query and documents — fast and interpretable. Semantic search uses dense embeddings to match by meaning, handling synonyms that keyword search misses. Hybrid search combines both approaches: retrieving candidates with keyword search and re-ranking with semantic similarity. Hybrid typically outperforms either method alone." },
  { id: "kb_009", title: "What is hallucination in LLMs?", source: "LLM Reliability Research", content: "Hallucination refers to an LLM generating factually incorrect or fabricated content. It occurs because language models are trained to produce fluent text, not verify facts. RAG mitigates hallucinations by supplying retrieved evidence as context, grounding answers in real documents. However, models can still hallucinate by ignoring or misinterpreting the context." },
  { id: "kb_010", title: "What is re-ranking?", source: "Advanced RAG Techniques", content: "Re-ranking is a second-stage retrieval step that reorders initial candidate documents by relevance before passing them to the LLM. A fast first-stage retriever (TF-IDF or ANN) returns top-k candidates, then a powerful cross-encoder scores each candidate against the query. Re-ranking significantly improves retrieval quality. Popular re-rankers include Cohere Rerank and ColBERT." },
  { id: "kb_011", title: "What is the context window?", source: "LLM Engineering Handbook", content: "The context window is the maximum number of tokens an LLM can process in one forward pass, including both input and output. Models like Claude support up to 200k tokens. In RAG, the context window limits how many retrieved chunks can be included. Strategies for large documents include summarisation, map-reduce patterns, and selecting only the most relevant chunks." },
  { id: "kb_012", title: "Fine-tuning vs RAG", source: "ML Systems Design", content: "Fine-tuning updates a model's weights by training on domain-specific data, embedding knowledge directly. RAG retrieves external knowledge at inference time without changing weights. Fine-tuning is best for teaching style or stable domain knowledge. RAG is better for factual, frequently updated, or large knowledge bases. Many production systems combine both approaches." },
];

// ── Tiny TF-IDF retriever ─────────────────────────────────────────────────────
function tokenize(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
}
function buildIdf(docs) {
  const N = docs.length;
  const df = {};
  docs.forEach(d => {
    const seen = new Set(tokenize(d));
    seen.forEach(t => { df[t] = (df[t] || 0) + 1; });
  });
  const idf = {};
  Object.entries(df).forEach(([t, count]) => {
    idf[t] = Math.log((N + 1) / (count + 1)) + 1;
  });
  return idf;
}
function tfidfVector(text, idf) {
  const tokens = tokenize(text);
  const tf = {};
  tokens.forEach(t => { tf[t] = (tf[t] || 0) + 1; });
  const vec = {};
  Object.entries(tf).forEach(([t, count]) => {
    if (idf[t]) vec[t] = (count / tokens.length) * idf[t];
  });
  return vec;
}
function cosineSim(a, b) {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  let dot = 0, na = 0, nb = 0;
  keys.forEach(k => {
    const av = a[k] || 0, bv = b[k] || 0;
    dot += av * bv; na += av * av; nb += bv * bv;
  });
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

const docTexts = KNOWLEDGE_BASE.map(d => `${d.title} ${d.content}`);
const IDF = buildIdf(docTexts);
const DOC_VECS = docTexts.map(t => tfidfVector(t, IDF));

function retrieve(query, topK = 3) {
  const qVec = tfidfVector(query, IDF);
  const scored = KNOWLEDGE_BASE.map((doc, i) => ({
    ...doc,
    score: cosineSim(qVec, DOC_VECS[i]),
  }));
  return scored
    .filter(d => d.score > 0.005)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

// ── Claude API call ───────────────────────────────────────────────────────────
async function askClaude(query, docs, history) {
  const context = docs.map((d, i) =>
    `[Source ${i + 1}: ${d.source} — "${d.title}"]\n${d.content}`
  ).join("\n\n");

  const systemPrompt =
    "You are a helpful AI assistant specialising in AI, NLP, and retrieval systems. " +
    "Answer the user's question using ONLY the provided context. Be concise and accurate. " +
    "If the context does not contain enough information, say so. Never fabricate facts.";

  const userContent =
    `CONTEXT:\n${context}\n\nQUESTION: ${query}\n\nANSWER:`;

  const messages = [
    ...history.slice(-6).map(h => ({ role: h.role, content: h.content })),
    { role: "user", content: userContent },
  ];

  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514",
      max_tokens: 600,
      system: systemPrompt,
      messages,
    }),
  });
  const data = await res.json();
  return data.content?.map(b => b.text || "").join("") || "No response.";
}

// ── Suggested questions ───────────────────────────────────────────────────────
const SUGGESTIONS = [
  "What is RAG and why is it useful?",
  "How does TF-IDF differ from embeddings?",
  "What is chunking and why does it matter?",
  "How do I reduce hallucinations in LLMs?",
  "What's the difference between fine-tuning and RAG?",
];

// ── Component ─────────────────────────────────────────────────────────────────
export default function RAGChatbot() {
  const [messages, setMessages]   = useState([]);
  const [input, setInput]         = useState("");
  const [loading, setLoading]     = useState(false);
  const [expandedSrc, setExpandedSrc] = useState(null);
  const [kbOpen, setKbOpen]       = useState(false);
  const bottomRef = useRef(null);
  const inputRef  = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const send = useCallback(async (text) => {
    const q = (text ?? input).trim();
    if (!q || loading) return;
    setInput("");

    const userMsg = { role: "user", content: q, id: Date.now() };
    setMessages(prev => [...prev, userMsg]);
    setLoading(true);

    try {
      const docs = retrieve(q);
      const history = messages.map(m => ({ role: m.role, content: m.content }));
      const answer = await askClaude(q, docs, history);

      const botMsg = {
        role: "assistant",
        content: answer,
        sources: docs,
        id: Date.now() + 1,
      };
      setMessages(prev => [...prev, botMsg]);
    } catch (e) {
      setMessages(prev => [...prev, {
        role: "assistant",
        content: "Something went wrong. Please try again.",
        sources: [],
        id: Date.now() + 1,
      }]);
    } finally {
      setLoading(false);
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  }, [input, loading, messages]);

  const scoreColor = (s) => {
    if (s > 0.3) return "#4ade80";
    if (s > 0.1) return "#fbbf24";
    return "#94a3b8";
  };

  return (
    <div style={{
      height: "100vh", display: "flex", flexDirection: "column",
      background: "#0d1117",
      fontFamily: "'IBM Plex Mono', 'Fira Code', 'Courier New', monospace",
      color: "#c9d1d9",
      overflow: "hidden",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 99px; }
        @keyframes fadeUp { from { opacity:0; transform:translateY(10px) } to { opacity:1; transform:translateY(0) } }
        @keyframes pulse { 0%,100%{opacity:.4} 50%{opacity:1} }
        @keyframes blink { 0%,100%{opacity:1} 50%{opacity:0} }
      `}</style>

      {/* Header */}
      <div style={{
        display: "flex", alignItems: "center", gap: 12,
        padding: "14px 20px",
        borderBottom: "1px solid #21262d",
        background: "#161b22",
        flexShrink: 0,
      }}>
        <div style={{
          width: 32, height: 32, borderRadius: 8,
          background: "linear-gradient(135deg, #238636, #1f6feb)",
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 16, flexShrink: 0,
        }}>🔍</div>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600, color: "#f0f6fc", letterSpacing: "0.04em" }}>
            RAG CHATBOT
          </div>
          <div style={{ fontSize: 10, color: "#6e7681", letterSpacing: "0.06em" }}>
            TF-IDF RETRIEVAL · CLAUDE GENERATION · {KNOWLEDGE_BASE.length} DOCS
          </div>
        </div>

        {/* KB toggle */}
        <button
          onClick={() => setKbOpen(o => !o)}
          style={{
            marginLeft: "auto", fontSize: 11, padding: "5px 12px",
            background: kbOpen ? "rgba(31,111,235,0.2)" : "rgba(255,255,255,0.04)",
            border: `1px solid ${kbOpen ? "#1f6feb" : "#30363d"}`,
            borderRadius: 6, color: kbOpen ? "#79c0ff" : "#8b949e",
            cursor: "pointer", letterSpacing: "0.06em",
          }}
        >
          {kbOpen ? "▲ HIDE KB" : "▼ VIEW KB"}
        </button>
      </div>

      {/* KB panel */}
      {kbOpen && (
        <div style={{
          borderBottom: "1px solid #21262d",
          background: "#161b22",
          padding: "12px 20px",
          maxHeight: 180,
          overflowY: "auto",
          flexShrink: 0,
        }}>
          <div style={{ fontSize: 10, color: "#6e7681", letterSpacing: "0.1em", marginBottom: 10 }}>
            KNOWLEDGE BASE ({KNOWLEDGE_BASE.length} DOCUMENTS)
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {KNOWLEDGE_BASE.map(doc => (
              <div key={doc.id} style={{
                fontSize: 10, padding: "4px 10px",
                background: "rgba(255,255,255,0.03)",
                border: "1px solid #21262d",
                borderRadius: 4, color: "#8b949e",
              }}>
                {doc.title}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Messages */}
      <div style={{ flex: 1, overflowY: "auto", padding: "20px" }}>

        {/* Empty state */}
        {messages.length === 0 && (
          <div style={{ textAlign: "center", paddingTop: 40, animation: "fadeUp 0.5s ease" }}>
            <div style={{ fontSize: 40, marginBottom: 12 }}>🔍</div>
            <div style={{ fontSize: 14, color: "#6e7681", marginBottom: 6 }}>
              Ask anything about RAG, embeddings, or retrieval systems
            </div>
            <div style={{ fontSize: 11, color: "#484f58", marginBottom: 28 }}>
              I retrieve relevant docs from the knowledge base and generate grounded answers
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxWidth: 420, margin: "0 auto" }}>
              {SUGGESTIONS.map((s, i) => (
                <button key={i} onClick={() => send(s)} style={{
                  textAlign: "left", padding: "10px 16px",
                  background: "rgba(255,255,255,0.03)",
                  border: "1px solid #21262d",
                  borderRadius: 8, color: "#8b949e",
                  fontSize: 12, cursor: "pointer",
                  transition: "all 0.15s", letterSpacing: "0.02em",
                }}
                onMouseEnter={e => { e.currentTarget.style.borderColor = "#1f6feb"; e.currentTarget.style.color = "#79c0ff"; }}
                onMouseLeave={e => { e.currentTarget.style.borderColor = "#21262d"; e.currentTarget.style.color = "#8b949e"; }}
                >
                  → {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Message list */}
        {messages.map((msg) => (
          <div key={msg.id} style={{
            marginBottom: 24,
            animation: "fadeUp 0.25s ease",
            display: "flex",
            flexDirection: "column",
            alignItems: msg.role === "user" ? "flex-end" : "flex-start",
          }}>
            {/* Label */}
            <div style={{
              fontSize: 10, color: "#6e7681", letterSpacing: "0.08em",
              marginBottom: 6,
              paddingLeft: msg.role === "assistant" ? 0 : undefined,
              paddingRight: msg.role === "user" ? 0 : undefined,
            }}>
              {msg.role === "user" ? "YOU" : "ASSISTANT"}
            </div>

            {/* Bubble */}
            <div style={{
              maxWidth: "78%",
              padding: "14px 18px",
              background: msg.role === "user"
                ? "rgba(31,111,235,0.15)"
                : "rgba(255,255,255,0.03)",
              border: `1px solid ${msg.role === "user" ? "#1f6feb55" : "#21262d"}`,
              borderRadius: msg.role === "user"
                ? "12px 12px 2px 12px"
                : "12px 12px 12px 2px",
              fontSize: 13, lineHeight: 1.7, color: "#c9d1d9",
              whiteSpace: "pre-wrap",
            }}>
              {msg.content}
            </div>

            {/* Sources */}
            {msg.sources?.length > 0 && (
              <div style={{ maxWidth: "78%", marginTop: 10 }}>
                <div style={{ fontSize: 10, color: "#484f58", letterSpacing: "0.08em", marginBottom: 6 }}>
                  RETRIEVED SOURCES
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {msg.sources.map((src, si) => (
                    <div key={src.id}>
                      <div
                        onClick={() => setExpandedSrc(expandedSrc === `${msg.id}-${si}` ? null : `${msg.id}-${si}`)}
                        style={{
                          display: "flex", alignItems: "center", gap: 8,
                          padding: "8px 12px",
                          background: "rgba(255,255,255,0.02)",
                          border: "1px solid #21262d",
                          borderRadius: expandedSrc === `${msg.id}-${si}` ? "6px 6px 0 0" : 6,
                          cursor: "pointer",
                          transition: "background 0.15s",
                        }}
                        onMouseEnter={e => e.currentTarget.style.background = "rgba(255,255,255,0.04)"}
                        onMouseLeave={e => e.currentTarget.style.background = "rgba(255,255,255,0.02)"}
                      >
                        <div style={{
                          fontSize: 10, width: 18, height: 18,
                          background: "rgba(31,111,235,0.2)",
                          border: "1px solid #1f6feb44",
                          borderRadius: 4, display: "flex",
                          alignItems: "center", justifyContent: "center",
                          color: "#79c0ff", flexShrink: 0,
                        }}>{si + 1}</div>
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div style={{ fontSize: 11, color: "#e6edf3", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {src.title}
                          </div>
                          <div style={{ fontSize: 10, color: "#6e7681" }}>{src.source}</div>
                        </div>
                        <div style={{
                          fontSize: 10, padding: "2px 7px",
                          borderRadius: 4,
                          color: scoreColor(src.score),
                          border: `1px solid ${scoreColor(src.score)}44`,
                          flexShrink: 0,
                        }}>
                          {(src.score * 100).toFixed(0)}%
                        </div>
                        <div style={{ fontSize: 10, color: "#484f58" }}>
                          {expandedSrc === `${msg.id}-${si}` ? "▲" : "▼"}
                        </div>
                      </div>
                      {expandedSrc === `${msg.id}-${si}` && (
                        <div style={{
                          padding: "10px 12px",
                          background: "rgba(255,255,255,0.01)",
                          border: "1px solid #21262d",
                          borderTop: "none",
                          borderRadius: "0 0 6px 6px",
                          fontSize: 11, color: "#8b949e", lineHeight: 1.6,
                        }}>
                          {src.content}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}

        {/* Loading */}
        {loading && (
          <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", marginBottom: 24 }}>
            <div style={{ fontSize: 10, color: "#6e7681", letterSpacing: "0.08em", marginBottom: 6 }}>ASSISTANT</div>
            <div style={{
              padding: "14px 18px",
              background: "rgba(255,255,255,0.03)",
              border: "1px solid #21262d",
              borderRadius: "12px 12px 12px 2px",
              display: "flex", gap: 6, alignItems: "center",
            }}>
              {[0, 1, 2].map(i => (
                <div key={i} style={{
                  width: 6, height: 6, borderRadius: "50%",
                  background: "#1f6feb",
                  animation: `pulse 1.2s ease ${i * 0.2}s infinite`,
                }} />
              ))}
              <span style={{ fontSize: 11, color: "#6e7681", marginLeft: 4 }}>retrieving · generating…</span>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div style={{
        padding: "16px 20px",
        borderTop: "1px solid #21262d",
        background: "#161b22",
        flexShrink: 0,
      }}>
        <div style={{ display: "flex", gap: 10 }}>
          <input
            ref={inputRef}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === "Enter" && !e.shiftKey && send()}
            placeholder="Ask about RAG, embeddings, vector search…"
            disabled={loading}
            style={{
              flex: 1, padding: "11px 16px",
              background: "rgba(255,255,255,0.04)",
              border: "1px solid #30363d",
              borderRadius: 8, color: "#c9d1d9",
              fontSize: 13, outline: "none",
              fontFamily: "inherit",
              transition: "border-color 0.2s",
            }}
            onFocus={e => e.target.style.borderColor = "#1f6feb"}
            onBlur={e => e.target.style.borderColor = "#30363d"}
          />
          <button
            onClick={() => send()}
            disabled={!input.trim() || loading}
            style={{
              padding: "11px 20px",
              background: input.trim() && !loading
                ? "linear-gradient(135deg, #1f6feb, #238636)"
                : "rgba(255,255,255,0.04)",
              border: "1px solid transparent",
              borderRadius: 8,
              color: input.trim() && !loading ? "#fff" : "#484f58",
              fontSize: 13, fontWeight: 600,
              cursor: input.trim() && !loading ? "pointer" : "not-allowed",
              fontFamily: "inherit",
              transition: "all 0.2s",
              letterSpacing: "0.04em",
            }}
          >
            SEND →
          </button>
        </div>
        <div style={{ fontSize: 10, color: "#484f58", marginTop: 8, textAlign: "center" }}>
          Answers grounded in {KNOWLEDGE_BASE.length}-document knowledge base · Click sources to expand
        </div>
      </div>
    </div>
  );
}
