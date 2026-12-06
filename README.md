# Indian History & Web Research Agentic RAG

An end-to-end Agentic Retrieval-Augmented Generation (RAG) system built to answer questions on Mewar and Indian history using curated historical documents, while dynamically routing out-of-domain or real-time queries to live web search.

## Key Features

- **Agentic Query Routing:** Uses LlamaIndex Router Query Engine to decide whether a query should be answered from the local historical knowledge base or routed to Tavily Web Search.
- **Hybrid Retrieval:** Combines dense vector search (Qdrant + `BAAI/bge-base-en-v1.5` / `bge-small-en-v1.5`) with sparse keyword matching (BM25 over serialized nodes) for high recall.
- **Cross-Encoder Reranking:** Refines retrieved chunks using `mixedbread-ai/mxbai-rerank-xsmall-v1` before passing context to the LLM.
- **FastAPI Backend & Streaming UI:** Includes a rate-limited, Redis-cached FastAPI server with token streaming and a clean Streamlit chat interface.
- **Observability & Evaluation:** Integrated with LangFuse for tracing and evaluated across 34 test questions (136 total metric evaluations) using Ragas.

---

## Project Structure

```text
rag_project/
├── app/
│   ├── main.py              # FastAPI server with streaming, Redis caching & rate limiting
│   ├── rag.py               # Hybrid retriever, reranker, and agentic router engine
│   ├── test.py              # Streamlit web interface
│   └── nodes.pkl            # Serialized document nodes for BM25 retrieval
├── Dockerfile               # Container setup for FastAPI deployment
├── .dockerignore            # Excludes secrets and local cache from Docker builds
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## Evaluation (Ragas Metrics)

Evaluated on **34 test questions** across **4 Ragas metrics** (136 total evaluations) against the curated Indian history dataset:

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Faithfulness** | **0.9853** | Answers remain strictly grounded in the retrieved context without hallucination. |
| **Context Recall** | **1.0000** | Hybrid retrieval + reranking successfully captures all relevant ground-truth context. |
| **Answer Relevancy** | **0.9023** | Generated responses directly address the user's query. |
| **Context Precision** | **0.8884** | Relevant chunks are consistently ranked at the top by the cross-encoder reranker. |

---

## Tech Stack

- **Orchestration & Routing:** LlamaIndex
- **LLM & Web Search:** Groq API, Tavily Search API
- **Vector Store & Caching:** Qdrant, Redis
- **Embeddings & Reranker:** HuggingFace (`bge-base-en-v1.5`, `bge-small-en-v1.5`, `mxbai-rerank-xsmall-v1`)
- **Backend & Frontend:** FastAPI, Uvicorn, SlowAPI, Streamlit
- **Observability & Eval:** LangFuse, Ragas

---

## Local Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com<your-username>/<your-repo-name>.git
cd rag_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the root directory and add your API keys:
```env
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
REDIS_URL=your_redis_url
TAVILY_API_KEY=your_tavily_api_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_HOST=https://langfuse.com
```

### 4. Run the application

**Option A: Run the Streamlit UI directly**
```bash
streamlit run app/test.py
```

**Option B: Run the FastAPI server**
```bash
python -m uvicorn app.main:app --reload
```

**Option C: Run via Docker**
```bash
docker build -t history-rag-api .
docker run -d --name rag-container -p 8000:8000 --env-file .env history-rag-api
```
