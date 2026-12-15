# OptiLearn

A retrieval-augmented study assistant. Upload course PDFs, ask questions, and get
answers grounded in the material with page-level citations.

```
[PDF Upload] -> [Text layer?] --no--> [RapidOCR] --+
                     |yes                          |
                     +----------------------------> [Chunk] -> [Embed] -> [Vector Store]
                                                                                |
[Student Question] -> [Embed Query] -> [Retrieve Top Chunks] -> [LLM + Context] -> [Answer + Citation]
```

## Stack

| Layer | Choice |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (LCEL) |
| Embeddings | Google AI Studio - `models/gemini-embedding-001` |
| Chat | Groq - `openai/gpt-oss-120b` (free tier) |
| Vector store | Pinecone serverless |
| PDF parsing | `pypdf` text layer |
| OCR | RapidOCR (ONNX) for scanned/image pages |
| Config | `pydantic-settings` + `.env` |

Embeddings and generation are deliberately split: Groq serves fast, free chat
inference but does not host an embedding model, so vectors come from Google AI
Studio.

## Quickstart

Requires Python 3.12+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add your keys to `.env` (already created, gitignored):

```dotenv
GOOGLE_API_KEY=...        # https://aistudio.google.com/apikey
GROQ_API_KEY=...          # https://console.groq.com/keys
PINECONE_API_KEY=...      # https://app.pinecone.io/
```

Then start the app:

```bash
streamlit run app.py
```

Open http://localhost:8501. Use the sidebar to upload one or more PDFs, click
**Index uploads**, and ask a question in the chat box.

## CLI ingestion

The UI is optional; you can index files headlessly:

```bash
python scripts/ingest.py data/raw/lecture-01.pdf
python scripts/ingest.py data/raw/*.pdf
```

The script prints pages/chunks per file and exits non-zero if any file fails.
Files added via the Streamlit uploader are also saved to `data/raw/`.

## Project layout

```
.
├── app.py                      # streamlit run app.py
├── .env.example                # committed template
├── .env                        # your keys (gitignored)
├── requirements.txt
├── pyproject.toml              # ruff + pytest config
├── data/raw/                   # uploaded PDFs (gitignored)
├── scripts/ingest.py           # headless ingestion
├── optilearn/
│   ├── config.py               # Settings from env/.env
│   ├── embeddings.py           # Gemini doc/query embedding pair
│   ├── vectorstore.py          # Pinecone index lifecycle + store factory
│   ├── ingest/
│   │   ├── loader.py           # PDF -> pages, routes image pages to OCR
│   │   ├── detect.py           # text-vs-image page classification
│   │   ├── ocr.py              # RapidOCR + PDFium rasterisation
│   │   ├── splitter.py         # recursive chunking
│   │   └── pipeline.py         # parse -> chunk -> embed -> upsert
│   ├── rag/
│   │   ├── prompts.py          # grounded, cited prompt
│   │   ├── context.py          # numbered context + citation objects
│   │   └── chain.py            # retrieve -> prompt -> Groq -> answer
│   └── ui/streamlit_app.py     # upload, chat, source display
└── tests/                      # offline unit tests
```

## How it works

**Ingestion.** Each PDF is parsed page by page with `pypdf`. Every page is then
classified: if it yields fewer than `OCR_MIN_TEXT_CHARS` non-whitespace
characters, it is treated as an image (a scanned slide or photo) and that page
alone is rasterised with PDFium at `OCR_DPI` and passed through RapidOCR. The
decision is per page, so a handout that mixes typed notes with photographed
slides is handled in one pass without OCRing text that is already there.

Pages are split with `RecursiveCharacterTextSplitter` (default 1000 characters,
150 overlap) using separators tuned for prose. Every chunk carries flat
metadata:

| Field | Purpose |
|---|---|
| `doc_id` | SHA-256 of the file contents; also used to replace stale chunks |
| `source` | Original filename |
| `page` | One-based page number (`0` when unknown) |
| `chunk_index` | Position within the document |
| `doc_kind` | `text`, `image`, or `mixed` for the whole file |
| `extraction` | How the page's text was obtained: `text`, `ocr`, or `empty` |

Chunks are upserted in batches of 100 under deterministic IDs
(`<doc_id>-00000`). Re-indexing a changed file first deletes all chunks with the
same `doc_id`, so old revisions cannot linger. Embeddings are generated with
`RETRIEVAL_DOCUMENT`; queries use `RETRIEVAL_QUERY` (see `DualTaskEmbeddings`).

**Retrieval and answer.** The question is embedded with the query task type, the
top-k chunks are fetched from the configured namespace, and the chunks are
numbered `[1] .. [k]` in the prompt. Groq is instructed to answer only from that
context and to cite the numbers it used. The UI renders the same numbering
alongside filename, page, and a text snippet, so answers can be checked.

## Configuration

All settings live in `.env` and are read by `optilearn/config.py`.

| Variable | Default | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | - | Required for embeddings |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Changing it changes vector size |
| `EMBEDDING_DOCUMENT_TASK_TYPE` | `RETRIEVAL_DOCUMENT` | Blank disables the task type |
| `EMBEDDING_QUERY_TASK_TYPE` | `RETRIEVAL_QUERY` | Blank disables the task type |
| `GROQ_API_KEY` | - | Required for answers |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Any Groq chat model |
| `LLM_TEMPERATURE` | `0.2` | Lower is more extractive |
| `PINECONE_API_KEY` | - | Required |
| `PINECONE_INDEX_NAME` | `optilearn` | Created automatically on first ingest |
| `PINECONE_NAMESPACE` | `default` | Isolates datasets inside one index |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Serverless placement |
| `PINECONE_DIMENSION` | auto | Inferred from the embedding model when blank |
| `PINECONE_METRIC` | `cosine` | Must match how the index was created |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `TOP_K` | `4` | Retrieved chunks per question |
| `OCR_ENABLED` | `true` | OCR image-only pages |
| `OCR_MIN_TEXT_CHARS` | `40` | Pages below this many characters are treated as images |
| `OCR_DPI` | `200` | Rasterisation resolution; higher is more accurate but slower |

## Pinecone notes

- The index is **created on first ingest**, with its dimension probed from the
  embedding model (3072 for `gemini-embedding-001`). Creation can take up to a
  minute, which is why ingestion waits for the index to report ready.
- An index's dimension is permanent. If you switch embedding models, point
  `PINECONE_INDEX_NAME` at a new index (or delete the old one); the app raises a
  clear `IndexDimensionMismatch` instead of failing mid-upsert.
- **Reset knowledge base** in the sidebar deletes every record in the configured
  namespace only.
- `pinecone` is pinned below 8.0 because `langchain-pinecone` 0.2.x caps it
  there. Relax the pin when a newer `langchain-pinecone` supports `pinecone>=8`.
- Pinecone's free Starter tier allows one serverless index, which is all this
  project needs.

## Development

```bash
ruff check .          # lint
pytest                # 30 unit tests, no network or API keys required
pytest -m integration # real RapidOCR pass over a generated scanned page
```

Tests cover chunking, citation formatting, PDF metadata, page classification,
OCR routing, config parsing, and a Streamlit smoke test of the missing-keys
screen. Anything calling Gemini, Groq, or Pinecone is intentionally left out of
the default suite. OCR models ship inside the `rapidocr` wheel, so the
integration test needs no model download.

## OCR notes

- RapidOCR bundles its ONNX models; there is no Tesseract or other system
  package to install.
- The engine loads once per process (~2 s) and then runs roughly 1-2 s per page
  at 200 DPI on CPU. Expect the first scanned upload to feel slower.
- OCR text is inserted into the normal chunk/embed pipeline, so citations and
  retrieval behave exactly like text PDFs.
- Very low-quality scans may yield little text. Raising `OCR_DPI` to 300 helps
  at the cost of speed.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Add your API keys to `.env`" | Fill in the three keys, restart Streamlit |
| `IndexDimensionMismatch` | Change `PINECONE_INDEX_NAME` or delete the index |
| "No extractable text" | OCR found nothing - raise `OCR_DPI`, or check `OCR_ENABLED` |
| OCR is slow | Lower `OCR_DPI` (150) or set `OCR_ENABLED=false` for text-only PDFs |
| Empty answers | Index a PDF first; the UI says so when the namespace is empty |
| Groq rate limit | Wait, or switch `LLM_MODEL` to `llama-3.1-8b-instant` |

## Roadmap

- Hybrid search (dense + BM25) and a reranker
- Conversation memory and follow-up question rewriting
- Retrieval evaluation set with recall@k scoring
- Multi-course namespaces and a course picker
- Auth, deployment, and per-user quotas
