# Vertex AI / Gemini playground

Hands-on demos of Google's generative AI stack with the `google-genai` SDK on Vertex AI.

## What's inside

| File | Demo |
|---|---|
| `main.py` | Single-shot generation with a system instruction, a multi-turn chat loop, and **grounding with Google Search** (Gemini answers with live web data) |
| `service/generateContent.py` | Reusable wrapper around `generate_content`: text or image + text input, temperature, top-p, seed, token limit |
| `embeedings.py` | Text **embeddings** and **Vector Search**: encode documents, upload them to Cloud Storage, query the index for nearest neighbours |
| `intro-textemb-vectorsearch-v1.0.0.ipynb` | Notebook walkthrough of embeddings + Vector Search (semantic search, the retrieval half of RAG) |

## Stack

Python · Vertex AI · Gemini 2.5 Pro / Flash · Text Embeddings · Vertex AI Vector Search · Cloud Storage

## Run it

```bash
python -m venv venv && venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp env.schema .env    # fill in your GCP project, location, bucket and index
python main.py
```

Needs a Google Cloud project with the Vertex AI API enabled and a service-account key (`PATH_KEYS_BANK`).
