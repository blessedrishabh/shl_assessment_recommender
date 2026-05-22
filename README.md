# SHL Assessment Recommender

An AI-powered assessment recommendation system that helps users find the right SHL individual-test assessments from a catalog. The system uses LLM-based intent routing and vector retrieval to provide personalized recommendations.

## Overview

The agent follows a conversational workflow:
1. **Route Intent** — Classify user intent (clarify, search, confirm, or out-of-scope)
2. **Retrieve Context** — Fetch relevant assessments from Chroma vector database
3. **Generate Response** — Return recommendations with conversational guidance
4. **Confirm & End** — Close conversation when user accepts recommendations

## Prerequisites

- Python 3.8+
- Google Gemini API key (or alternative LLM provider like Groq)
- Populated Chroma vector database (`./chroma_db/`)

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
echo "GOOGLE_API_KEY=your_api_key_here" > .env
```

## Configuration

Edit `.env` with your API credentials:
```
GOOGLE_API_KEY=your_gemini_api_key
```

**Alternative LLM providers:**
- **Groq** (recommended): Replace `ChatGoogleGenerativeAI` with `ChatGroq` in `agent.py`
- **Mistral**: Use `langchain_mistralai`
- **Local**: Use Ollama with `langchain_ollama`

## Usage

### Start the API Server

```bash
python main.py
```

Server runs on `http://localhost:8000`

### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Chat endpoint
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need assessments for a mid-level Java developer."}]}'
```

### Run Evaluation Suite

```bash
# Basic evaluation
python eval.py

# Verbose output
python eval.py --verbose

# Save JSON report
python eval.py --json-out report.json

# Custom host
python eval.py --base-url http://localhost:8000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health check |
| `/chat` | POST | Submit conversation messages, get recommendations |

### Request Format

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

### Response Format

```json
{
  "reply": "Conversational response",
  "recommendations": [
    {
      "name": "Assessment Name",
      "url": "https://...",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

## Project Structure

```
.
├── agent.py              # Core intent routing & recommendation logic
├── main.py               # FastAPI server
├── embed_and_store.py    # Chroma DB embedding & indexing
├── eval.py               # Evaluation suite (recall, behavior probes)
├── requirements.txt      # Dependencies
└── chroma_db/            # Vector database
```

## Key Components

- **Router** — Classifies intent using LLM (clarify/search/confirm/out-of-scope)
- **Retriever** — Vector search via Chroma using HuggingFace embeddings
- **Agent** — Generates conversational responses with recommendations
- **Evaluator** — Tests recall@10, schema compliance, behavior probes

## Rate Limits

- **Google Gemini (free tier)**: 20 requests/day
- **Groq (free tier)**: 30 requests/minute (recommended)

## Notes

- All recommendation names/URLs must come from catalog context (no hallucinations)
- Supports up to ~8 conversation turns before recommending
- Refines recommendations based on user edits mid-conversation
