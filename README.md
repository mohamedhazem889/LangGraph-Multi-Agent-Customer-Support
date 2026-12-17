# SupportAI

An AI-powered customer support demo that drafts policy-aware responses and routes each conversation through human approval. LangGraph coordinates routing, policy and order lookup, response writing, AI review, bounded revisions, and staff approval. A React dashboard provides customer chat and a staff review panel.

## Features

- **Intent routing:** Classifies customer requests and decides when policy or order research is needed.
- **Policy and order lookup:** Retrieves relevant policy text from a local Chroma index and looks up mock orders.
- **Draft review:** Generates a response, checks it with an AI reviewer, and supports feedback-driven revisions.
- **Human approval:** Staff can edit and approve a draft, request revision, or reject it before it is returned.
- **Conversation memory:** SQLite checkpoints retain threads and pending approvals; a SQLite store keeps approved interactions for the demo customer.
- **Customer and staff panels:** React and Vite frontend backed by a FastAPI API.

## Workflow

```mermaid
flowchart TD
    A[Customer message] --> B[Route request]
    B --> C[Retrieve policy and mock order data]
    C --> D[Draft a response]
    D --> E[AI review]
    E -->|Needs work| F[Revise draft]
    F --> E
    E -->|Ready or revision limit reached| G{Staff approval}
    G -->|Edit or revise| D
    G -->|Approve or reject| H[Return decision]
```

## Tech Stack

- Python, FastAPI, and Uvicorn
- LangGraph and LangChain
- Groq API for language models
- Hugging Face sentence-transformers for embeddings
- ChromaDB for policy retrieval
- SQLite for conversation checkpoints and approved interaction memory
- React and Vite

## Getting Started

### Prerequisites

- Python 3.11 or 3.12
- Node.js 20+ and npm
- A [Groq API key](https://console.groq.com/keys)
- Internet access on first backend startup to download the embedding model

### 1. Clone the repository

```bash
git clone https://github.com/mohamedhazem889/LangGraph-Multi-Agent-Customer-Support.git
cd LangGraph-Multi-Agent-Customer-Support
```

### 2. Set up the backend (Windows PowerShell)

From the project root, create a virtual environment and install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
```

Start the backend from the project root:

```powershell
python -m uvicorn backend.main:app --port 8000
```

### 3. Set up the frontend

Open a second terminal at the project root:

```powershell
cd frontend
npm install
npm run dev
```

### 4. Open the application

- Dashboard: http://localhost:5173
- API documentation: http://localhost:8000/docs

The first backend startup downloads the embedding model and indexes the bundled policies. Try asking: `My order 1024 arrived damaged. Can I get a refund?` Review the draft in the staff panel and approve it, edit it, or request a revision. Order `1025` can be used to try tracking. The demo does not issue real refunds or send messages.

## Configuration

Set these optional values in `.env`:

| Variable | Default |
| --- | --- |
| `GROQ_API_KEY` | Required; no default |
| `GROQ_MODEL` | `openai/gpt-oss-20b` |

## Limitations

- This is a local, single-customer demo. The customer and staff panels share a browser, and the app has no authentication or role-based access control.
- Do not deploy it publicly or enter real customer data.
- Order records are mock data bundled in `data/orders.json`; no actual refunds or customer messages are sent.
- Human edits are trusted and are not automatically reviewed again. AI review is advisory, and staff can approve a draft that did not pass review.
- Automatic revisions stop after three drafts, and total drafts are capped at five.
- Long-term memory retrieves recent approved interactions; it is not semantic search.
- Evaluation, observability, and production deployment are not included.
- Keep `.env` and API keys private; never commit credentials.
