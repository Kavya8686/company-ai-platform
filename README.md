# Company AI Assistant

A learning project for a fictional company's HR assistant. It uses fake data
only. The application is being built phase by phase; this baseline includes a
FastAPI health endpoint and a thin Streamlit page for checking the backend.

## Requirements

Python 3.11.

Install the baseline runtime and development packages:

```powershell
python -m pip install fastapi "uvicorn[standard]" httpx pytest ruff streamlit python-dotenv
```

Copy `.env.example` to `.env` and add your Gemini API key before using chat.
Keep real API keys in `.env`; do not commit that file.

## Run

Start the API from the project root:

```powershell
uvicorn app.main:app --reload --env-file .env
```

The health endpoint is available at `http://127.0.0.1:8000/health`.
The chat endpoint accepts `POST /chat` with `{"message": "..."}` and returns
`{"answer": "..."}`.

In another terminal, launch the portal:

```powershell
streamlit run portal/app.py
```

## Validate

```powershell
ruff check .
pytest
```

The GitHub Actions workflow runs lint and tests on pushes and pull requests.

## Planned components

The project will add document RAG, simulated HR MCP tools, access controls,
OAuth, guardrails, caching, routing,
observability, and evaluations in later phases.
