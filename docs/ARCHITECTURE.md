# Architecture

The project separates the employee-facing portal from the backend API:

- `portal/` contains the Streamlit interface and calls the API over HTTP.
- `app/` contains the FastAPI application and will host the assistant services.
- `data/docs/` will contain fictional HR documents for retrieval; never put
  real company or employee data there.
- `tests/` contains automated checks. Tests must not call a live LLM.
- `evals/` will contain a small, fake-data evaluation set and runner.

The initial API exposes `GET /health`. Planned services such as LLM access,
RAG, MCP tools, security, caching, and observability will be added in their
respective phases.

## Trust boundaries

The portal is a client of the API, not an authorization boundary. The backend
must enforce identity, role-based access, and tool restrictions before
handling employee requests or returning data. Credentials belong in ignored
environment configuration and must never be logged.
