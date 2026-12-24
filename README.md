# Company AI Assistant

A learning project for a fictional company's HR assistant. It uses fake data
only. The application is being built phase by phase and currently includes a
FastAPI chat endpoint backed by local HR document retrieval, SQLite-backed
accounts, role-based access, and a Streamlit portal.

## Requirements

Python 3.11.

Install the runtime and development packages:

```powershell
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Configure `LLM_API_KEY`, choose a
`DEMO_USERS_PASSWORD` of at least 12 characters, and set `JWT_SECRET_KEY` to a
random value of at least 32 characters. Generate a JWT secret with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

If `.env` already exists, add the new authentication settings to it. Demo
users (`employee`, `manager`, and `hr`) are created on first startup and share
the configured demo password. Passwords are stored as Argon2 hashes. Keep
secrets in `.env`; do not commit or share that file.

Set `LLM_INPUT_USD_PER_MILLION_TOKENS` and
`LLM_OUTPUT_USD_PER_MILLION_TOKENS` to the rates for the configured model to
enable estimated chat costs. Leave them blank to record token counts without
claiming a cost estimate.

## Run

Start the API from the project root:

```powershell
uvicorn app.main:app --reload --env-file .env
```

The health endpoint is available at `http://127.0.0.1:8000/health`.
Sign in with `POST /auth/login` using a demo username and the configured demo
password. The response includes a short-lived JWT. `POST /chat` requires it as
an `Authorization: Bearer <token>` header and returns an `answer` and source
filenames. Retrieval uses the authenticated user's role and the documents'
`allowed_roles` metadata: employees and managers can access general HR
documents, while salary bands are HR-only. When neither a relevant excerpt nor
HR-tool intent is found, the endpoint returns an "I don't know" answer without
calling the LLM.

The chat flow can also call the official MCP SDK server's fictional HR tools.
Employee users can read their own leave balance; managers can read balances
for their own team and view that team's calendar; HR can read any leave
balance. Any authenticated user can create a leave request only for themselves.
The tool records share the configured authentication SQLite database. The
chat flow checks for an explicit request before submitting leave, and tool
authorization is enforced server-side.

Pattern-based input guardrails refuse prompt-injection and system-prompt
disclosure attempts and messages containing Aadhaar or phone-number patterns.
Output guardrails block configured secrets, likely credentials, and
role-restricted employee information. Blocked requests receive a safe refusal;
the audit log records the user, category, and time without storing the prompt.

Build or refresh the local HR document index before using chat, including after
changing document access metadata:

```powershell
python -m scripts.rebuild_rag_index
```

The index is stored in `chroma_db/`. Rebuilding reads only the fictional
documents in `data/docs/` and uses the Gemini API key configured in `.env`.

In another terminal, launch the portal:

```powershell
$env:COMPANY_AI_API_URL = "http://127.0.0.1:8000"
streamlit run portal/app.py
```

The portal provides username/password login and sends the JWT with chat
requests. Google login is disabled by default. To enable it, configure
`GOOGLE_OAUTH_ENABLED=true`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`,
`GOOGLE_REDIRECT_URI`, and `PORTAL_URL` in `.env`; register the exact redirect
URI with Google. Link a verified Google email to an existing account's
`google_email` field in `data/users.sqlite3` before that account can use Google
login. OAuth does not create users or assign roles.

## Observability and evaluations

The API assigns each request an `X-Request-ID` and emits structured JSON
request logs. Request latency, model/token usage, configured cost estimates,
assistant route, retrieval-cache status, guardrail blocks, and errors are
recorded in `data/observability.sqlite3` (override with
`OBSERVABILITY_DATABASE_PATH`). Prompts and answers are not written to this
telemetry database. Authenticated HR users can read aggregate averages and
totals from `GET /metrics`.

Build the local index, start the API with `.env` configured, then run the
38-case golden evaluation set from another terminal:

```powershell
python -m scripts.rebuild_rag_index
python -m evals.run_evals
```

The runner signs in as the demo employee, manager, and HR accounts using
`DEMO_USERS_PASSWORD`. It measures retrieval hit rate, answer keyword
correctness, correct refusals, and role-based access leaks. It prints a
per-case table, writes `evals/report.json`, and exits nonzero when a threshold
fails. Rate thresholds can be adjusted with `--min-retrieval-hit-rate`,
`--min-answer-correctness`, and `--min-correct-refusal-rate`; the default
maximum number of RBAC leaks is zero.

## Validate

```powershell
ruff check .
pytest
```

The GitHub Actions workflow runs lint and tests on pushes and pull requests.

## Security notes

The demo accounts and fictional documents are for local development only.
Use unique passwords, a strong JWT secret, HTTPS, and production-grade account
provisioning before exposing the service to other users. Do not put real HR
data in the repository or demo database. Guardrails are defense-in-depth
checks, not a substitute for authorization or a guarantee against every
unsafe model response.
