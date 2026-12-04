# AI Observability Monitoring Service

This FastAPI proxy records how long model requests take and how many tokens they use when the provider supplies a count. It stores request records and exposes Prometheus metrics at `/metrics`. Use the dummy backend for local tests or Ollama for model inference.

## LLM providers

The service selects an LLM backend via the `LLM_PROVIDER` env var:

| Provider | `LLM_PROVIDER` | What it does |
|---|---|---|
| **Ollama** | `ollama` | Calls a local/remote Ollama server (`/api/generate`) — real model inference. Set `OLLAMA_BASE_URL` if not localhost. |
| OpenAI (stub) | `openai` | Echo stub retained for offline dev. |
| Dummy (default) | `dummy` | Random-suffix stub, no network. |

The proxy calls each provider through the same [`LLMClient`](ai_observability/app/llm/base.py) interface.

## How response checks work

The background evaluator uses word overlap when a reference answer is supplied. Drift checks also compare words against a stored baseline, so a paraphrase can look like drift. These checks are heuristics; selecting Ollama changes the model that answers the request. The evaluator does not call it to grade the answer.
