# Agent Harness

A from-scratch harness for tool-calling AI agents, and DevPilot, a multi-agent developer assistant built on it.

The **harness** is everything around the model: the agent loop, tool registry, permissions, context management, tracing, and the LLM client. It uses no agent framework. **DevPilot** is the application on top: a request comes in, a router picks a specialist agent, and that agent completes the task by calling tools in a loop.

| Agent | Example request | Tools | Evaluated on |
|---|---|---|---|
| Coding | "Fix the failing tests in `gcd`" | read file, edit file, run tests in a sandbox | [QuixBugs](https://github.com/jkoppel/QuixBugs): 40 programs, one defect each |
| Data | "Which country has the most customers?" | SQLite tools served by an **MCP server** | Chinook store database, 36 questions with reference SQL |
| Review | "Review `quicksort` and point at the bug" | read file, report finding | QuixBugs, where the defect line is known |

## Architecture

```mermaid
flowchart TD
    U[Developer request] --> R[Router]
    G[(Agent registry)] -.-> R
    R --> C[Coding agent]
    R --> D[Data agent]
    R --> V[Review agent]
    C --> H[Shared harness: agent loop, tool registry, permissions, context manager, tracing]
    D --> H
    V --> H
    H --> L[LLM API, any OpenAI-compatible provider]
    H --> M[MCP server: read-only SQLite tools]
    H --> S[Sandbox: temp folder, path confinement, timeout]
    M --> DB[(SQLite)]
```

## The harness

An agent here is a system prompt plus a list of allowed tools. The harness is everything else:

- **Agent loop.** Calls the model, runs the tool it asks for, returns the result, repeats. Invalid JSON, unknown tools, bad arguments, tool exceptions, and repeated calls all become error messages the model can act on, not crashes.
- **Tool registry.** Each tool has a description, a JSON Schema, and a risk level. An agent sees only the tools it is given.
- **Permissions.** Argument validators (for example "edits may only touch the program file", "SQL must be a single SELECT") plus an allow, ask, or deny policy per tool or risk level.
- **Context manager.** Clips long tool outputs and stubs out old ones when the conversation exceeds a token budget.
- **Tracing.** Every model call and tool call is recorded as a JSON line with timing and token counts.
- **LLM client.** Standard-library HTTP against any OpenAI-compatible endpoint, with rate limiting, retries with backoff, and a record-and-replay cache that makes evaluations repeatable.

## The MCP server

`db_server.py` is an MCP server written directly against the protocol (JSON-RPC 2.0 over stdio, standard library only). It exposes four tools: `list_tables`, `describe_table`, `sample_rows`, and `run_query`.

Writes to the database are prevented by three independent layers:

1. a harness-side validator that rejects non-SELECT SQL before it is sent,
2. the server's own statement check,
3. a read-only SQLite connection.

The third layer matters: `WITH t AS (SELECT 1) DELETE FROM Customer` starts with `WITH` and passes a text check, and the read-only connection stops it. The server also limits results to 50 rows and interrupts queries after 3 seconds.

The hand-written server was checked against the official MCP Python SDK client, which lists and calls its tools successfully.

## Results

### Verified without a model

These checks drive the real harness, tools, sandbox, and MCP server with a scripted stand-in for the model. They run in `selftest.py` and in CI.

| Check | Result |
|---|---|
| Coding oracle: known fix applied through the agent's tools | 40 of 40 programs fixed |
| Buggy programs before any fix | 0 pass their tests |
| Data oracle: reference SQL through the MCP server | 36 of 36 strict matches |
| Review oracle: known defect line reported | 40 of 40 hits |
| Review chance level (a random code line) | 12% |
| Rule router on the 50-request golden set | 92% |
| Edits to test files | blocked by the permission validator |
| Write attempts through MCP | refused at all three layers |

The oracles establish that every task is solvable through the tools and that scoring is exact, so a failure in a model-based run is attributable to the model.

### Model-based results

These depend on the model used. Run `AgentHarness.ipynb` with an API key, then fill this table from `results.json`.

Model: _fill in_

| Evaluation | System | Result |
|---|---|---|
| Bug fixing (QuixBugs) | Single-shot | _fill in_ |
| | Single-shot + test output | _fill in_ |
| | Agent loop | _fill in_ |
| SQL questions (Chinook) | Single-shot with full schema | _fill in_ |
| | Agent via MCP tools | _fill in_ |
| Code review (QuixBugs) | Review agent, exact line | _fill in_ |
| Routing (50 requests) | LLM router | _fill in_ |

## Design decisions

| Decision | Alternative | Reason |
|---|---|---|
| No agent framework | LangGraph, an agent SDK | To control and understand each mechanism. The loop is about 60 lines. |
| One shared harness | A separate program per agent | Permissions, tracing, and context handling are written and tested once. |
| Errors returned to the model | Raise exceptions | Models produce bad tool calls routinely. Feedback lets the run recover. |
| Rules enforced in validators | Instructions in the prompt | A prompt is a request. A validator is a guarantee. |
| Exact-text file edits | Whole-file rewrites, line-number edits | Small, checkable, and they fail loudly when ambiguous. |
| The harness decides success | Trust the model's final message | The model's claim and the test result can differ. |
| Database tools behind MCP | In-process functions | The server owns the connection and enforces read-only access for any client. |
| Coding tools in-process | A second MCP server | Their lifetime is tied to a per-task sandbox the harness creates and destroys. |
| Terminal tool for review findings | Parse free text | A structured, validated result that code can use and score. |
| Deterministic context compaction | LLM summarization | No extra calls and nothing invented, at the cost of detail. |
| Record and replay of model replies | Call the model every time | Repeatable evaluations and no wasted quota on free tiers. |
| Scripted oracles in CI | Model calls in CI | Fast, free, no secrets, and harness bugs are separated from model behavior. |

## Repository layout

| Path | Purpose |
|---|---|
| `AgentHarness.ipynb` | The full project: explanations, code, evaluations, and the cells that generate the files below |
| `devpilot.py` | Harness and agents as a module (generated from the notebook's `# export` cells) |
| `db_server.py` | MCP server for SQLite |
| `app.py` | FastAPI service |
| `selftest.py` | Offline self-test, run by CI |
| `evals/sql_golden.json` | 36 questions with reference SQL |
| `evals/routing_golden.json` | 50 routing cases |
| `evals/baseline.json` | Rule-router accuracy the self-test enforces |
| `results.json` | Numbers from the latest notebook run |
| `.github/workflows/selftest.yml` | CI workflow |

## Running it

**Google Colab (recommended).**

1. Upload `AgentHarness.ipynb`.
2. Create an API key with any provider that offers an OpenAI-compatible API with tool calling. Several have free tiers. A local Ollama server also works.
3. In Colab, open the key icon (Secrets), add `LLM_API_KEY`, and allow notebook access.
4. In section 0.1, check `LLM_BASE_URL` and `LLM_MODEL` match your provider.
5. Run all cells. Without a key, the offline checks still run and the model-based cells are skipped.

`N_TASKS` in section 0.1 limits each evaluation to a few tasks on the first run. Raise it, or set it to `None` for the full sets. Model replies are cached in `llm_cache/`, so re-runs are free.

**Locally.**

```bash
git clone https://github.com/geagrawal/agent-harness.git
cd agent-harness
pip install -r requirements.txt jupyter
export LLM_API_KEY=...
export LLM_MODEL=...
export LLM_BASE_URL=...
jupyter notebook AgentHarness.ipynb
```

Add to `.gitignore`:

```
data/
llm_cache/
traces/
__pycache__/
.venv/
```

**Self-test (no model needed).**

```bash
python selftest.py
```

**API.**

```bash
uvicorn app:app --port 8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"request": "Which country has the most customers?"}'
```

**Using the MCP server from another client.**

```bash
python db_server.py data/chinook.sqlite
```

It speaks MCP over stdio, so any MCP client can launch it with that command.

## Limitations

- **Small benchmarks.** QuixBugs programs are short single files with one-line defects. The SQL set is 36 questions over one small database, written for this project, so its numbers are not comparable with published benchmarks.
- **Results depend on the model.** `results.json` records the model name with every run.
- **The sandbox is not a security boundary.** It confines file paths and time, not network, memory, or system calls.
- **Execution-based SQL scoring** marks a correct answer to a reasonable alternative reading of a question as wrong.
- **Sequential tool calls,** no streaming, and one in-process MCP server in the API.
- **The self-test cannot detect prompt regressions.** Those need the model-based evaluations re-run.

## Next steps

- Scale the data agent to the BIRD Mini-Dev databases.
- Run code in a container, and extend the coding agent to multi-file repositories with a code search tool.
- Hand the review agent's finding to the coding agent and measure whether the pair beats the coding agent alone.
- Compare LLM summarization with deterministic compaction on long tasks.
- Connect the `ask` permission decision to a human approval step in the API.

## Data

- QuixBugs: [github.com/jkoppel/QuixBugs](https://github.com/jkoppel/QuixBugs)
- Chinook database: [github.com/lerocha/chinook-database](https://github.com/lerocha/chinook-database)

See each repository for its license.
