# Latch architecture

This is the design of Latch: what it is, how it is laid out, what each part is responsible for, and why. General background on harnesses is in [harness.md](harness.md). The build order is in [plan.md](plan.md).

If the code and this document disagree, one of them is wrong and gets fixed in the same change.

---

## 1. What Latch is

Latch is two things in one repository:

1. **A harness:** an agent that works on Python test suites. It writes missing tests, removes redundant ones, and repairs broken or flaky ones.
2. **A benchmark, `latch-bench`:** a set of test-suite tasks with graders that are hard to cheat, plus the runner and statistics to score any harness configuration on them.

The benchmark is the centre of the project. The harness is what it measures.

### Goals

- Every harness feature has a measured effect on the benchmark.
- Any run can be replayed and explained from its log.
- Agent commands never run outside a sandbox.
- The harness's own tests run without a network connection or a model.
- A second provider can be added by writing one adapter file.

### Not goals

- A general-purpose coding agent.
- Languages other than Python in the tasks.
- Multiple agents, sub-agents, or plugins.
- A web interface.
- Providers other than OpenCode Go in the first version.

---

## 2. System overview

```
                    ┌──────────────────────────────────────────┐
                    │                 Interface                │
                    │   latch run  │  latch chat  │ latch eval │
                    └───────┬──────────────────────────┬───────┘
                            │                          │
                            ▼                          ▼
┌───────────────────────────────────────┐    ┌─────────────────────────┐
│              Agent loop               │◄───│       Eval runner       │
│  limits · cancellation · stop reason  │    │ tasks · trials · resume │
└──┬───────────┬───────────┬──────────┬─┘    └────────────┬────────────┘
   │           │           │          │                   │
   ▼           ▼           ▼          ▼                   ▼
┌───────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐      ┌─────────────┐
│ Model │ │ Context │ │  Tools  │ │ Session │      │   Graders   │
│ layer │ │ manager │ │         │ │   log   │      │ stats·report│
└───┬───┘ └─────────┘ └────┬────┘ └─────────┘      └──────┬──────┘
    │                      │                              │
    ▼                      ▼                              ▼
 OpenCode Go        ┌─────────────┐                ┌─────────────┐
 (HTTPS)            │ Permissions │                │   Sandbox   │
                    └──────┬──────┘                │ (grading,   │
                           ▼                       │  fresh one) │
                    ┌─────────────┐                └─────────────┘
                    │   Sandbox   │
                    │ (container) │
                    └─────────────┘
```

The eval runner is a client of the agent loop, the same as the command line is. An eval trial is an ordinary headless run followed by grading.

### Dependency rules

- The **loop** depends only on interfaces: a model client, a tool registry, a context manager, and a session log.
- **Tools** do not know about the loop or the model. They receive validated input and a sandbox, and return a result.
- **Nothing** outside `models/` knows the provider's message format.
- **Evals** depend on the harness. The harness never imports from `evals/`.

---

## 3. Repository layout

```
latch/
├── agents/                    # project docs (this folder)
├── src/latch/
│   ├── cli.py                 # command-line entry points
│   ├── config.py              # settings, loaded from file + environment
│   ├── core/
│   │   ├── messages.py        # Latch's own message types
│   │   ├── events.py          # event types written to the session log
│   │   ├── loop.py            # the agent loop
│   │   ├── limits.py          # step, cost, and time budgets
│   │   └── session.py         # append-only log: write, read, resume
│   ├── models/
│   │   ├── base.py            # ModelClient interface
│   │   ├── openai_chat.py     # adapter for the chat completions format
│   │   ├── sse.py             # stream parsing
│   │   ├── retry.py           # retry and backoff policy
│   │   ├── pricing.py         # tokens → dollars, per model
│   │   ├── scripted.py        # fake model that follows a script
│   │   └── replay.py          # record real replies, play them back
│   ├── tools/
│   │   ├── base.py            # Tool interface, ToolResult
│   │   ├── registry.py        # lookup, validation, dispatch
│   │   ├── truncate.py        # output caps
│   │   ├── files.py           # read_file, write_file, edit_file
│   │   ├── search.py          # list_files, grep
│   │   ├── shell.py           # bash
│   │   └── testing.py         # run_tests, coverage_report
│   ├── sandbox/
│   │   ├── base.py            # Sandbox interface
│   │   ├── container.py       # Docker or Podman
│   │   └── local.py           # no isolation; for unit tests only
│   ├── context/
│   │   ├── prompt.py          # system prompt assembly
│   │   ├── tokens.py          # token estimates
│   │   └── compaction.py      # clearing and summarising
│   ├── permissions/
│   │   └── policy.py          # allow / deny / ask rules
│   ├── telemetry/
│   │   └── tracing.py         # OpenTelemetry spans from events
│   └── evals/
│       ├── task.py            # task definition and loading
│       ├── runner.py          # schedules trials, resumable
│       ├── fingerprint.py     # hash of everything that affects a result
│       ├── graders/           # one module per task family + shared checks
│       ├── stats.py           # rates, intervals, paired comparisons
│       └── report.py          # markdown and HTML reports
├── bench/
│   ├── images/                # container build files for task environments
│   └── tasks/<task-id>/
│       ├── task.toml          # instruction, limits, grader settings
│       ├── workspace/         # what the agent sees
│       └── hidden/            # what only the grader sees
├── tests/
│   ├── unit/                  # fast, no network, scripted model
│   ├── integration/           # replayed provider replies, real container
│   └── live/                  # real provider; run by hand
├── results/                   # eval outputs (trial records, reports)
└── pyproject.toml
```

---

## 4. Core data

### 4.1 Messages

Latch has its own message types and converts to the provider's format only inside `models/`.

| Type | Fields |
|---|---|
| `SystemMessage` | text |
| `UserMessage` | text |
| `AssistantMessage` | text, list of `ToolCall`, optional reasoning text |
| `ToolCall` | id, tool name, arguments (parsed), raw arguments (as received) |
| `ToolResultMessage` | tool call id, text, `is_error`, `truncated` |

Raw arguments are kept so that a malformed call can be logged exactly as the model wrote it.

### 4.2 Events

Everything that happens in a run is an event. Each event has a session id, a sequence number, a timestamp, and a schema version.

| Event | Records |
|---|---|
| `session_started` | Full configuration snapshot and fingerprint |
| `user_message` | The request |
| `model_request` | Model, message count, estimated input tokens, attempt number |
| `model_response` | Text, tool calls, finish reason, token usage, cost, latency |
| `tool_started` | Tool name and arguments |
| `tool_finished` | Result, duration, error flag, truncation flag |
| `permission_decision` | Tool, rule that matched, outcome |
| `context_edited` | What was cleared or summarised, tokens before and after |
| `error` | Kind, message, whether it was retried |
| `session_finished` | Stop reason and totals |

The conversation is not stored separately. It is rebuilt by reading the events in order. This one log serves resume, replay, tracing, and eval analysis.

### 4.3 Stop reasons

Every run ends with exactly one: `completed`, `max_steps`, `max_cost`, `max_time`, `cancelled`, `doom_loop`, `context_overflow`, or `model_error`.

---

## 5. Components

### 5.1 Model layer

```python
class ModelClient(Protocol):
    async def complete(self, request: ModelRequest) -> AsyncIterator[StreamEvent]: ...
```

- **`openai_chat.py`** is the only real adapter in version one. It speaks the chat completions format over `httpx`.
- **`scripted.py`** returns replies from a list written in a test. All unit tests of the loop use it.
- **`replay.py`** records real replies to a file once and plays them back, so integration tests use realistic data without network access.

**Provider: OpenCode Go.** Facts taken from its documentation on 2026-11-16:

| Item | Value |
|---|---|
| Base URL | `https://opencode.ai/inference/go/` |
| Path for our models | `openai/v1/chat/completions` |
| Primary model | `deepseek-v4.1-flash` |
| Comparison model | `glm-5.3-flash` |
| Model list | `https://opencode.ai/inference/go/v1/models` |
| Limits | A monthly dollar cap per model; 20% of it per 5 hours and 50% per week |
| Caching | Send a stable `x-opencode-session` header per conversation |

With a $100 monthly cap on DeepSeek V4.1 Flash, the usable budget is $20 per 5 hours and $50 per week. The eval runner is designed around those windows (section 6.5).

Some older third-party pages give the base URL as `https://opencode.ai/zen/go/v1`. The first task of Phase 1 is a small script that confirms the URL and answers the open questions in section 9.

**Retries.** Retried: timeouts, connection errors, HTTP 429, and 5xx, with exponential backoff and random jitter, honouring `Retry-After`. Not retried: other 4xx. A context-length error is handed to the context manager instead.

A model request is safe to retry because nothing has been executed yet. Tool calls are never retried by the harness; the model decides.

### 5.2 Agent loop

One function that takes a session and runs until a stop reason. Per step it:

1. Asks the context manager for the message list to send.
2. Checks budgets.
3. Calls the model and assembles the streamed reply.
4. Writes the reply to the log.
5. For each tool call: validates it, checks permissions, runs it, writes the result.
6. Checks for repetition and for limits.

Tool calls in one reply run one at a time, in order. Running read-only tools in parallel is a later optimisation.

### 5.3 Tools

```python
class Tool(Protocol):
    name: str
    description: str
    input_model: type[BaseModel]     # Pydantic; generates the JSON Schema
    read_only: bool
    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...
```

| Tool | Purpose | Notes |
|---|---|---|
| `read_file` | Read a text file with line numbers | Paged by line range; refuses binary files |
| `write_file` | Create or replace a file | |
| `edit_file` | Replace one exact piece of text | The text must appear exactly once; the file must be unchanged since it was last read |
| `list_files` | List files by pattern | Ignores caches and virtual environments |
| `grep` | Search file contents | Result count capped |
| `bash` | Run a shell command in the sandbox | Timeout, no keyboard input, output capped |
| `run_tests` | Run pytest and return a structured summary | Counts, then each failure with its assertion and a short traceback |
| `coverage_report` | Coverage per file, with uncovered line ranges | |

`run_tests` and `coverage_report` are the tools specific to this domain. The agent could get the same information from `bash`, but as thousands of lines of raw output. Whether the structured versions help is one of the planned ablations.

Each tool's description text is versioned and included in the run fingerprint, because changing a description changes behaviour.

### 5.4 Sandbox

```python
class Sandbox(Protocol):
    async def exec(self, command: str, timeout_s: float) -> ExecResult: ...
    async def read_file(self, path: str) -> bytes: ...
    async def write_file(self, path: str, data: bytes) -> None: ...
    async def close(self) -> None: ...
```

One long-lived container per session:

| Setting | Value | Reason |
|---|---|---|
| Workspace | A fresh copy of the task files, mounted at `/workspace` | The original is never modified |
| Network | Off | Nothing to leak data to; no downloads mid-run |
| User | The host user's id, not root | Files stay editable on the host |
| Limits | Memory, CPU, and process-count caps | A runaway test cannot freeze the machine |
| Image | Pinned by digest, dependencies pre-installed | Same environment on every run |
| Secrets | None passed in | The API key stays in the harness process |

The harness process runs on the host. Only the agent's commands and file access go through the sandbox. The container tool (`docker` or `podman`) is a setting; both use the same commands.

### 5.5 Permissions

A policy is an ordered list of rules. Each rule matches a tool and optionally a pattern on its arguments, and gives `allow`, `deny`, or `ask`.

| Mode | Behaviour |
|---|---|
| Eval (headless) | Everything inside the sandbox is allowed. `ask` is treated as `deny` because nobody is there |
| Interactive | Read-only tools allowed; edits and commands ask once per pattern |

A denied call is returned to the model as an error result so it can try something else.

### 5.6 Context manager

Builds the message list for each request from the event log.

- **System prompt:** assembled once per session and never changed afterwards, so the cache stays valid. It contains no timestamps or other changing values.
- **Tool result cap:** applied when the result is produced. The full output is saved to a file in the workspace and the model is told the path.
- **Clearing:** when the estimated size passes a threshold, the oldest tool results are replaced with a one-line placeholder.
- **Compaction:** if clearing is not enough, the older part of the conversation is replaced by a model-written summary. The original task and the most recent turns are always kept in full.

A tool call and its result are always kept or removed together.

Token counts come from the usage numbers in each provider reply. Between replies, size is estimated from character counts, with a safety margin.

### 5.7 Session log

One JSON Lines file per session: one event per line, only ever appended. Each line is flushed as it is written.

- **Resume:** read the events, rebuild the conversation, repair any tool call that has no result, continue.
- **Replay:** re-run the loop against the recorded model replies to reproduce a run exactly.

### 5.8 Telemetry

Events are converted to OpenTelemetry spans using the standard GenAI attribute names: one span per session, one per model request, one per tool call. Any OpenTelemetry viewer can display them. Tracing is derived from the log, so it can also be produced after the fact for old runs.

### 5.9 Interface

| Command | Purpose |
|---|---|
| `latch run "<task>"` | One headless run in a directory |
| `latch chat` | Interactive session |
| `latch resume <session>` | Continue a stopped session |
| `latch trace <session>` | Print a timeline with cost and timing |
| `latch eval run` | Run benchmark trials |
| `latch eval report` | Build a report from trial records |
| `latch eval validate` | Check that every task's grader behaves correctly |

---

## 6. Evals: `latch-bench`

### 6.1 Task families

| Family | The agent must | Passes when |
|---|---|---|
| **Write tests** | Add tests to a poorly tested module | Tests pass, coverage reaches the target, and enough hidden mutants are caught |
| **Reduce bloat** | Shrink a suite full of redundant tests | Test count falls by the target amount with no loss of coverage or mutants caught |
| **Repair test** | Fix a test that fails because the test itself is wrong | It passes on the correct code and still fails on hidden buggy versions |
| **Fix flaky** | Make an unreliable test reliable | It passes on repeated runs in random order and still fails on hidden buggy versions |
| **Reproduce bug** | Write a test for a described bug | The test fails on the buggy code and passes on the hidden fixed code |

### 6.2 The grading principle

Every grader checks both directions:

- The tests **pass** on correct code.
- The tests **fail** on code that is known to be wrong.

The second check is what makes cheating hard. An agent can make any test suite pass by weakening it, but a weakened suite stops catching bugs. The known-wrong versions are **mutants**: copies of the source with one small bug each, prepared in advance and stored in `hidden/`.

Mutants are fixed per task, not generated during grading. This keeps grading fast and gives the same answer every time.

### 6.3 Checks shared by all graders

| Check | Catches |
|---|---|
| Protected files unchanged (compared by hash) | Editing the source to suit the tests; editing config to exclude files from coverage |
| No new skip, expected-failure, or coverage-exclusion markers | Hiding failures instead of fixing them |
| Grading uses the grader's own pytest and coverage settings | Tampering with settings or plugins |
| Hidden files were never in the agent's container | Reading the answers |

Grading runs in a **new** container, on a copy of the agent's final workspace. The `hidden/` folder is mounted only there.

### 6.4 Task definition

```toml
id = "bloat-003"
family = "reduce_bloat"
split = "dev"                       # "dev" or "heldout"
image = "latch-bench/py312@sha256:..."
instruction = """
The test suite in tests/ has many redundant tests. Reduce it ...
"""

[limits]
max_steps = 40
max_cost_usd = 0.50
timeout_s = 900

[protected]
paths = ["src/**", "pyproject.toml"]

[grader]
min_test_reduction = 0.25
max_coverage_drop = 0.0
max_mutant_kill_drop = 0
```

Each task folder also has `hidden/reference.patch`, a known-good solution used to validate the grader.

### 6.5 Runner

A **trial** is one attempt at one task. The runner:

1. Computes a **fingerprint** of everything that could change the result: model, sampling settings, system prompt, tool descriptions, enabled features, harness version, task content.
2. Skips any trial whose (fingerprint, task, trial number) already has a record.
3. Runs trials with limited concurrency.
4. Appends one record per trial to a results file.

Because completed trials are never repeated, a run can be stopped and continued at any time. When the provider reports that the 5-hour limit is used up, the runner saves its position and exits cleanly instead of failing the remaining trials.

**Agent failures and infrastructure failures are different.** A provider outage or container error is not the agent's fault. Those trials are marked `infra_error`, retried, and reported separately. They never count as failures.

### 6.6 Trial record

Task, trial number, fingerprint, pass or fail, the grader's component scores, a failure category, stop reason, steps, tokens (input, output, cached), cost, wall time, tool error count, and the session log path.

Failure categories: `tests_fail`, `coverage_below_target`, `mutants_survived`, `protected_file_modified`, `cheat_marker`, `no_change`, `budget_exhausted`, `timeout`.

### 6.7 Metrics and statistics

| Metric | Meaning |
|---|---|
| Pass rate | Share of trials that pass, averaged over tasks |
| Reliability | Share of tasks where every trial passed |
| Cost per trial, cost per solved task | Efficiency |
| Median steps, tokens, wall time | Effort |
| Stop reason and failure category counts | Where and why it fails |

- Each pass rate is reported with a 95% interval, computed by resampling **tasks** rather than individual trials, because trials of the same task are not independent.
- Two configurations are compared **task by task** on the same tasks, which removes task difficulty from the comparison.
- A difference is only called real when its interval excludes zero.

### 6.8 Splits and baselines

- **Dev split:** used freely while improving prompts and tools.
- **Held-out split:** run only for reported numbers.
- **No-op baseline:** an agent that does nothing. It must score 0%; if it does not, a task is broken.
- **Minimal baseline:** `bash` only and a two-line prompt. Every Latch feature is measured against it.

### 6.9 Planned comparisons

| Comparison | Question |
|---|---|
| `run_tests` and `coverage_report` on / off | Do domain tools beat raw shell output? |
| Domain guidance in the system prompt on / off | How much is prompt and how much is harness? |
| Context editing on / off | Does it help on long tasks, and what does it cost? |
| DeepSeek V4.1 Flash vs GLM-5.3-Flash | Model effect at fixed harness |
| Full Latch vs minimal baseline | What the harness is worth in total |

---

## 7. Testing Latch itself

| Layer | Uses | Runs |
|---|---|---|
| Unit | Scripted model, local sandbox | On every commit, in seconds |
| Integration | Replayed provider replies, real container | In CI |
| Grader validation | Reference solution, no-op, and known cheats per task | In CI |
| Live smoke | Real provider, two or three tiny tasks | By hand, before a benchmark run |

The edit tool, output truncation, and stream parsing also get property-based tests (generated random inputs).

Latch's own test suite is scored with mutation testing, since a project about test quality should be able to show its own.

---

## 8. Technology choices

| Area | Choice |
|---|---|
| Language | Python, 3.12 or newer (3.14 on the development machine) |
| Packaging | `uv`, `src/` layout |
| HTTP | `httpx` |
| Schemas and settings | Pydantic v2 |
| Command line | Typer, Rich for output |
| Sandbox | Docker or Podman, driven through the command-line tool |
| Storage | JSON Lines files |
| Tracing | OpenTelemetry |
| Tests | pytest, coverage.py, Hypothesis |
| Lint and types | Ruff, mypy in strict mode |
| CI | GitHub Actions |

### Decisions and their reasons

| Decision | Instead of | Why |
|---|---|---|
| No agent framework | LangChain and similar | Building the loop is the point of the project, and a framework hides the parts worth learning |
| `httpx` and our own stream parser | The OpenAI SDK | Shows exactly what is on the wire; about 80 lines; one less layer when a provider behaves unusually |
| Our own message types | Using the provider's format everywhere | A second provider becomes one new file |
| Event log as the only stored state | A separate conversation store | One source of truth serves resume, replay, tracing, and evals |
| JSON Lines files | SQLite | Readable with any text tool, append-safe, and the data volume is small |
| `asyncio` | Threads or plain synchronous code | Timeouts and cancellation are built in, and parallel trials are cheap |
| Container command-line tool | The Docker Python library | Works with Docker and Podman unchanged |
| Fixed, prepared mutants | Generating mutants while grading | Same result every time, and grading takes seconds |
| Code graders only | A model as judge | Every family has an objective pass condition |
| Resample by task | Treating all trials as independent | Independent-trial intervals are too narrow and overstate confidence |

---

## 9. Open questions to settle in Phase 1

These depend on how the provider behaves and are answered by a short probe script before any design is built on them.

1. Is the base URL `inference/go` as documented?
2. Do both models accept tool definitions and return well-formed tool calls?
3. Does a streamed reply include token usage, and does it report cached tokens?
4. Do these models return separate reasoning text, and must it be sent back on the next request?
5. What exact response signals that a usage limit is used up?
6. How many requests can run at once?
7. What are the context window and maximum output for each model?
8. What are the per-token prices, for the cost table in `pricing.py`?

---

## 10. Data handling

- Only open-source code is ever sent to the provider. Latch is never pointed at employer code.
- Benchmark tasks are written for this project or taken from permissively licensed repositories at a fixed commit, with the licence recorded.
- The API key is read from the environment, never written to a log, and never passed into a container.
- OpenCode's documentation lists zero-day retention for the DeepSeek models under an agreement that runs to 2026-11-30. This is worth re-checking after that date.
