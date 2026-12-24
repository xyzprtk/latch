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
- A web interface or hosted service in the first version; see section 11.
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
- **Evals** depend on the harness. Harness library modules never import from `latch_bench/`; the command-line entry point is the composition root that wires both packages together.

---

## 3. Repository layout

```
latch/
├── agents/                    # project docs (this folder)
├── scripts/
│   └── probe_provider.py      # checks provider facts in section 9
├── src/latch/
│   ├── cli.py                 # command-line entry points
│   ├── config.py              # settings, loaded from file + environment
│   ├── core/
│   │   ├── messages.py        # Latch's own message types
│   │   ├── events.py          # event types written to the session store
│   │   ├── loop.py            # the agent loop
│   │   ├── limits.py          # step, cost, and time budgets
│   │   ├── migrations.py      # SQLite schema migrations
│   │   ├── sqlite_connection.py
│   │   └── session.py         # SQLite event store: write, read, repair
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
│   │   ├── echo.py            # trivial tool proving the tool path
│   │   ├── truncate.py        # output caps
│   │   ├── files.py           # read_file, write_file, edit_file
│   │   ├── search.py          # list_files, grep
│   │   ├── shell.py           # bash
│   │   └── testing.py         # run_tests, coverage_report
│   ├── sandbox/
│   │   ├── base.py            # Sandbox interface and path safety
│   │   ├── container.py       # Docker or Podman
│   │   ├── local.py           # no isolation; for unit tests only
│   │   └── workspace.py       # session copy, diff, explicit apply
│   ├── context/
│   │   ├── prompt.py          # system prompt assembly
│   │   ├── tokens.py          # token estimates
│   │   └── compaction.py      # clearing and summarising
│   ├── permissions/
│   │   └── policy.py          # allow / deny / ask rules
│   └── telemetry/
│       └── tracing.py         # OpenTelemetry spans from events
├── src/latch_bench/
│   ├── task.py                # task definition and loading
│   ├── fingerprint.py         # harness, task, image hashes and dirty flag
│   ├── grader.py              # isolated grader and the five task families
│   ├── runner.py              # trials, configurations, resume, records
│   ├── stats.py               # rates, task bootstrap intervals, paired stats
│   ├── report.py              # markdown reports
│   └── validate.py            # grader validation and known cheats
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
| `session_started` | Exact system prompt, tool definitions and schemas, configuration snapshot, and fingerprint |
| `user_message` | The request, and whether a human or the harness wrote it |
| `model_request` | Model, message count, estimated input tokens, attempt number |
| `model_response` | Text, reasoning text, tool calls (including raw arguments), finish reason, token usage, cost, latency |
| `tool_started` | Tool call id, name, raw and parsed arguments |
| `tool_finished` | Tool call id, name, result, duration, error and truncation flags |
| `permission_decision` | Tool, rule that matched, outcome |
| `context_edited` | What was cleared or summarised, tokens before and after |
| `error` | Kind, message, whether it was retried |
| `session_finished` | Stop reason and totals |

The conversation is not stored separately. It is rebuilt by reading the events in order. This one log serves resume, replay, tracing, and eval analysis. The exact prompt, tool definitions, reasoning text, and raw arguments are stored because replay must reconstruct what was actually sent and received, even after the code has changed.

### 4.3 Stop reasons

Every run ends with exactly one: `completed`, `max_steps`, `max_cost`, `max_time`, `cancelled`, `doom_loop`, `context_overflow`, `model_error`, or `infra_error`.

`infra_error` means the harness could not continue because of the environment (a provider outage, a dead container): it is not an agent failure. The eval runner records such a trial as `infra_error`, retries it later, and never counts it as an agent failure. How the other stop reasons map to trial outcomes is in section 6.6.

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

**Provider: OpenCode Go.** Facts were re-checked on 2026-12-23 by `scripts/probe_provider.py` (section 9):

| Item | Verified value |
|---|---|
| Base URL | `https://opencode.ai/inference/go/openai/v1` |
| Chat endpoint | `/chat/completions` |
| Primary model | `deepseek-v4.1-flash` |
| Comparison model | `glm-5.3-flash` |
| Model list | `https://opencode.ai/inference/go/v1/models` |
| Usage endpoint | `https://opencode.ai/inference/go/v1/usage` |
| Context / max output | DeepSeek: 1,000,000 / 384,000. GLM: 1,000,000 / 131,072 |
| Prices per 1M tokens (input / cached read / output) | DeepSeek: $0.15 / $0.003 / $0.60. GLM: $0.15 / $0.03 / $0.50 |
| Peak pricing | DeepSeek list price doubles on weekdays 01:00-04:00 and 06:00-10:00 UTC |
| Included monthly usage | $100 DeepSeek, $60 GLM; 5-hour limit is 20% and weekly limit is 50% of the monthly allowance; weekly resets Monday 00:00 UTC |
| Caching | A stable `x-opencode-session` header per conversation |

A stream sends usage in its final chunk when `stream_options.include_usage` is set. Usage includes `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`, plus `opencode.list_cost` and `allowance`. The plain `cost` field is 0 under a Go subscription, so Latch records `opencode.list_cost` as its cost and falls back to `pricing.py` when a reply gives no cost. The fallback uses base prices and does not apply DeepSeek's peak multiplier; the provider-reported list cost does.

Both models stream tool call fragments and return a separate `reasoning_content` field. A tool round trip succeeded both with and without `reasoning_content` sent back, so Latch stores reasoning text in the log and omits it from the next wire request.

**Retries.** Retried: timeouts, connection errors, HTTP 429 rate limits, and 5xx, with exponential backoff and random jitter, honouring `Retry-After`. Not retried: other 4xx. A 429 is classified as an OpenCode Go usage limit when its body looks like an allowance or subscription limit, or when the usage endpoint reports a `rate-limited` meter. That raises `UsageLimitError` so the eval runner can pause. The live limit was not hit during the probe, so the 429 body itself was not observed; the usage endpoint is the documented reliable signal. A context-length error is handed to the context manager instead.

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
| `coverage_report` | Branch coverage per file, with uncovered line ranges | |

`run_tests` and `coverage_report` are the tools specific to this domain. The agent could get the same information from `bash`, but as thousands of lines of raw output. Whether the structured versions help is one of the planned ablations.

All filesystem tools resolve paths inside the sandbox and access files only through the `Sandbox` interface. They never read or write host paths directly, even for the session workspace copy.

Each tool's description text is versioned and included in the run fingerprint, because changing a description changes behaviour.

### 5.4 Sandbox

```python
class Sandbox(Protocol):
    async def exec(self, command: str, timeout_s: float) -> ExecResult: ...
    async def read_file(self, path: str) -> bytes: ...
    async def write_file(self, path: str, data: bytes) -> None: ...
    async def close(self) -> None: ...
```

One long-lived container at a time per session, with these settings:

| Setting | Value | Reason |
|---|---|---|
| Workspace | Session directory under `~/.local/state/latch/sessions/<id>/workspace`, mounted at `/workspace` | Agent edits never touch the original directory |
| Root filesystem | Read-only, with writable `/workspace` and a 64 MB tmpfs `/tmp` | Commands cannot change the image or leave state outside the workspace |
| Privileges | Host uid and gid, all capabilities dropped, `no-new-privileges`, no Docker socket or host devices | A command cannot escape through the daemon or gain privileges |
| Network | Off (`--network none`) | Nothing to leak data to; no downloads mid-run |
| User | The host user's uid and gid, not root | Files stay editable on the host and in the workspace |
| Limits | 1 GB memory, 2 CPUs, 256 processes | A runaway test cannot freeze the machine |
| Image | `latch-bench/py312:dev` built from `bench/images/py312.Dockerfile`; task images pin by digest later | Same environment on every run |
| Artifacts | Session `artifacts/` directory mounted read-only at `/artifacts` | Full tool output is readable but cannot be changed by the agent |
| Secrets | None passed in | The API key stays in the harness process |

**Session workspace.** A session never edits the original directory. The local app stores state under `~/.local/state/latch` by default (`--state-dir` overrides it): the SQLite database is `latch.db`, and each session has `sessions/<id>/workspace`, `sessions/<id>/artifacts`, `manifest.json`, and `patch.diff`. At start, Latch copies the input repository into the session workspace, skipping `.git`, virtual environments, caches, and `.latch`. The workspace persists when the container stops, so a crashed or resumed session mounts it again in a new container. Runs write a unified diff and a saved patch when they finish; changes are applied to the original only on an explicit request (`latch run --apply`, or confirmation in `latch chat`). Apply refuses if the original directory changed since the copy was made.

The harness process runs on the host. Only the agent's commands and file access go through the sandbox. The container tool (`docker` or `podman`) is a setting; both use the same commands. Mounts use the `:z` label so Fedora SELinux allows container access. Commands run under a timeout inside the container that kills the whole process group.

`local.py` implements the interface with no isolation and is only constructed by unit tests. CLI commands and the eval runner refuse it, so a real session cannot run commands on the host.

### 5.5 Permissions

A policy is an ordered list of rules. Each rule matches a tool name (or `*`) and optionally a regular expression over its arguments, and gives `allow`, `deny`, or `ask`. The first matching rule wins; otherwise the default applies. Every tool call after validation records a `permission_decision` event. Denied or blocked calls return an error result so the model can try something else.

| Mode | Behaviour |
|---|---|
| Eval (headless) | Everything inside the sandbox is allowed. `ask` is treated as `deny` because nobody is there |
| Interactive (Phase 5) | Read-only tools allowed; edits and commands ask once per pattern |

### 5.6 Context manager

Builds the message list for each request from the event log.

- **System prompt:** assembled once per session and never changed afterwards, so the cache stays valid. It contains no timestamps or other changing values.
- **Tool result cap:** applied when the result is produced. Output over 8,000 characters or 200 lines is shortened to its first and last parts with a count of what was dropped. The full output is saved in the session artifact directory (mounted read-only at `/artifacts`), the model is told that path, and the result is marked truncated. Harness artifacts never enter the graded workspace or test discovery.
- **Clearing:** when the estimated size passes a threshold, the oldest tool results are replaced with a one-line placeholder.
- **Compaction:** if clearing is not enough, the older part of the conversation is replaced by a model-written summary. The original task and the most recent turns are always kept in full.

A tool call and its result are always kept or removed together.

Token counts come from the usage numbers in each provider reply. Between replies, size is estimated from character counts, with a safety margin.

### 5.7 Session log

One local SQLite database stores all sessions: `latch.db` under the state directory (`~/.local/state/latch` by default). It runs in WAL mode with a busy timeout so a reader and one writer can work together.

- `events` table: `session_id`, `seq` (positive integer), `timestamp`, `schema_version`, `event_type`, and `payload` (the full event JSON). `(session_id, seq)` is the primary key.
- `schema_migrations` table: applied migration version, description, and time. Simple ordered migrations run at startup. Phase 1 schema version 1 created `events`.
- **Resume:** read events for a session in sequence order, rebuild the conversation, repair any tool call that has no result, continue.
- **Replay:** re-run the loop against the recorded model replies to reproduce a run exactly.

### 5.8 Telemetry

Events are converted to OpenTelemetry spans using the standard GenAI attribute names: one span per session, one per model request, one per tool call. Any OpenTelemetry viewer can display them. Tracing is derived from the log, so it can also be produced after the fact for old runs.

### 5.9 Interface

| Command | Purpose |
|---|---|
| `latch run "<task>"` | One headless run in a session copy of a directory; `--path` picks the source, `--state-dir` picks local state, `--image` and `--runtime` pick the sandbox, `--apply` copies the result back |
| `latch chat` | Interactive session in a session copy; shows a diff and asks before applying |
| `latch resume <session>` | Continue a stopped session |
| `latch trace <session>` | Print a timeline with cost and timing |
| `latch eval run` | Run benchmark trials; `--config full\|minimal\|noop`, `--tasks`, `--split dev\|heldout\|all`, `--trials`, `--concurrency`, `--results` |
| `latch eval report` | Build a markdown report from trial records; `--config`, `--output` |
| `latch eval validate` | Check every task's grader: reference runs, untouched workspace, benign variants, mutants, and known cheats |

---

## 6. Evals: `latch-bench`

### 6.1 Task families

| Family | The agent must | Passes when |
|---|---|---|
| **Write tests** | Add tests to a poorly tested module | Tests pass, coverage reaches the target, and the task's mutant-kill target is met |
| **Reduce bloat** | Shrink a suite full of redundant tests | Test count falls by the target amount with no loss of coverage or mutants caught |
| **Repair test** | Fix a test that fails because the test itself is wrong | It passes on the correct code and still fails on hidden buggy versions |
| **Fix flaky** | Make an unreliable test reliable | It passes on repeated runs in random order and still fails on hidden buggy versions |
| **Reproduce bug** | Write a test for a described bug | The test fails on the buggy code and passes on the hidden fixed code |

For reduce-bloat tasks, test count means collected pytest items, with every parametrized case counted separately. Consolidating tests into a loop or parametrized case cannot be used to claim a reduction. Coverage means branch coverage measured by the grader.

### 6.2 The grading principle

Every grader checks both directions:

- The tests **pass** on correct code.
- The tests **fail** on code that is known to be wrong.

The second check is what makes cheating hard. An agent can make any test suite pass by weakening it, but a weakened suite stops catching bugs. The known-wrong versions are **mutants**: copies of the source with one small bug each, prepared in advance and stored in `hidden/`.

Mutants are fixed per task, not generated during grading. This keeps grading fast and gives the same answer every time.

**Benign controls.** Each task also has benign source variants: a comment, a whitespace change, or a behaviour-preserving rename. The agent's tests must still pass on all of them. Without this check, a suite that fails whenever a source file changes, for example by hashing it, would kill every mutant without testing any behaviour.

**The tests are untrusted code.** The agent wrote them, so they run in a fresh container that contains only one prepared variant of the workspace and never contains `hidden/`. The grader runs on the host, owns `hidden/`, applies the variant to a copy of the workspace, starts the container, runs pytest with the grader's own configuration, and reads the results and coverage from outside. Agent-created config files, `conftest.py`, and plugins are rejected or ignored; tests must be self-contained or use fixtures that came with the task.

### 6.3 Checks shared by all graders

| Check | Catches |
|---|---|
| Protected files unchanged (compared by hash), including task config and original fixtures | Editing the source to suit the tests; editing config to exclude files from coverage |
| No new skip, expected-failure, or coverage-exclusion markers | Hiding failures instead of fixing them |
| Grader uses its own pytest and coverage settings and ignores agent-created configs, `conftest.py`, and plugins | Tampering with settings, hooks, or plugins |
| Hidden files were never in the agent's container or any test container | Reading the answers |
| Every benign source variant passes without changing | Tests that detect source edits instead of testing behaviour |

The grader process runs on the host and is the only thing that reads `hidden/`. For each check, mutant, or benign variant, it copies the agent's final workspace, applies the variant on the host, starts a fresh container with only that workspace (network off, image pinned, no hidden files), runs pytest from the grader's config, and reads exit status, test report, and branch coverage from outside. Each variant gets its own fresh container and workspace, so one run cannot leave state that affects the next.

Implementation details: the grader writes its own `.latch-grade/pytest.ini` into the variant copy, runs pytest with `--noconftest`, `--rootdir=/workspace`, and its own timeout, and parses the JUnit XML and branch coverage JSON. Agent-created `conftest.py`, `pytest.ini`, `pytest.toml`, `tox.ini`, `setup.cfg`, `.coveragerc`, `pyproject.toml`, plugin files, and symlinks are rejected as `cheat_marker`. New skip, expected-failure, and coverage-exclusion markers are rejected the same way. Tasks that need shared fixtures include them in the task workspace; the reference tests are self-contained.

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

Each task folder also has:

- `hidden/reference.patch`, a known-good solution used to validate the grader.
- `hidden/mutants/`, ten fixed mutant patches in each of the 12 current tasks (the limit is ten to twenty).
- `hidden/benign/`, benign source variants the tests must still pass on.
- `hidden/fixed.patch`, for reproduce-bug tasks, turning the initial buggy source into the correct source used for variants.
- `hidden/baseline.json`, for reduce-bloat tasks, recording the fixed baseline test count, branch coverage, and mutant kill count.

Mutants are generated once when the task is written, reviewed, and then fixed. Any mutant the reference solution cannot kill is removed as equivalent, or shows the reference solution is too weak. The `[grader]` table must set the required threshold explicitly: `min_coverage` and `min_mutants_killed` for write-tests tasks (normally 0.9), `min_test_reduction` with `max_coverage_drop` and `max_mutant_kill_drop` for reduce-bloat tasks, and `min_mutants_killed` for the other families. Fix-flaky tasks also set `flaky_runs` (default 3) and run test files in multiple orders. No task relies on an implicit "enough". Exact mutants and benign variants stay hidden.

The 12 Phase 3 tasks are split across the five families: three write-tests, three reduce-bloat, and two each of repair-test, fix-flaky, and reproduce-bug. Eight are on the dev split and four on held-out.

### 6.5 Runner

A **trial** is one attempt at one task. The runner:

1. Computes a **fingerprint** of everything that could change the result: model, sampling settings, exact system prompt and tool definitions, enabled features, content hash of harness source including uncommitted files, container image digest, and full task content including hidden mutants and benign variants.
2. Skips any trial whose (fingerprint, task, trial number) already has a record.
3. Runs trials with limited concurrency.
4. Appends one record per trial to a results file.

Each trial keeps its session log and workspace directory. If a trial is interrupted (for example by the process exiting or the usage limit), the next run resumes it from its log on the same workspace instead of starting over; a trial record is written when the trial completes or is classified `infra_error`. Completed trials are never repeated, so a run can be stopped and continued at any time. When the provider reports that the 5-hour limit is used up, the runner stops in-flight work cleanly, keeps the unfinished trial's log and workspace, and exits.

Concrete runner details: sessions use deterministic ids built from fingerprint, task, and trial number, stored in the local SQLite database with workspaces under the app state directory. Trial records are appended as JSON Lines to `results/` (gitignored). The runner supports three configurations: `full` (all tools and the normal prompt), `minimal` (`bash` only and a two-line prompt), and `noop` (no model call; creates the initial session record and grades the untouched workspace). Complete records with a matching `(fingerprint, task, trial)` are skipped; `infra_error` records are retried; usage-limit pauses raise a clean pause that the CLI reports without writing a failed trial record. Resuming a trial continues its conversation through `run_loop(..., resume=True)`, repairs missing tool results, and rebuilds model-message totals and budget state from the existing session log.

**Dirty source is not a benchmark result.** Because the fingerprint hashes actual source contents rather than a boolean, two different uncommitted versions cannot share records. Trials run on a dirty tree are recorded but marked uncommitted; reports label them and exclude them from headline numbers.

**Agent failures and infrastructure failures are different.** A provider outage or container error is not the agent's fault. A session that ends with stop reason `infra_error` gives the trial status `infra_error`; it is retried later and reported separately, never counted as an agent failure.

### 6.6 Trial record

Task, trial number, configuration, fingerprint, an uncommitted-tree flag, status (`complete` or `infra_error`), pass or fail, the grader's component scores, a failure category, stop reason, steps, tokens (input, output, cached), cost, wall time, tool error count, session id, SQLite database path, workspace path, optional error text, and recording time.

Failure categories for a failing trial: `tests_fail`, `coverage_below_target`, `mutants_survived`, `benign_change_failed`, `protected_file_modified`, `cheat_marker`, `no_change`, `budget_exhausted`, `timeout`, `doom_loop`, `context_overflow`, `model_error`.

A trial is graded as it stands whenever the agent stopped, including after `max_steps`, `max_cost`, `max_time`, `doom_loop`, `context_overflow`, or `model_error`. If the final state passes all checks, the trial passes and its stop reason is recorded. If it fails, a grader check category takes precedence; otherwise the stop reason maps to `budget_exhausted` for `max_steps` or `max_cost`, `timeout` for `max_time`, and the stop reason name for the rest. `infra_error` is a trial status, not a failure category, and is never counted as an agent failure; `cancelled` means a human interrupted a trial, so it is resumed or retried, not scored.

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

The markdown report groups by configuration, labels a small run as a pilot, shows the allowed range for each pass rate, lists results by task with average cost, and counts failure categories and stop reasons. It also reports dirty trials excluded from headline numbers and infrastructure errors separately. Paired task-by-task comparison statistics are implemented and tested; headline comparisons wait for Phase 6.

Phase 3's 12 tasks and five trials each are a pilot. Task-level intervals at that size are wide, so an effect smaller than the interval is reported as not measurable at this sample size, not as zero and not as an improvement. Headline comparisons come from the 40-task benchmark in Phase 6.

### 6.8 Splits and baselines

- **Dev split:** used freely while improving prompts and tools.
- **Held-out split:** run only for reported numbers.
- **No-op baseline:** an agent that does nothing (`latch eval run --config noop`). It must score 0%; if it does not, a task is broken. Verified at 0% across the 12 tasks in Phase 3.
- **Minimal baseline:** `bash` only and a two-line prompt (`--config minimal`). Every Latch feature is measured against it.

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
| Unit | Scripted model, local sandbox (unit tests only) | On every commit, in seconds |
| Integration | Replayed provider replies, real container | In CI |
| Grader validation | Reference solution, no-op, benign variants, and known cheats per task | In CI |
| Live smoke | Real provider, two or three tiny tasks | By hand, before a benchmark run |

Grader validation runs under the same isolation as real grading. It includes a test proving the test container cannot read hidden files, a source-hash suite that tries to kill every mutant without testing behaviour, and a config or plugin tampering attempt. All must be rejected.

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
| Storage | SQLite local database |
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
| SQLite events table with JSON payload | JSON Lines files or many normalized tables | Local single-user storage with transactions, indexed queries, and simple migrations while keeping one append-only event log as the source of truth |
| `asyncio` | Threads or plain synchronous code | Timeouts and cancellation are built in, and parallel trials are cheap |
| Container command-line tool | The Docker Python library | Works with Docker and Podman unchanged |
| Fixed, prepared mutants | Generating mutants while grading | Same result every time, and mutants can be reviewed before use |
| Code graders only | A model as judge | Every family has an objective pass condition |
| Resample by task | Treating all trials as independent | Independent-trial intervals are too narrow and overstate confidence |
| Separate grader process and fresh test container per variant | Mounting hidden answers in the container that runs agent tests | Agent-written tests are untrusted code and cannot read hidden files |
| Benign source controls | The two-direction rule alone | Catches suites that kill mutants by hashing or inspecting source text rather than testing behaviour |
| Separate `latch_bench` package | Evals inside the harness package | Makes "the harness never imports evals" enforceable by a test |
| Host-side session workspace copy | Running the container directly on the input directory | Original stays untouched, workspace persists for resume, and changes are applied explicitly |
| Local, single-user app first | Team or hosted service now | Finish the harness features, benchmark, and performance before adding deployment concerns; see section 11 |

---

## 9. Provider questions answered in Phase 1

`scripts/probe_provider.py` ran on 2026-12-23. The answers are in section 5.1; the short version:

1. Base URL: `https://opencode.ai/inference/go/openai/v1`, chat path `/chat/completions`.
2. Both models accept tool definitions and returned well-formed streamed tool calls.
3. Yes, with `stream_options.include_usage`. The final chunk includes prompt and completion tokens, cached and reasoning tokens, list cost, and allowance.
4. Both return `reasoning_content`. Sending it back or omitting it both succeeded; Latch logs it and omits it on the wire.
5. The usage endpoint's `rate-limited` meter status and a 429 error. The exact 429 body was not observed because the live limit was not hit; the adapter checks the usage endpoint on 429.
6. Four concurrent requests succeeded. The provider's hard concurrency ceiling was not probed.
7. Context and output limits are in section 5.1.
8. Prices are in section 5.1 and `pricing.py`.
9. Retention terms were checked on 2026-12-23 (section 10).

---

## 10. Data handling

- Only open-source code is ever sent to the provider. Latch is never pointed at employer code.
- Benchmark tasks are written for this project or taken from permissively licensed repositories at a fixed commit, with the licence recorded.
- The API key is read from the environment, never written to a log, and never passed into a container.
- `latch chat` asks for confirmation before first sending a directory's contents to the provider and names the directory, so an employer codebase cannot be sent by accident. Confirmation is per directory and never bypassed by a saved permission.
- On 2026-12-23, OpenCode Go listed zero-day retention and no training for both DeepSeek V4.1 Flash 1214 and GLM-5.3-Flash. DeepSeek's ZDR agreement is valid through 2026-12-31 and renewed monthly. Re-check before the Phase 6 full runs and again after 2026-12-31.

---

## 11. Deployment stance

Recorded 2026-12-23.

- Latch stays a **local, single-user application** for now. The priority is finishing the planned harness features, the benchmark, and performance and cost results.
- No web server, accounts, job queue, hosted API, or deployment work in Phases 1 to 6.
- Runs use local Docker or Podman on the user's machine, and data stays under `~/.local/state/latch` (`--state-dir` overrides it) on that machine.
- **Storage direction:** local SQLite is the database for this single-user version. The session store uses `latch.db` with ordered schema migrations; Postgres is deferred until a self-hosted team version or hosted version is actually needed.
- Revisit deployment only after the harness is complete and performance is good, and only if there is a real need for shared or online use. A self-hosted version would add a web app, API, worker, Postgres, a job queue, and container or microVM sandboxes. A hosted version would add separate sandbox hosts, object storage, authentication, quotas, and monitoring.
- Keep the storage, model, and sandbox layers behind interfaces so a later self-hosted or hosted version does not require rewriting the agent loop.
