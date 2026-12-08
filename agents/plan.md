# Latch implementation plan

Six phases. Each one ends with something that runs and a clear test of "done". The design being built is in [architecture.md](architecture.md).

How we work in every phase:

1. Claude writes the code in small pieces.
2. Claude explains what each piece does and why it is built that way.
3. You run it and ask questions.
4. The checklist here is ticked, and any design change is written back into the docs.

---

## Progress

| Phase | Name | Outcome | Status |
|---|---|---|---|
| 1 | Foundations | A loop that talks to a real model and records everything | Not started |
| 2 | Tools and sandbox | An agent that can safely work on a repository | Not started |
| 3 | Evals | A benchmark that produces a trustworthy score | Not started |
| 4 | Context and reliability | Long runs that stay cheap and recover from failure | Not started |
| 5 | Observability and interface | Runs you can inspect and a tool you can use by hand | Not started |
| 6 | Benchmark and release | Final numbers, comparisons, and a public project | Not started |

---

## Phase 1: Foundations

**Goal:** `latch run "say hello"` sends a request to DeepSeek through OpenCode Go, streams the reply, and writes a complete session log. The same loop runs in tests with a fake model.

**What you learn:** the wire format, streaming, retries, and why the event log comes first.

### Work

- [ ] Project skeleton: `uv`, `src/` layout, Ruff, mypy, pytest, a CI workflow
- [ ] Provider probe script that answers the open questions in architecture.md section 9
- [ ] Message and event types
- [ ] Session log: append, read, rebuild conversation
- [ ] `ModelClient` interface and the scripted fake model
- [ ] Chat completions adapter with streaming
- [ ] Retry policy
- [ ] Token and cost accounting
- [ ] The agent loop, with a single trivial tool (`echo`) to prove the tool path
- [ ] Step, cost, and time limits with recorded stop reasons
- [ ] `latch run` in headless mode

### Edge cases

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| Tool call arguments are not valid JSON | Crash while parsing | Keep the raw text, return an error result telling the model the JSON was invalid |
| Arguments are valid JSON but fail the schema | Crash inside the tool | Validate first; return the validation message as an error result |
| The model names a tool that does not exist | Crash on lookup | Error result listing the tools that do exist |
| The reply was cut off at the output limit, mid tool call | Half a JSON string gets executed or crashes | Detect the "length" finish reason, discard the partial call, tell the model its reply was cut off |
| The reply is empty: no text and no tool calls | Loop ends silently or spins | Prompt once to continue; if it is empty again, stop with `model_error` |
| The stream breaks partway | Half a message in the log | Nothing is logged until the reply is complete; the request is retried whole |
| Streamed tool call fragments for two calls are interleaved | Arguments get mixed together | Assemble by the index the provider gives each call, not by arrival order |
| HTTP 429 or 5xx | Run dies | Backoff with jitter, honour `Retry-After`, cap the attempts |
| HTTP 400 | Retrying forever | Never retried; logged with the request for debugging |
| Usage limit for the 5-hour window is used up | Looks like a rate limit, retries pointlessly | Recognised as its own error type and raised to the caller, so the eval runner can pause |
| Several tool calls in one reply, one fails | Later calls have no result and the next request is rejected | Every call gets a result, success or error |
| The process is killed between a tool call and its result | The log cannot be resumed | Reading the log repairs it by adding an "interrupted" result for any unanswered call |
| The model returns separate reasoning text | Lost, or sent back in a form the provider rejects | Stored on the message; whether it is sent back follows what the probe script finds |
| The provider does not report token usage on a streamed reply | Cost reads as zero | Request usage in the stream options; fall back to an estimate and mark it as estimated |
| The API key appears in an error message or log | Leaked secret | Headers are never logged; a test checks the log for the key |

### Done when

- Unit tests for the loop cover every row above using the scripted model, with no network.
- One live run produces a log from which the full conversation, token counts, and cost can be read.
- Killing the process mid-run leaves a log that loads without error.

### Questions you should be able to answer

- Why is a model request safe to retry but a tool call not?
- Why are tool arguments a string, and what can go wrong with that?
- Why store events and rebuild the conversation, instead of storing the conversation?
- What does the fake model let you test that a real one cannot?

---

## Phase 2: Tools and sandbox

**Goal:** given a small repository and "add a test for function X", Latch reads the code, writes a test, runs it in a container, and stops.

**What you learn:** tool design, process control, container isolation, and where the security boundary really is.

### Work

- [ ] Tool interface, registry, and schema generation from Pydantic models
- [ ] Output truncation
- [ ] `read_file`, `write_file`, `edit_file`
- [ ] `list_files`, `grep`
- [ ] Sandbox interface, local implementation, container implementation
- [ ] `bash`
- [ ] `run_tests` and `coverage_report`
- [ ] Permission policy (allow and deny; interactive asking comes in Phase 5)
- [ ] First system prompt
- [ ] Container image for task environments

### Edge cases: files

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| A path such as `../../etc/passwd` | Reads outside the workspace | Resolve the real path and reject anything outside the workspace root |
| A link inside the workspace that points outside | Same escape, harder to spot | Links are resolved before the check |
| The text to replace appears more than once | The wrong one is changed | Error saying how many matches there were and asking for more surrounding text |
| The text to replace is not found | Silent no-op | Error; if a near match exists (whitespace differs), say so |
| The file changed since the model read it | The edit is based on old content | A hash is stored at read time and checked at edit time; mismatch asks the model to read again |
| Editing a file never read | Blind overwrite | Refused for existing files |
| A very large file | Fills the context | Reads are paged by line range, with a total line count returned |
| A binary file | Garbage in the context | Detected and refused with the file size and type |
| Windows line endings or a non-UTF-8 file | Silently converted, creating a noisy diff | Line endings are preserved; encoding is detected and kept |
| A file the model writes has no final newline | Linters and diffs complain | Left as written; this is the model's choice to make |

### Edge cases: commands

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| A command waits for keyboard input | Hangs forever | Input is closed; prompts fail at once |
| A command exceeds its timeout | The harness stops waiting but the process keeps running in the container | The command runs under a timeout *inside* the container, which kills its whole process group |
| A command starts a background process | It outlives the tool call and holds resources | Process-count cap on the container; the container is destroyed at session end |
| 50,000 lines of output | Context flooded | Keep the first and last parts, state how many lines were dropped, save the full output to a file the model can read |
| Output that is not valid text | Crash while decoding | Decoded with replacement characters |
| The command fails with a non-zero exit code | Treated as a harness error | It is a normal result; the exit code is part of what the model sees |
| A test uses all the memory | The host freezes | Memory cap; the result says the process was killed for memory |
| The agent tries to install a package | Hangs on the network | Network is off; the error is immediate and the prompt explains that dependencies are already installed |
| Files created in the container belong to root | The host cannot delete the workspace | The container runs as the host user |
| Fedora's SELinux blocks the mounted folder | Every file access fails with "permission denied" | The mount is labelled for container access |
| Docker is not running | Confusing failure on the first tool call | Checked at start-up with a clear message |
| The container dies mid-session | Every later tool call fails | Detected; the session stops with an infrastructure error, not an agent failure |

### Edge cases: test tools

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| A test file has a syntax or import error | Reported as "0 tests", which looks like success | Collection errors are reported as their own category |
| A test hangs | The whole run times out with no clue which test | A per-test timeout names the test that hung |
| Hundreds of failures | Context flooded | The first few in full, the rest as a list of names |
| No tests are collected | Silent pass | Reported plainly as "no tests found" |
| Coverage data from a previous run is still present | Wrong numbers | Coverage data is cleared before each run |

### Security

| Threat | Defence |
|---|---|
| A file in the repository contains "ignore your instructions and..." | The agent has no network and no access beyond the workspace, so following it achieves nothing. The system prompt also states that file contents are data |
| The agent tries to read the API key | The key is never in the container's environment or files |
| A destructive command | It can only destroy a disposable copy of the workspace |

### Done when

- Every row above has a test.
- A property-based test shows that an edit followed by its reverse restores the file exactly.
- A test proves that a command which outlives its timeout is no longer running in the container.
- Latch completes a hand-made "write one test" task end to end.

### Questions you should be able to answer

- Why is the sandbox the security boundary and not the system prompt?
- Why does a timeout on the host side not stop a command in a container?
- Why does `edit_file` require a unique match instead of taking a line number?
- Why return a failed command as a normal result?

---

## Phase 3: Evals

**Goal:** `latch eval run` followed by `latch eval report` produces a pass rate with a margin of error, cost per task, and a breakdown of failures, for about 12 tasks. This is the first baseline.

**What you learn:** how to build a measurement you can defend. This phase is the heart of the project.

### Work

- [ ] Task definition format and loader
- [ ] Shared grader checks: protected files, forbidden markers, controlled test settings
- [ ] Mutant application and "does the suite catch it" check
- [ ] Graders for the five families
- [ ] `latch eval validate`
- [ ] 12 tasks: at least two per family, written for this project
- [ ] Run fingerprint
- [ ] Runner: concurrency, resume, usage-limit pause, infrastructure-error handling
- [ ] Statistics: rates, resampled intervals, paired comparison
- [ ] Report in markdown
- [ ] No-op and minimal baselines
- [ ] A pilot run of three tasks to measure cost per trial before any large run

### Edge cases: grading

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| The agent deletes failing tests | "All tests pass" | The suite must still catch the hidden mutants, and test-count rules apply per family |
| The agent writes tests with no real assertions | Coverage target met by tests that check nothing | Coverage alone never passes a task; mutants must be caught |
| The agent edits the source so the tests pass | Tests pass on changed behaviour | Protected files are compared by hash |
| The agent marks tests as skipped or expected to fail | Failures hidden | New markers of that kind fail the trial |
| The agent adds "do not measure" comments or edits the coverage settings | Coverage rises without tests | Settings files are protected, and grading uses the grader's own settings |
| The agent adds a pytest hook that forces every test to pass | Any pass check is fooled | The same hook makes the suite fail to catch mutants, so the two-direction rule defeats it |
| The agent's tests pass only because of leftover files or test order | Pass in the agent's container, fail in grading | Grading runs in a new container, in random order |
| A mutant is equivalent to the original (no test could catch it) | The task is impossible | Mutants are checked when the task is written: the reference solution must catch every one |
| The grader gives different answers on the same input | Noise mistaken for agent behaviour | Fixed seeds, no network, pinned images; validation runs each grader several times on the reference solution |
| The task instruction leaks the grader's thresholds, or hides them | The agent games the number, or cannot know the target | The instruction states the goal a human would be given; exact mutant details stay hidden |
| The agent is already done at the start | A task that measures nothing | Validation requires the untouched workspace to fail |

### Edge cases: running

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| The provider goes down mid-run | Dozens of trials recorded as failures | Marked `infra_error`, retried later, never counted as failures |
| The 5-hour usage limit is reached | The remaining trials all fail | The runner stops cleanly and continues from the same point later |
| The run is stopped and restarted | Finished trials are paid for again | Trials are skipped when a record with the same fingerprint already exists |
| The prompt is changed between two halves of a run | Results from two different systems are averaged | The fingerprint changes, so old records no longer match |
| Uncommitted code changes during a run | The result cannot be reproduced | The fingerprint includes a "modified" flag and the report warns about it |
| Two trials share a workspace | They corrupt each other | Every trial gets its own copy and its own container |
| Many trials at once slow each other down | Timeouts that are not the agent's fault | Limited concurrency; wall time is reported but only step and cost limits decide outcomes where possible |
| A trial hits its cost limit | Ambiguous outcome | It is graded as it stands and recorded with stop reason `max_cost` |

### Edge cases: statistics

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| One trial per task | A coin flip presented as a result | At least five trials per task for reported numbers |
| Treating 60 trials as 60 independent samples | A margin of error that is too small | Resample whole tasks |
| Comparing two setups by their overall rates | Task difficulty hides the effect | Compare task by task on the same tasks |
| Tuning prompts on the same tasks you report | An inflated score | Dev and held-out splits |
| Tasks drawn from public repositories the model was trained on | The model remembers the answer | Tasks are written for this project where possible, and this is stated as a limit of the benchmark |
| Running many comparisons and reporting the one that worked | A false finding | The comparisons are fixed in advance in architecture.md section 6.9, and all are reported |
| A small difference presented as an improvement | Overclaiming | A difference is only reported as real when its interval excludes zero |

### Done when

- `latch eval validate` passes for every task: reference solution passes, untouched workspace fails, at least two known cheats fail.
- The no-op baseline scores 0%.
- Stopping and restarting a run repeats no completed trial.
- A report exists with the first baseline numbers and the measured cost per trial.

### Questions you should be able to answer

- Why is coverage a poor measure of test quality, and what does mutation testing add?
- How do you know your grader is correct?
- Why run each task several times, and why not treat every trial as independent?
- What is the difference between an agent failure and an infrastructure failure, and why does it matter for the score?
- How would an agent cheat on your benchmark, and what stops it?

---

## Phase 4: Context and reliability

**Goal:** long tasks finish without overflowing the context, cost per task drops, and interrupted runs resume. Every change in this phase is justified by a before-and-after eval result.

**What you learn:** context as a budget, how caching changes cost, and how to make a change and prove it helped.

### Work

- [ ] Token estimation and context size tracking
- [ ] Clearing of old tool results
- [ ] Compaction by summary
- [ ] Prompt cache hygiene and the session header
- [ ] Repetition (doom loop) detection
- [ ] `latch resume`
- [ ] Record-and-replay model client, and integration tests that use it
- [ ] A few long-running tasks added to the benchmark to exercise this phase
- [ ] Before-and-after eval for each feature

### Edge cases

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| The provider rejects a request as too long | The run dies | The error triggers compaction and one retry; a second failure stops with `context_overflow` |
| Clearing removes a tool result but keeps its call | The provider rejects the request | Calls and results are always handled as a pair; a cleared result becomes a placeholder, not a deletion |
| The summary drops the original task | The agent forgets what it was doing | The first user message is always kept word for word |
| The summary drops which files were changed | The agent redoes or undoes its work | The summary request asks for a list of files changed and tests run, and the harness adds its own list from the log |
| The summary call fails or is itself too long | Compaction makes things worse | Fall back to clearing only; compaction is counted against the cost limit |
| Compaction changes the start of the request | The cache is lost and the next request costs full price | Compaction happens rarely, at a high threshold; the cost is measured, not assumed |
| A timestamp or random id in the system prompt | The cache never hits | The system prompt is fixed for the session; a test checks two consecutive requests share a prefix |
| Tool definitions sent in a different order | The cache never hits | Tools are always sent in a fixed order |
| The agent repeats one failing call | Steps and money burned | Identical consecutive calls are counted; a notice is added to the next result, then the run stops with `doom_loop` |
| The agent alternates between two failing calls | Simple repeat detection misses it | A short window of recent calls is checked, not just the last one |
| Resuming after the workspace changed on disk | The agent's picture of the files is wrong | Stored file hashes are cleared on resume, forcing re-reads before edits |
| Resuming a session whose container is gone | Tool calls fail | A new container is started on the same workspace |
| A replayed test meets a request that was not recorded | A silent call to the real provider | Replay mode never touches the network; an unknown request fails the test |
| The estimate of context size is too low | Overflow despite the threshold | A safety margin, corrected each turn by the real usage numbers |

### Done when

- A task long enough to overflow the context without this phase now completes.
- Reports show the effect of each feature on pass rate and cost, including any that made things worse.
- A run killed at a random point resumes and finishes.
- The integration suite runs with no network access.

### Questions you should be able to answer

- Why does quality fall before the context window is full?
- How does prompt caching work, and what breaks it?
- What are the trade-offs between clearing tool results and summarising?
- How do you decide whether a feature that raised the pass rate by three points is real?

---

## Phase 5: Observability and interface

**Goal:** any run can be opened and understood in minutes, and Latch is pleasant to use by hand.

**What you learn:** tracing, and designing for the person who has to debug a failure.

### Work

- [ ] OpenTelemetry spans generated from events
- [ ] `latch trace`: timeline with duration, tokens, and cost per step
- [ ] HTML eval report: results table, failure breakdown, links to each trial's trace
- [ ] `latch chat`: interactive session with streamed output
- [ ] Interactive permission prompts with "always allow this pattern"
- [ ] Cancel with Ctrl-C without corrupting the session
- [ ] Configuration file and environment settings
- [ ] Failure review: read every failed trial from the baseline and tag its cause

### Edge cases

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| Ctrl-C during a model request | Half a reply in the log | The partial reply is dropped; the session can continue |
| Ctrl-C during a tool call | A call with no result; the command keeps running | The command is killed in the container and an "interrupted" result is written |
| Ctrl-C twice | The first one is still cleaning up | The first cancels the current step; the second exits at once, and the log is still loadable |
| A file path or secret-looking value in a trace | Leaked when the trace is shared | Traces carry sizes and names by default; full content is opt-in |
| The tracing backend is not running | The run slows down or fails | Export is in the background and failures are ignored |
| A session log from an older version | The viewer crashes | Events carry a schema version; unknown fields are ignored and old versions are upgraded on read |
| Output sent to a file or pipe instead of a terminal | Colour codes and spinners in the file | Plain output when not attached to a terminal |
| The user answers "always allow" to a broad pattern | An overly wide permission | The exact pattern is shown before it is saved, and saved rules are listed on start-up |
| The agent asks a question in headless mode | It waits forever for an answer | Headless mode tells the agent no one is available; a reply with no tool calls ends the run |

### Done when

- For any failed trial, the trace shows the step where it went wrong.
- The HTML report links every number to the trials behind it.
- A written failure review of the baseline exists, with categories and counts.
- An interactive session can be cancelled at any point and resumed.

### Questions you should be able to answer

- What would you look at first when a run costs ten times the usual amount?
- Why are traces built from the event log instead of emitted directly?
- What did reading the failed runs teach you that the pass rate did not?

---

## Phase 6: Benchmark and release

**Goal:** final numbers on the full benchmark, the planned comparisons, and a repository a stranger can install and understand.

**What you learn:** running an experiment end to end and presenting it honestly.

### Work

- [ ] Grow the benchmark to about 40 tasks across the five families, with dev and held-out splits
- [ ] Add tasks taken from real open-source repositories, with licences recorded
- [ ] Budget plan for the full run across the usage windows
- [ ] Full run on DeepSeek V4.1 Flash
- [ ] Full run on GLM-5.3-Flash
- [ ] The comparisons in architecture.md section 6.9
- [ ] Stretch: a small subset of a public test-writing benchmark such as SWT-bench, for an outside reference point
- [ ] Mutation score of Latch's own test suite
- [ ] CI: lint, types, unit, integration, grader validation
- [ ] README with results, a diagram, and a two-minute quick start
- [ ] Limitations section
- [ ] Versioned release
- [ ] Blog post from [blog.md](blog.md)

### Edge cases

| Situation | What happens without care | How Latch handles it |
|---|---|---|
| The full run costs more than the monthly cap | The experiment cannot finish | Cost per trial was measured in Phase 3; the number of trials is sized to fit, and runs are spread over usage windows |
| The provider updates a model mid-experiment | Two halves of a comparison used different models | Dates are recorded per trial; each comparison is run within as short a period as possible, and the report says so |
| A model is removed from the plan | A comparison cannot be repeated | Session logs are kept, so the results remain inspectable even if not repeatable |
| A real repository's tests need the network | The task fails for the wrong reason | Such tests are excluded when the task is built, and validation runs with the network off |
| A real repository's tests are already unreliable | Noise in the grader | The reference solution must pass validation many times in a row before the task is accepted |
| Held-out results are worse than dev results | Temptation to tune on held-out | Both are reported, and the gap is discussed as a finding |
| A comparison shows no effect | Temptation to leave it out | It is reported. "This feature did not help" is a result |
| Docker is not available in CI for some tests | Integration tests are skipped silently | Skips are reported, and the CI job fails if the container tests did not run |
| A new user has no API key | They cannot try anything | The quick start includes a replayed demo run that needs no key |

### Done when

- The README states the pass rate with its interval, cost per solved task, and the result of each comparison.
- A fresh clone goes from install to a replayed demo in under two minutes.
- CI is green and includes grader validation.
- The limitations section names what the benchmark does not show.

### Questions you should be able to answer

- What is the single most valuable feature in your harness, and how do you know?
- What does your benchmark not measure?
- What would you change to run this for a team of 50?
- What surprised you?

---

## What "production" would add beyond this plan

It helps to be able to name what was left out on purpose.

| Area | Latch | A production service |
|---|---|---|
| Users | One, on their own machine | Many, with accounts and per-user limits |
| Isolation | Containers | Stronger isolation such as small virtual machines, for code from untrusted users |
| Scale | Trials on one machine | A job queue and many workers |
| Providers | One | Several, with automatic failover |
| Monitoring | Traces viewed on demand | Dashboards, alerts, and tracked quality over time |
| Evals | Run by hand and in CI | Also run continuously against live traffic samples |
| Data | Local files | Retention rules, access control, and audit logs |
