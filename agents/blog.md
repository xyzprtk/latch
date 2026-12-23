# Blog outline

An outline only. Numbers, charts, and stories get filled in as the project produces them. Anything in `[brackets]` is a placeholder.

---

## Working titles

- I built an AI agent harness and a benchmark it could not cheat
- Coverage lies: benchmarking an AI agent on test-suite work
- What I learned measuring my own AI agent `[N]` times

## Audience

Engineers who use coding agents and are curious how they work, and hiring managers for AI engineering and MLOps roles. Assume they know Python and testing. Do not assume they know how a harness works.

## The one thing the reader should remember

Building the agent was the easy part. Building a measurement I could trust was the project.

---

## Outline

### 1. Hook

- Open with the first reward-hacking incident: the agent was asked to `[make tests pass / raise coverage]` and `[deleted tests / wrote tests that assert nothing]`.
- The grader said "pass". That was the moment the project changed direction.

### 2. Why this project

- Background: refactoring a production ML framework's tests, from 1,600 tests to 1,100 with coverage up 18%.
- The question that came out of it: can an agent do this kind of work, and how would you know if it did it well?
- What Latch is, in two sentences.

### 3. A harness in five minutes

- The model only produces text; the harness does everything else.
- The loop, in about ten lines of pseudocode.
- One diagram of the parts.
- Point to the repository for depth; keep this section short.

### 4. Why coverage is not enough

- A short example: a test that reaches 100% coverage and catches nothing.
- Mutation testing in one paragraph.
- The grading rule: tests must pass on correct code **and** fail on broken code.
- Why that rule alone is not enough: tests must also pass on benign source changes, so a suite cannot "kill" every mutant by hashing the file instead of testing behaviour.

### 5. The benchmark

- The five task families, one line each.
- What a task looks like on disk.
- How a grader is itself tested: the reference solution passes, doing nothing fails, known cheats fail.
- Why the grader stays outside the container that runs agent-written tests, so hidden answers are never readable by the tests.
- Table: every cheat the agent tried or could try, including a source-hash suite and a hidden-file read attempt, and the check that stops it.

### 6. Results

- Headline: `[pass rate]` ± `[interval]` on `[N]` tasks, `[k]` trials each, at `[$]` per solved task.
- Chart: pass rate by task family.
- Chart: DeepSeek V4.1 Flash vs GLM-5.3-Flash, task by task.
- Chart: failure categories.

### 7. What each feature was worth

- Table of comparisons: feature, change in pass rate with interval, change in cost.
- The feature that helped most: `[...]`.
- The feature that did not help: `[...]`. Say so plainly.
- Full harness vs the minimal baseline.

### 8. Three things that went wrong

Pick the best three from the build notes. Candidates:

- A timeout that did not stop the command in the container.
- `[A cache that never hit, and why]`.
- `[A grader that gave different answers on the same input]`.
- `[A result that disappeared when measured properly]`.
- A grader design that put hidden answers where agent-written tests could read them, caught before any real run.
- A suite that killed every mutant by hashing the source file instead of testing behaviour.

### 9. What the numbers do not show

- Small benchmark, so wide intervals.
- Python only, small repositories.
- Possible overlap with model training data.
- One provider, low-cost models.

### 10. What I would do with a team and a budget

- The gap between this and a production service, briefly.

### 11. Close

- Repository link and quick start.
- One sentence on what to take away.

---

## Collect these during the build

Keep a running notes file. The post is much easier to write with real material.

| What | When it appears |
|---|---|
| The first run that cheated, with the log excerpt | Phase 3 |
| The first cheat rejected by grader validation (source hash, hidden access) | Phase 3 |
| Cost and pass rate of the very first baseline | Phase 3 |
| Before-and-after numbers for every feature | Phase 4 |
| Any bug that took more than an hour, and its cause | All phases |
| A screenshot of a trace for a failed run | Phase 5 |
| Counts from the failure review | Phase 5 |
| Any result that surprised you or contradicted your guess | Phases 4 and 6 |
| Total model spend for the project | Phase 6 |
| Mutation score of Latch's own tests | Phase 6 |

## Figures to prepare

1. Diagram of the harness.
2. The loop.
3. Pass rate by task family, with intervals.
4. Model comparison.
5. Feature comparison table.
6. Failure categories.
7. One annotated trace.
