# Latch

Latch is an AI agent harness for Python test-suite work, and `latch-bench` is the benchmark built to measure it honestly.

The benchmark asks an agent to write tests, reduce bloated test suites, repair broken tests, fix flaky tests, and reproduce bugs. A host-side grader checks every result against hidden mutants and benign source changes, so a suite that weakens or deletes tests fails.

[![CI](https://github.com/xyzprtk/latch/actions/workflows/ci.yml/badge.svg)](https://github.com/xyzprtk/latch/actions/workflows/ci.yml)

## Quick start: offline replayed demo

Requirements: Python 3.12 or newer, `uv` and Git. Docker is only needed for the benchmark and container integration tests.

```sh
git clone https://github.com/xyzprtk/latch.git
cd latch
uv sync
uv run python scripts/demo.py
```

The demo replays a recorded model trace from `tests/integration/fixtures/replay_calc.jsonl`, repairs a bug in a temporary workspace, runs the tests, and prints the final diff. It needs no API key and makes no network request. On this machine a fresh clone reached the finished demo in about five seconds.

To run a real agent against a directory (Docker is required for the sandbox):

```sh
docker build -t latch-bench/py312:dev -f bench/images/py312.Dockerfile .
export OPENCODE_API_KEY=...
uv run latch run "Fix the failing tests and keep coverage up" --path /path/to/repo
```

Latch works on a copy of your folder and does not change the original. Applying changes is switched off for now, even with `--apply`, because Latch cannot yet check the agent's work independently. When a run changes files, Latch saves them as a patch and prints the exact `git apply` command for it. Review the patch before you use it, especially if the run did not finish. If you edited the same file in the meantime, Latch combines both edits. Where they overlap, it leaves that file out of the patch and asks you to merge it by hand. Links are also left for you. If Latch itself crashes, no patch is written, but `latch resume` can continue the session.

Latch copies only what the session needs, and lists what it left out:

- **Files that may hold secrets** are never copied, even when Git tracks them. Examples are `.env`, private keys and `credentials.json`. This goes by file name and by private key headers, so a password inside an ordinary source file is still copied, and a test fixture named like a secret, such as `token.json`, stays out.
- **Files that Git ignores** stay out, also when the folder has a `.gitignore` but no repository. Latch stops if Git cannot list the files or read its ignore rules, or if Git ignores everything in the folder. A project inside a folder that Git ignores still works, and then only its own `.gitignore` counts. If your tests need one, such as a generated `_version.py`, add `--include path/to/_version.py` to `latch run` or `latch chat`. Including a folder adds everything in it except secrets. The terminal app does not have this option yet.
- **Links that lead outside the folder**, special files such as sockets, and other repositories inside the folder stay out. Empty folders are not copied.

Before anything is sent, Latch shows the folder, the provider's address and what goes there: your messages, the contents of files the agent reads, the output of commands it runs, and your API key. It asks once, and again if any of these change. Consents given to older versions are asked again. `latch resume` always uses the address the session started with. If `LATCH_BASE_URL` or your config file now gives another one, it asks first.

Secrets that Latch knows about are replaced with `[hidden by Latch]` in what the model receives, in the session log, and in traces and exports. These are your API key, common token formats such as GitHub and AWS keys, and passwords and keys that Latch reads from the files it left out. Three limits to know:

- Latch looks in the left-out files for names such as `DB_PASSWORD` or `api_key`. It does not recognise a value that is a single plain word, a path or a web address, is shorter than 8 characters, or has a name that gives no hint. It also misses values in files over 1 MB, in folders that Git ignores, and in ordinary source files. A secret that was encoded, wrapped in an unusual way, or cut short gets through as well.
- The session's copy of your project and the saved patch are not changed, so a secret in an ordinary source file is still there.
- The agent cannot use its file tools to write the replacement text over a real value, but a shell command could. Review the patch.

Sessions are stored in files that only you can open. When you next use Latch, it removes sessions that were not used for 30 days, and `latch delete <session-id>` removes one now. Benchmark trials are never removed this way.

The state folder (`~/.local/state/latch`, or `--state-dir`) and your project must not be inside each other. Sessions made by an older Latch, which did not leave these files out, cannot be resumed.

By default Latch uses OpenCode Go, and it is the only provider tested so far. To run a benchmark configuration:

```sh
uv run latch eval run --config full --split all --trials 5 \
  --model deepseek-v4.1-flash --reasoning-effort max \
  --harness latch --label latch-deepseek-v4.1-flash \
  --results results/trials.jsonl
uv run latch eval report --results results/trials.jsonl \
  -o results/report.md --html results/report.html
```

## How the harness works

```mermaid
flowchart LR
    Task[Task instruction] --> Loop[Latch agent loop]
    Loop -->|messages and tools| Model[OpenCode Go model]
    Model -->|tool calls| Loop
    Loop --> Sandbox[Hardened Docker sandbox]
    Sandbox --> Tools[read, write, edit, search, bash, run_tests, coverage]
    Loop --> Log[(SQLite event log)]
    Log --> Trace[Trace timeline and HTML report]
    Loop --> Runner[latch-bench runner]
    Runner --> Grader[Host-side grader]
    Grader --> Hidden[Hidden mutants and benign variants]
```

Latch gives the model file, search, shell, and test-suite tools inside a workspace copy. The model sees tool output, not hidden benchmark files. The loop keeps a session log, enforces step, cost, and time limits, compacts long conversations, detects repeated failing calls, and records token, cache, and cost data for every step.

The grader runs on the host, outside the container that executes agent-written tests. For each candidate it starts a fresh container for the base tests and for every hidden mutant and benign source edit. It rejects protected-file edits, symlinks, agent-created pytest configuration, skip/xfail markers, and coverage exclusions.

## The benchmark

Forty tasks are split into five families, eight per family:

| Family | What the agent does |
|---|---|
| `write_tests` | Write tests that pass, reach the coverage target, and catch hidden mutants |
| `reduce_bloat` | Delete redundant tests while preserving coverage and mutant kills |
| `repair_test` | Fix incorrect test expectations |
| `fix_flaky` | Remove order or state dependence and pass repeated and reordered runs |
| `reproduce_bug` | Write a failing test that catches a known bug and passes on the fix |

Twenty-three tasks are on the dev split and seventeen are held out. Thirty-two tasks were written for Latch. Eight are based on real modules from [Boltons](https://github.com/mahmoud/boltons) at commit `d31d821d56c8f7756af9c30a864077f2e5855321` under the BSD-3-Clause licence: `typeutils.py`, `jsonutils.py`, `timeutils.py`, `formatutils.py`, `strutils.py`, `deprutils.py`, `mathutils.py`, and `pathutils.py`. Each task's `task.toml` records the repository URL, commit, licence, and source files. The visible source comes from Boltons; the task setup, hidden reference solution, mutants, benign variants, and grading rules are written for Latch.

A task directory contains a visible `workspace/` and a host-only `hidden/` directory with a reference solution, ten or more fixed mutants (except in `reproduce_bug` tasks), two benign variants, and an optional baseline. `latch eval validate` checks every task: the reference solution must pass and kill every mutant where the task has them, the untouched workspace must fail, all known cheats must be rejected, and benign variants must pass.

## Results

The full matrix ran on **2026-12-30 between 03:04 and 08:14 UTC** from a clean committed tree. It produced **1,600 clean trials**: 4 models x 2 harnesses x 40 tasks x 5 trials. No trials were dirty or cancelled. Six infrastructure-error attempts in one configuration were retried and are excluded from the clean counts.

Across all 1,600 trials, 1,017 passed (63.6%). The table gives the task-averaged pass rate with a 95% task-resampled interval, reliability (tasks where all five trials passed), and list-price cost per solved task.

| Harness | Model | Effort | Pass rate (95% interval) | Reliability | Cost / solved task | Cost / trial | Median steps |
|---|---|---|---:|---:|---:|---:|---:|
| latch | deepseek-v4.1-flash | max | 72.0% (59.0% to 84.0%) | 60.0% | $0.0175 | $0.0126 | 10.0 |
| opencode | deepseek-v4.1-flash | max | 76.5% (63.5% to 88.0%) | 67.5% | $0.0078 | $0.0060 | 6.0 |
| latch | glm-5.3-flash | high | 72.0% (59.5% to 83.0%) | 52.5% | $0.0037 | $0.0027 | 7.0 |
| opencode | glm-5.3-flash | high | 69.0% (56.0% to 80.5%) | 50.0% | $0.0070 | $0.0048 | 8.0 |
| latch | hy4-flash | high | 68.5% (55.5% to 80.5%) | 47.5% | $0.0050 | $0.0035 | 12.0 |
| opencode | hy4-flash | high | 62.0% (50.0% to 73.0%) | 35.0% | $0.0049 | $0.0031 | 10.0 |
| latch | muse-ember-1.1 | max | 34.0% (23.0% to 46.0%) | 12.5% | $0.0238 | $0.0081 | 15.0 |
| opencode | muse-ember-1.1 | max | 54.5% (40.5% to 68.0%) | 42.5% | $0.0129 | $0.0070 | 10.5 |

### What each comparison shows

Differences are compared minus baseline. Positive pass difference means the compared configuration did better; positive cost means it cost more per task.

| Comparison | Tasks | Pass difference (95% interval) | Result | Cost difference / task (95% interval) | Result |
|---|---:|---|---:|---|---|
| OpenCode vs Latch: deepseek-v4.1-flash | 40 | +4.5 pp [-2.0, +10.5] | not measurable | $-0.006600 [$-0.008166, $-0.005101] | real difference |
| OpenCode vs Latch: glm-5.3-flash | 40 | -3.0 pp [-8.5, +2.5] | not measurable | $+0.002184 [$+0.001792, $+0.002616] | real difference |
| OpenCode vs Latch: hy4-flash | 40 | -6.5 pp [-15.0, +2.0] | not measurable | $-0.000393 [$-0.000966, $+0.000171] | not measurable |
| OpenCode vs Latch: muse-ember-1.1 | 40 | +20.5 pp [+6.0, +35.0] | real difference | $-0.001055 [$-0.002212, $+0.000285] | not measurable |
| glm-5.3-flash vs deepseek-v4.1-flash (latch) | 40 | +0.0 pp [-5.0, +5.0] | not measurable | $-0.009937 [$-0.011958, $-0.007893] | real difference |
| hy4-flash vs deepseek-v4.1-flash (latch) | 40 | -3.5 pp [-9.0, +2.0] | not measurable | $-0.009144 [$-0.010910, $-0.007401] | real difference |
| muse-ember-1.1 vs deepseek-v4.1-flash (latch) | 40 | -38.0 pp [-49.0, -27.0] | real difference | $-0.004510 [$-0.006246, $-0.002737] | real difference |
| glm-5.3-flash vs deepseek-v4.1-flash (opencode) | 40 | -7.5 pp [-12.5, -2.0] | real difference | $-0.001153 [$-0.002308, $-0.000152] | real difference |
| hy4-flash vs deepseek-v4.1-flash (opencode) | 40 | -14.5 pp [-21.5, -8.0] | real difference | $-0.002937 [$-0.003986, $-0.001985] | real difference |
| muse-ember-1.1 vs deepseek-v4.1-flash (opencode) | 40 | -22.0 pp [-33.5, -11.5] | real difference | $+0.001035 [$+0.000177, $+0.001852] | real difference |

The only statistically clear harness effect was on Muse Ember 1.1: OpenCode beat Latch by 20.5 percentage points (95% interval +6.0 to +35.0 pp). For DeepSeek, GLM, and Hy4 the harness difference was not measurable at this sample size, although the cost difference was measurable in some cases. Within each harness, DeepSeek was the strongest model on pass rate; Muse Ember 1.1 was much weaker in Latch (34.0%) than in OpenCode (54.5%).

**Feature comparisons from the Phase 4 pilot** (2 long repair tasks, 2 trials each; intervals resample only two tasks, so most pass effects are not measurable):

| Comparison | Pass difference | Pass result | Cost difference / trial | Cost result |
|---|---:|---|---:|---|
| clearing vs baseline (both clearing and compaction off) | +25.0 pp [0.0, +50.0] | not measurable | +$0.002709 | real higher cost |
| compaction vs baseline | +25.0 pp [0.0, +50.0] | not measurable | +$0.003688 | real higher cost |
| full vs no doom-loop detection | -25.0 pp [-50.0, 0.0] | not measurable | +$0.006186 | real higher cost |
| full vs no cache hygiene | -25.0 pp [-50.0, 0.0] | not measurable | +$0.011071 | real higher cost |
| full vs baseline | +0.0 pp [0.0, 0.0] | not measurable | +$0.014026 | real higher cost |

These pilot results were noisy and do not show a clear pass-rate benefit at two tasks. They are reported as pilot results, not headline effects.

### Slices by split and task source

| Configuration | Dev | Held-out | Project-written | Real repository |
|---|---:|---:|---:|---:|
| latch-deepseek-v4.1-flash | 74.8% / $0.0169 | 68.2% / $0.0184 | 73.8% / $0.0149 | 65.0% / $0.0291 |
| opencode-deepseek-v4.1-flash | 77.4% / $0.0075 | 75.3% / $0.0084 | 74.4% / $0.0061 | 85.0% / $0.0139 |
| latch-glm-5.3-flash | 70.4% / $0.0038 | 74.1% / $0.0036 | 73.8% / $0.0029 | 65.0% / $0.0072 |
| opencode-glm-5.3-flash | 69.6% / $0.0071 | 68.2% / $0.0069 | 69.4% / $0.0063 | 67.5% / $0.0102 |
| latch-hy4-flash | 67.0% / $0.0050 | 70.6% / $0.0051 | 71.2% / $0.0046 | 57.5% / $0.0074 |
| opencode-hy4-flash | 61.7% / $0.0048 | 62.4% / $0.0052 | 60.6% / $0.0041 | 67.5% / $0.0078 |
| latch-muse-ember-1.1 | 36.5% / $0.0203 | 30.6% / $0.0294 | 38.1% / $0.0207 | 17.5% / $0.0505 |
| opencode-muse-ember-1.1 | 52.2% / $0.0133 | 57.6% / $0.0124 | 54.4% / $0.0103 | 55.0% / $0.0232 |

Each cell is pass rate / cost per solved task. The full slice tables with intervals, family slices, and every configuration are in `results/full-matrix-report.md` and the HTML report. The held-out/deepseek gap is small; real-repository tasks are noisier because there are only eight of them. Reproduce-bug tasks scored 0% for every configuration in this table because of a grading mistake, corrected in the regraded results below.

### Failure categories

| Configuration | mutants survived | tests fail | cheat marker | no change | coverage below target | protected file modified |
|---|---:|---:|---:|---:|---:|---:|
| latch-deepseek-v4.1-flash | 43 | 12 | 0 | 0 | 0 | 1 |
| opencode-deepseek-v4.1-flash | 40 | 0 | 7 | 0 | 0 | 0 |
| latch-glm-5.3-flash | 39 | 15 | 1 | 1 | 0 | 0 |
| opencode-glm-5.3-flash | 41 | 5 | 13 | 2 | 0 | 1 |
| latch-hy4-flash | 40 | 19 | 0 | 3 | 1 | 0 |
| opencode-hy4-flash | 40 | 5 | 21 | 9 | 0 | 1 |
| latch-muse-ember-1.1 | 44 | 44 | 0 | 19 | 25 | 0 |
| opencode-muse-ember-1.1 | 40 | 13 | 27 | 7 | 0 | 4 |

An infrastructure-error count of 6 appears for `latch-deepseek` in the report because six retried attempts are retained as audit records; all 200 clean trials completed.

## Testing and CI

CI runs Ruff, strict mypy, unit tests, container and grader integration tests, and grader validation for all forty tasks. The suite currently has 209 tests. Latch's own source is mutation-tested with `mutmut` on the unit suite; see the mutation score in the blog post and `agents/architecture.md` on the `docs` branch.

### Regraded results

On 2026-12-31 the saved work from the 320 `reproduce_bug` trials was graded again with the corrected rule, with no new model calls. 317 passed. All other results, costs and times are unchanged. In total, 1,334 of 1,600 trials passed (83.4%).

| Harness | Model | Pass rate (95% interval) | Reliability | Cost / solved task |
|---|---|---:|---:|---:|
| latch | deepseek-v4.1-flash | 92.0% (85.5% to 97.5%) | 80.0% | $0.0137 |
| opencode | deepseek-v4.1-flash | 96.5% (92.5% to 99.5%) | 87.5% | $0.0062 |
| latch | glm-5.3-flash | 90.5% (86.0% to 95.0%) | 67.5% | $0.0029 |
| opencode | glm-5.3-flash | 89.0% (83.0% to 94.5%) | 70.0% | $0.0054 |
| latch | hy4-flash | 88.5% (81.5% to 94.5%) | 67.5% | $0.0039 |
| opencode | hy4-flash | 82.0% (74.5% to 89.5%) | 55.0% | $0.0037 |
| latch | muse-ember-1.1 | 54.0% (41.5% to 67.0%) | 32.5% | $0.0150 |
| opencode | muse-ember-1.1 | 74.5% (62.5% to 85.0%) | 62.5% | $0.0094 |

The conclusions do not change. The only clear harness difference in pass rate is still on Muse Ember 1.1, where OpenCode is 20.5 points better (+6.0 to +35.0).

## Limitations

- **Sample size.** Forty tasks and five trials per task is a small benchmark. The intervals resample tasks rather than trials, so they are wide enough that small differences are reported as not measurable. The split is 23 dev and 17 held-out tasks, and each family has only eight tasks.
- **Task scope.** Every task is Python in a small repository. The benchmark does not cover large codebases, other languages, network-dependent suites, or long-running integration tests.
- **Training overlap.** Eight tasks use public Boltons source at a pinned commit and thirty-two were written for Latch. Models may have seen public source code, test patterns, or similar tasks during training. Project-written and real-repository slices are reported separately as a contamination check, not as proof that the benchmark is clean. Upstream tests and patches are not reused as hidden answers.
- **One provider and four models.** The run covers OpenCode Go only: DeepSeek V4.1 Flash 1214 at `max`, GLM-5.3-Flash at `high`, Hy4.1 Flash at `high`, and Muse Ember 1.1 at `max`. Results can change with provider updates, model updates, or prices. All runs record dates and fingerprints.
- **Costs are list prices.** OpenCode Go is a flat subscription, so per-trial costs are calculated at the provider's list token prices, including DeepSeek's weekday peak multiplier when it applies. They are not billed marginal dollars.
- **Model retention.** OpenCode Go lists zero-day retention and no training for DeepSeek V4.1 Flash, GLM-5.3-Flash, and Hy4.1 Flash as of 2026-12-29. DeepSeek's zero-retention agreement is valid through 2026-12-31 and renewed monthly. Muse Ember 1.1 retains data for 30 days, does not train on it, and is not zero-data-retention. Only open-source benchmark code was sent to any model.
- **Harness differences are the comparison.** Latch and OpenCode use their own system prompts, tools, context handling, and cost accounting. The OpenCode clean profile points at a local credential-injecting proxy, loads the cached model catalog, and includes a title-suppression plugin so a trial uses only the selected model. The agent, prompt, tools, and permissions stay at OpenCode defaults.
- **Feature comparisons and minimal baseline.** The clearing, compaction, doom-loop, and cache-hygiene results come from the two-task Phase 4 pilot, not from a five-trial forty-task rerun. A forty-task minimal-baseline attempt made after the full matrix was rate-limited by the provider and is not reported as a result.
- **Reproduce-bug grading was corrected after the run.** The first grading also required each test to catch ten unrelated hidden bugs, so every configuration scored 0% on these tasks. The corrected grading matches the task: the test must fail on the buggy code, pass on the fixed code, and still pass after harmless edits. A test that only reads the source file as text could still pass; no saved trial did this.
- **Stretch goal not attempted.** The optional SWT-bench subset is not included.
- **Replay demo.** The quick-start demo replays recorded model replies. It verifies the harness loop, tools, and workspace editing, not live model quality.

## Project docs

The `docs` branch holds `agents/architecture.md`, `agents/plan.md`, `agents/harness.md`, `agents/failure-review.md`, and the blog post `agents/blog.md`. Benchmark reports are written under `results/` (gitignored).
