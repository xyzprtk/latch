# AGENTS.md (Latch)

Project-level instructions for the Latch repository. They start from the machine-wide
`AGENTS.md` and change it where Latch needs something different. Where the two disagree,
this file wins inside this repository. Section 4 and section 12 are the Latch-specific parts.

## 0. The one rule that overrides everything else

**If you are unsure about anything, stop and ask.** Do not guess, do not silently pick an
interpretation, do not proceed "and fix it later". This is the single most repeated
instruction across every session history on this machine. A wrong assumption costs more
than a question.

Ask when: the request is ambiguous, two readings lead to different code, you would be
inventing a value, a command failed for a reason you do not understand, or the change is
harder or wider than what was asked.

Do not ask about anything the repo already makes clear. Read the code and config first.

## 1. Two modes. Never mix them.

| Mode | Trigger | You may do |
|---|---|---|
| **Explain / diagnose** | "explain", "how do I", "what is wrong", "review this", "should I" | Read, grep, search, explain. **No installs, no dev servers, no builds, no file writes, no commits.** |
| **Implement** | "build", "fix", "add", "implement", "make it" | Read, edit, run tests, run the app, commit. |

When in explain mode, the user runs the commands. Give them the exact commands to run.
Do not take over their machine "to save time". Unprompted execution in explain mode is a
hard failure, not a helpfulness.

## 2. Research before you touch code

If the answer depends on current facts (library APIs, model names, pricing, CI behaviour,
provider endpoints, "latest" anything), research first and report. Do not modify code
until the user approves. Searching the web is expected here, not optional.

Prefer official docs and official SDK packages over hand-rolled HTTP calls with API keys
and raw payloads. When you find a bug, diagnose the root cause before patching; do not
apply a surface fix and re-patch when the same symptom returns.

## 3. Plan, then phase, then wait

1. **Interview.** If the idea is fuzzy, use the `grill-me` skill before writing anything.
   If the idea is clear, go straight to the plan.
2. **Plan.** Write a detailed plan to `agents/<feature>.md` (or `prd.md` when it is a new
   product). Use the `devise-plan` skill. Include what to do *and why*, broken into
   3-6 phases, each with a verifiable acceptance condition.
3. **Review.** The user reviews the plan. Do not start coding.
4. **Phase by phase.** Use the `phased-implementation` skill. Implement one phase, verify
   it, commit it, then **stop and wait for the user to say proceed.** Never run ahead into
   the next phase. The next phase only starts when the user says "proceed" and, when tests
   exist, the current phase's tests pass.
5. **Handoff.** If the work will span sessions, use the `session-handoff` skill so the next
   session can resume without re-discovery.

## 4. The `agents/` folder (Latch exception)

`agents/` holds the project docs: `harness.md`, `architecture.md`, `plan.md`, `blog.md`, and
later planning and verification artifacts such as `tdd-results.html` and screenshots.

In this repository, unlike the machine-wide rule:

- `agents/` is **tracked on the `docs` branch only.** On `main` and feature branches it stays in
  `.gitignore`. The `docs` branch is the single source of truth for the project docs.
- Read `agents/harness.md`, `agents/architecture.md` and `agents/plan.md` from the `docs` branch
  before starting work (`git show docs:agents/plan.md`, or a worktree of `docs`).
- When a design decision changes, update the matching doc on the `docs` branch in the same
  piece of work, as its own `docs:` commit.
- Do not edit docs unless the work requires it or the user asks. Do not merge `docs` into
  `main` unless the user asks.
- The `grill-me` and `tdd` skills say `agents/` must never be committed. In this repository,
  follow this section instead: their output goes to `agents/` and is committed on `docs`.
- Never place planning docs, PRDs, or scratch markdown at the repo root either
  (`PRD.md`, `Techstack.md`, `plan.md`, blog outlines) — they will be committed by accident
  and the user will have to un-commit them.
- Reuse existing files in `agents/`; update, do not recreate.

## 5. Git

- **Never commit to `master` or `main`.** Create a feature branch
  (`ft/short_description` or `<feature>-redesign`) and let the user verify and merge.
- **One commit per meaningful step.** Not per file, not per line, not batched at the end.
- **Format:** `feat: one line description` — prefixes `feat` `fix` `chore` `update` `docs` `test`.
  Lowercase, single line, imperative.
- **Banned in commit messages:** phase or step numbers ("implemented phase 1", "step 2 done"),
  emojis, corporate jargon ("scaffolded", "leveraged", "robust", "seamless"), and filler.
  The diff already implies the phase. Do not rewrite history or amend commits unless asked.
- Commit author must match the repo's existing history. If `git config user.name` disagrees
  with prior commit authors, ask before committing.
- Verify lint, typecheck and tests pass *before* committing. A failing check is a blocker,
  not a note.

## 6. Verify before you say "done"

Never report success you have not observed.

- Run the project's real commands and quote the actual output. Do not infer success.
- If the change affects a running app: start it, `curl` the URL, and confirm a real response.
  Reporting a server as working when it is not is a recurring failure.
- If the change touches UI, verify visually with `agent-browser` and capture a screenshot.
  Use the `tdd` skill for the full red/green plus evidence loop.
- If a fix touches shared layout, theme, or navigation, re-check the **whole affected page**,
  not just the element you changed. Breaking an adjacent feature is the most common defect.
- End with how the user can run and verify it themselves: exact commands, exact URLs.

## 7. Secrets and environment

- **Never invent an environment variable name or a placeholder secret value.**
- When asked for a `.env`, grep the code for what is actually read, write every name with an
  **empty** value, and tell the user which ones to fill. Do not add random values.
- `.env` and `*.local` are gitignored, always.
- In Next.js: anything the browser reads must be `NEXT_PUBLIC_*`. `DATABASE_URL`,
  `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` and similar are server-only and must never be
  prefixed, or they will be missing at runtime.
- Never commit credentials, and keep them out of logs, telemetry and error messages.
- Reference env vars by name only in any file you write. Never copy a real value from
  `auth.json`, `.env`, or the environment into code, docs, or commits.

## 8. Changing code

- **Simplicity first.** Minimum code that solves the problem asked for. No speculative
  abstractions, no unrequested configurability, no error handling for impossible states.
  If it is 200 lines and could be 50, rewrite it as 50.
- **Surgical changes.** Touch only what the request requires. Do not reformat adjacent code,
  do not "improve" neighbouring comments, do not refactor what is not broken. If you notice
  unrelated dead code, mention it, do not delete it. Remove only the orphans *your* change created.
- **Match the existing style**, even where you would have chosen differently.
- Prefer the simplest viable version. The user routinely asks to cut scope with "for now"
  (single user, CSV/JSON only, one dataset at a time, localStorage, ephemeral). Honour that;
  do not build for a scale that was explicitly deferred.
- Do not dynamically fetch or render things at runtime when a static value is enough
  ("that looks overkill", "it is taking too much time to get the response").
- Set up a git repo when asked, keep scratch files untracked, keep one repo per product.

## 9. Writing style (docs, READMEs, HTML, commit bodies, notebooks)

- Plain English. Explain as if to a junior engineer, with a concrete example when it helps.
- **No emojis. No em-dashes. No corporate jargon, buzzwords, or filler adjectives.**
- No unnecessary comments in code.
- Do not over-complicate the explanation. Do not narrate internal reasoning at length, but
  do tell the user what you are doing or about to do next as you work.
- The user wants detail and wants to understand, in simple words, not short answers.
- When writing a doc, double-check the facts before writing them, then write them down.
- Screenshots referenced from a generated HTML page must actually resolve.

## 10. Environment facts (this machine)

- Linux, home `/home/prtk`. Projects live under `/home/prtk/Documents/Projects/`.
  Some paths contain spaces (`Tacheon Assignment/code-tacheon`) — quote them.
- **Node work uses `pnpm`.** Do not introduce npm or yarn lockfiles into a pnpm repo.
  Python uses `pip` with a `requirements.txt` and a venv (`venv/` or `.venv/`).
- Common stack: TypeScript, Next.js (App Router), React, Tailwind, shadcn/ui, Drizzle or
  Prisma, Turso/libSQL, Upstash Redis, Qdrant, FastAPI + uvicorn, pandas, Vitest, pytest,
  Playwright and `agent-browser`, Docker, Vercel, Google Cloud, GitHub Actions, `gh`.
- **The `sqlite3` CLI is not installed.** Use `python3 -m sqlite3 <db>` or a short
  `python3` script with the `sqlite3` module. Open databases read-only when analysing.
- **Port 3000 and 11434 are often already in use** (Next dev, Ollama). Check before starting
  a server, and prefer not to occupy a port the user wants. Do not leave dev servers
  running when you finish; the user often wants to start the server themselves.
- Common ports: 3000/3001 Next, 8000 FastAPI, 4319 / 4312 demo apps, 6333 Qdrant, 11434 Ollama.
- Timezone is Asia/Kolkata (+05:30). Relevant when backdating commits.
- Desktop is Hyprland + Waybar + Kanshi on Wayland, driven from dotfiles in `/home/prtk/.config`.
- In this repo, check `.agents/skills/` first. Machine-wide skills live in
  `/home/prtk/.agents/skills/` (about 60). Check there before hand-rolling a
  process: `grill-me`, `devise-plan`, `phased-implementation`, `tdd`, `session-handoff`,
  `agent-browser`, `shadcn`, `next-best-practices`, `no-ai-slop`, `critique`.
- `webfetch` fails often. Prefer `curl` via bash, or `gh` for GitHub, or `agent-browser`.

## 11. Never do these

- Never claim a test, build, or verification passed without running it and reading the output.
- Never rewrite git history, amend, force-push, or reset without being asked.
- Never remove or rewrite the user's commits, co-author trailers, or commit spacing.
- Never create a branch the user did not ask for, and never touch `master`/`main`.
- Never leave placeholder text, `TODO`, or stub code behind after a "done" report.
- Never install global packages or change system config without asking.
- Never run a destructive git or filesystem command without naming it and getting a yes.

## 12. Latch specifics

- **What Latch is:** an AI agent harness for Python test-suite work, plus `latch-bench`, a
  benchmark that measures it. The benchmark is the centre of the project. Details are in
  `agents/architecture.md` on the `docs` branch.
- **How the user works on it:** the agent writes the code, then explains in plain English what
  it does and why. The goal is learning how a harness works, not speed. There is no deadline.
- **Phases:** follow `agents/plan.md`. One phase at a time; stop after each and wait for
  "proceed". Tick the phase checklist on the `docs` branch as work lands.
- **Provider:** OpenCode Go only for now. Primary model `deepseek-v4.1-flash`, comparison model
  `glm-5.3-flash`. Other providers come later. The API key is read from the environment and
  never logged or passed into a container.
- **Python tooling:** this repo uses `uv` (see `agents/architecture.md` section 8), overriding
  the `pip` + `requirements.txt` default in section 10.
- **Data:** only open-source code is ever sent to the model. Never point Latch at employer code.
- **Skills for this repo** live in `.agents/skills/`: `grill-me` (stress-test a plan), `tdd`
  (red/green loop with evidence), `design-taste-frontend` (UI work such as the HTML eval report).
