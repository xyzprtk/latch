---
name: tdd
description: >
  Test-driven development with browser visual verification and a live HTML results report.
  Use this skill whenever the user wants to build features or fix bugs test-first, mentions
  "red-green", "TDD", "write tests first", "integration tests", or wants to run tests and
  see results. Triggers on any coding task where tests should drive implementation. Always
  use this skill for new feature work even if the user doesn't say "TDD" — proactively
  suggest the red-green loop. Also triggers when the user asks to verify UI visually or
  check what the browser renders.
---

# Test-Driven Development

TDD is the red → green loop. This skill extends the standard loop with two additions:
1. **Browser verification** — after tests pass, use `agent-browser` to visually verify the result in a real browser
2. **HTML results report** — a live file (`agents/tdd-results.html`) updated after every test cycle, showing test outcomes and any visual failure screenshots

Every section applies on every cycle — consult them before and during the loop, not after.

When exploring the codebase, read `CONTEXT.md` (if it exists) so test names and interface vocabulary match the project's domain language, and respect ADRs in the area you're touching.

---

## Setup

Before the first cycle:

1. **Check for `agents/` folder** at the project root. If it doesn't exist, create it, **add it to `.gitignore` before writing anything into it**, and tell the user. Never commit `agents/tdd-results.html`, its screenshots, or anything else under `agents/`.
2. **Create `agents/tdd-results.html`** if it doesn't exist yet. Use the template in `references/report-template.html`. This file will be updated after every cycle — never delete it, only update it. Confirm every screenshot path it references actually resolves on disk, or the report renders with broken images.
3. **Confirm seams** — before writing any test, write down the seams under test and confirm with the user. No test is written at an unconfirmed seam.
4. **Detect the test runner** — check `package.json`, `vitest.config.*`, `jest.config.*`, or project conventions. Use whatever is already configured. If none found, ask.

---

## The Loop

Each cycle is one vertical slice: one failing test → just enough code to pass it → browser check (if UI-visible) → update report → repeat.

### Step 1 — Red

Write a single failing test at a pre-agreed seam. Run it and confirm it fails for the right reason (not a setup error). See `references/tests.md` for good/bad test examples and `references/mocking.md` for mocking guidelines.

### Step 2 — Green

Write the minimum code to make the test pass. Run the test. If it passes, move on. If not, fix the code (not the test) and re-run. Do not add code for future tests.

### Step 3 — Browser Verification (UI work only)

If the cycle touches anything visible in a browser (a component, a page, a style change):

1. Use `agent-browser` to open or refresh the relevant URL
2. Visually inspect the rendered output
3. If a test **explicitly failed a visual assertion**, take a screenshot and embed it in the report
4. Record the browser outcome in the report (pass / visual issue + screenshot)

Skip this step entirely for pure logic, API, or non-UI code.

### Step 4 — Update the HTML Report

After every cycle (pass or fail), update `agents/tdd-results.html`:

- Add a new row to the results table for this cycle's test
- Status: ✅ green / ❌ red / 👁 visual issue
- Include: test name, file, duration, timestamp, and any screenshot (inline base64 or relative path)
- The report must be self-contained and openable by the user at any time

See `references/report-template.html` for the exact HTML structure and CSS to use.

### Step 5 — Next Slice

Return to Step 1 with the next behaviour. Stop when the agreed behaviour is fully covered.

---

## What a good test is

Tests verify behavior through public interfaces, not implementation details. Code can change entirely; tests shouldn't. A good test reads like a specification — "user can checkout with valid cart" tells you exactly what capability exists — and survives refactors because it doesn't care about internal structure.

See `references/tests.md` for examples and `references/mocking.md` for mocking guidelines.

---

## Seams — where tests go

A **seam** is the public boundary you test at: the interface where you observe behavior without reaching inside. Tests live at seams, never against internals.

**Test only at pre-agreed seams.** Before writing any test, write down the seams under test and confirm them with the user. No test is written at an unconfirmed seam. Ask: "What's the public interface, and which seams should we test?"

---

## Anti-patterns

- **Implementation-coupled** — mocks internal collaborators, tests private methods, or verifies through a side channel. The tell: the test breaks when you refactor but behavior hasn't changed.
- **Tautological** — the assertion recomputes the expected value the way the code does. Expected values must come from an independent source of truth — a known-good literal, a worked example, the spec.
- **Horizontal slicing** — writing all tests first, then all implementation. Work in **vertical slices** instead — one test → one implementation → repeat.

---

## Rules of the loop

- **Red before green.** Write the failing test first, then only enough code to pass it.
- **One slice at a time.** One seam, one test, one minimal implementation per cycle.
- **Refactoring is not part of the loop.** It belongs to the review stage, not the red → green cycle.
- **Report is always current.** Never end a cycle without updating `agents/tdd-results.html`.
- **Browser step is non-blocking.** A visual issue is noted in the report but does not block the next cycle unless the user says so.

---

## Reference files

Read these as needed — don't load all upfront:

- `references/tests.md` — good and bad test examples
- `references/mocking.md` — mocking guidelines and patterns
- `references/report-template.html` — the exact HTML/CSS template for the results report
