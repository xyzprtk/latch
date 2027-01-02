# Changelog

## Unreleased

- `latch run --apply`, `latch resume --apply` and `latch chat` no longer write to the original folder. Changes stay in a patch until Latch can verify them.
- The terminal app shows how each turn stopped, which files changed, and how to apply the patch by hand.
- Patches contain only what the agent changed. Files you edited too are left out, for you to merge by hand. Patches are kept when the provider's usage limit is reached.
- Saved patches now work with `git apply` for empty files, binary files, and files with no final newline.

## 1.0.0

- Latch agent harness with file, search, shell, test, and coverage tools.
- Hardened container sandbox, permission policy, session log, resume, and trace timeline.
- Context clearing, compaction, prompt cache hygiene, and doom-loop detection.
- Forty-task benchmark across five test-suite families with hidden mutants, benign source controls, and host-side graders.
- Latch and OpenCode CLI harness comparison on four OpenCode Go models.
- Markdown and HTML reports with task-sliced intervals, failure breakdowns, and paired comparisons.
- Replayed offline demo that needs no provider key or network access.
