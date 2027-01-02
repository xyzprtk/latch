# Changelog

## Unreleased

- `latch run --apply`, `latch resume --apply` and `latch chat` no longer write to the original folder. Changes stay in a patch until Latch can verify them.
- Sessions no longer receive files that may hold secrets, files that Git ignores, or links that lead outside the folder. Latch lists what it left out. Use `--include` for an ignored file that your tests need. Sessions from older versions cannot be resumed, because they may hold such files.
- Latch stops if your folder changes while it is being copied, or if the state folder and the project overlap.
- Latch asks for your agreement to the folder, the provider's address and the data it sends, and asks again when one of them changes. Earlier consents are asked again.
- `latch resume` uses the provider address the session started with. Before, it always used OpenCode Go. It asks first if your settings now give another address.
- With another provider address, Latch no longer sends your API key to the OpenCode Go usage check.
- Known secrets are hidden in what the model receives, in session logs, and in traces and exports.
- Session files are private to your user. Sessions are removed 30 days after their last use, and `latch delete` removes one at once.
- Patches combine your edits with the agent's when they touch different parts of a file, and include changed permissions.
- The terminal app shows how each turn stopped, which files changed, and how to apply the patch by hand.
- Patches contain only what the agent changed. Files where your edits overlap are left out, for you to merge by hand. Patches are kept when the provider's usage limit is reached.
- Saved patches now work with `git apply` for empty files, binary files, and files with no final newline.

## 1.0.0

- Latch agent harness with file, search, shell, test, and coverage tools.
- Hardened container sandbox, permission policy, session log, resume, and trace timeline.
- Context clearing, compaction, prompt cache hygiene, and doom-loop detection.
- Forty-task benchmark across five test-suite families with hidden mutants, benign source controls, and host-side graders.
- Latch and OpenCode CLI harness comparison on four OpenCode Go models.
- Markdown and HTML reports with task-sliced intervals, failure breakdowns, and paired comparisons.
- Replayed offline demo that needs no provider key or network access.
