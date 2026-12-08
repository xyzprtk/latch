---
name: grill-me
description: Interview the user relentlessly about a plan or design until reaching shared understanding, resolving each branch of the decision tree. Use when user wants to stress-test a plan, get grilled on their design, or mentions "grill me".
---

Interview me relentlessly about every aspect of this plan until we reach a shared understanding. Walk down each branch of the design tree, resolving dependencies between decisions one-by-one. For each question, provide your recommended answer.

Ask the questions one at a time.

If a question can be answered by exploring the codebase, explore the codebase instead.

When the interview converges, offer to write the result to a file — `agents/prd.md` for a new product, or `agents/<feature>.md` for a feature. Create `agents/` and add it to `.gitignore` before writing anything into it, and never commit it. Offer, do not assume: if the user asked only to be grilled, stop at the questions.
