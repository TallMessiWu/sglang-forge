---
name: pr-review-comment
description: Draft, batch, and post GitHub PR review comments (inline line/block selections with self-contained context, or top-level comments for architecture-only feedback). Use when writing or submitting review comments on a GitHub PR, especially upstream sgl-project/sglang or sgl-project/sgl-kernel-npu PRs. Do not use for writing PR descriptions (use pr) or local branch audits (use code-review).
---

# PR Review Comments

Write concise, maintainer-style PR review comments, bundle every inline comment from one review round into a single GitHub PR Review submission, and verify the live diff before posting.

## Workflow

### 1. Inspect live PR state

1. Fetch the current `headRefOid`, full diff, and existing review comments (`gh pr view <pr> --repo <owner>/<repo> --json headRefOid,comments,reviews` and `gh pr diff`).
2. Compute exact right-side (`+` / unchanged) line numbers directly from the diff hunks; never guess line numbers from file reads alone.

### 2. Choose the comment form

- **Default to inline line/block comments**: attach code-level feedback directly to the target diff lines via one batched `POST /repos/<owner>/<repo>/pulls/<pr>/reviews` call, paired with a brief summary `body` (`EVENT`: `COMMENT` or `REQUEST_CHANGES`). Never post separate single comments one by one (avoids notification spam).
- **Use a top-level PR comment only for high-level architecture feedback** that spans the overall design and cannot anchor naturally to specific code blocks.
- **Add ```` ```suggestion ```` blocks** for small, drop-in replacements when the entire replacement cleanly fits the selected lines (match exact indentation).

### 3. Keep every inline comment self-contained

Every inline comment must make complete sense **on its own**, without forcing the author to open the source file and hunt for context:

- **Include immediate context in the line selection**: select enough contiguous lines within the hunk (for example, the gating guard 1–2 lines above a redundant fallback check) so the highlighted snippet tells the whole story.
- **Handle far-apart code, cross-hunk code, or diff-truncated lines without bloating the selection**:
  - Do not span dozens of unrelated lines inside one `start_line`–`line` selection (keeps highlights readable and preserves one-click `suggestion` applicability).
  - Anchor the selection on the primary trigger site inside the diff hunk, then bring in the related site inside the comment body using either:
    - a standalone same-repo GitHub **Permalink** with exact commit SHA and `#L<start>-L<end>` on its own line (`https://github.com/<owner>/<repo>/blob/<commit_sha>/<path>#L64-L72`, which GitHub renders as an embedded code card), or
    - a **short quoted snippet** with explicit line numbers (`# path/to/file.py (lines 64-72)`) when referencing lines just outside the diff hunk.
- **File-wide or repeated patterns**: use a file-level comment (`subject_type: "file"`) for scattered issues within one file, or write one thorough inline comment on the most representative site and briefly name sibling call sites (`and similarly in ...`) instead of repeating the same comment across every file.

### 4. Apply tone, precision, and naming rules

- **Brief direct opening**: open summary/top-level reviews directly (`Thanks for the PR.` or `Thanks for the update — ...`). Skip generic praise and never restate contract details the author already wrote in the PR description.
- **Zero scope inflation**: verify counts, affected paths, and cold-path vs. hot-path claims against the live diff (e.g., write `~23 calls`, never label init/weight-load paths as `hot-path`).
- **Clear actionable requests**: prefer polite direct requests (`Could you ...?`) over open-ended hedging (`What do you think about ...?`).
- **Self-contained code examples**: start every suggested code block (other than ```` ```suggestion ````) with its file path comment on the first line (e.g. `# python/sglang/kernels/npu_ops.py`).
- **Ascend chip naming**: use official Ascend chip names (`Ascend 950`, `Ascend 910B`, `Ascend 910C`, `Ascend 310P`) per [official chip naming](../../../docs/agents/upstream-conventions.md#对外文本的芯片命名).

### 5. Preview and get explicit approval

Before calling any GitHub write API, present the user with:
- target PR + `headRefOid`,
- review event (`COMMENT` / `REQUEST_CHANGES`) and summary body,
- each planned inline comment's file path, line range, and exact body.

Only post after explicit user confirmation.

### 6. Submit one batched review and verify

1. Write the JSON payload inside repo-local gitignored `tmp/` (never system `/tmp`), validate with `python3 -m json.tool`, and post once via `gh api repos/<owner>/<repo>/pulls/<pr>/reviews --method POST --input tmp/<payload>.json`.
2. Verify the returned JSON `state` and inspect `gh api repos/<owner>/<repo>/pulls/<pr>/reviews/<review_id>/comments` (`diff_hunk`, `path`) to confirm every comment landed cleanly with readable context.
3. Remove the temporary payload file in `tmp/`, then report the review link and summary to the user.

## GitHub API Payload Checklist

- **Required review payload fields**: `commit_id` (verified `headRefOid`), `event`, `body`, and `comments`.
- **Single-line inline comment**: set `path`, `line`, `side: "RIGHT"` — **omit `start_line` and `start_side`**.
- **Multi-line inline comment**: set `start_line`, `line` (`start_line < line`), `start_side: "RIGHT"`, `side: "RIGHT"`.
- **Diff hunk boundary rule**: both `start_line` and `line` must resolve inside the PR's diff hunk for that file; lines outside the hunk fail with `HTTP 422 (could not be resolved)`. Never widen a selection past hunk boundaries — quote or Permalink outside lines in `body` instead.
- **Never delete before confirming replacement**: when fixing a posted comment's range, verify whether GitHub accepts the new range first (or edit in-place via `PATCH /repos/<owner>/<repo>/pulls/comments/<comment_id>`) before deleting the old comment.
