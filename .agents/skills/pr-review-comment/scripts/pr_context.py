#!/usr/bin/env python3
"""Fetch live PR metadata, review threads (GraphQL), and line-numbered diff.

Usage:
    python3 .agents/skills/pr-review-comment/scripts/pr_context.py <owner/repo> <pr> [--out tmp/pr<pr>]

Pure stdlib (Python 3.9+); requires `gh` CLI authenticated for GitHub.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

GRAPHQL_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100) {
        nodes {
          id
          isResolved
          isOutdated
          path
          startLine
          line
          originalStartLine
          originalLine
          comments(first: 50) {
            nodes {
              databaseId
              author { login }
              createdAt
              commit { oid }
              originalCommit { oid }
              body
            }
          }
        }
      }
    }
  }
}
"""

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        sys.stderr.write(f"Command failed ({res.returncode}): {' '.join(cmd)}\n")
        if res.stderr:
            sys.stderr.write(res.stderr + "\n")
        sys.exit(res.returncode)
    return res.stdout


def _number_diff(diff_text: str) -> str:
    out: list[str] = []
    right_line: int | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            right_line = None
            out.append(raw)
        elif raw.startswith("@@ "):
            m = HUNK_RE.match(raw)
            right_line = int(m.group(1)) if m else None
            out.append(raw)
        elif right_line is not None:
            if raw.startswith("+"):
                out.append(f"{right_line:6d} + {raw[1:]}")
                right_line += 1
            elif raw.startswith("-"):
                out.append(f"       - {raw[1:]}")
            elif raw.startswith(" "):
                out.append(f"{right_line:6d}   {raw[1:]}")
                right_line += 1
            else:
                out.append(raw)
        else:
            out.append(raw)
    return "\n".join(out) + ("\n" if diff_text.endswith("\n") else "")


def _format_threads(threads: list[dict]) -> str:
    lines: list[str] = [f"# Review Threads ({len(threads)})\n"]
    for idx, t in enumerate(threads, 1):
        cur_range = f"{t.get('startLine')}-{t.get('line')}"
        orig_range = f"{t.get('originalStartLine')}-{t.get('originalLine')}"
        status = (
            f"resolved={t.get('isResolved')} | outdated={t.get('isOutdated')}"
        )
        lines.append(
            f"## Thread {idx}: `{t.get('path')}` (line={cur_range}, orig={orig_range}) [{status}]\n"
        )
        for c in (t.get("comments") or {}).get("nodes", []):
            author = (c.get("author") or {}).get("login") or "unknown"
            orig_sha = ((c.get("originalCommit") or {}).get("oid") or "")[:10]
            cur_sha = ((c.get("commit") or {}).get("oid") or "")[:10]
            lines.append(
                f"### @{author} (`dbId={c.get('databaseId')}`, `{c.get('createdAt')}`, orig=`{orig_sha}`, cur=`{cur_sha}`)\n"
            )
            lines.append((c.get("body") or "").strip() + "\n")
    return "\n".join(lines)


def _format_summary(pr: dict, threads: list[dict]) -> str:
    lines: list[str] = []
    author = (pr.get("author") or {}).get("login") or "unknown"
    lines.append(f"# {pr.get('title')}\n")
    lines.append(f"- **URL**: {pr.get('url')}")
    lines.append(
        f"- **State**: `{pr.get('state')}` | **Draft**: `{pr.get('isDraft')}` | **Mergeable**: `{pr.get('mergeable')}`"
    )
    lines.append(
        f"- **Author**: `@{author}` | **Base**: `{pr.get('baseRefName')}` <- **Head**: `{pr.get('headRefName')}`"
    )
    lines.append(f"- **headRefOid**: `{pr.get('headRefOid')}`")

    checks = pr.get("statusCheckRollup") or []
    failing = [
        c.get("name") or c.get("context") or "unknown"
        for c in checks
        if (c.get("conclusion") or c.get("state")) in ("FAILURE", "ERROR", "TIMED_OUT")
    ]
    pending = [
        c.get("name") or c.get("context") or "unknown"
        for c in checks
        if (c.get("status") or c.get("state")) in ("IN_PROGRESS", "QUEUED", "PENDING")
    ]
    lines.append(
        f"- **Checks**: total={len(checks)}, failing={len(failing)} {failing[:5]}, pending={len(pending)}"
    )

    lines.append("\n## Commits")
    for c in pr.get("commits") or []:
        oid = (c.get("oid") or "")[:10]
        dt = c.get("committedDate") or ""
        msg = c.get("messageHeadline") or ""
        lines.append(f"- `{oid}` `{dt}` {msg}")

    lines.append("\n## Changed Files")
    for f in pr.get("files") or []:
        lines.append(
            f"- `+{f.get('additions', 0)} -{f.get('deletions', 0)}` `{f.get('path')}`"
        )

    lines.append("\n## Reviews")
    for r in pr.get("reviews") or []:
        ra = (r.get("author") or {}).get("login") or "unknown"
        lines.append(
            f"- `{r.get('submittedAt')}` `@{ra}` state=`{r.get('state')}`"
        )
        body = (r.get("body") or "").strip()
        if body:
            first_line = body.splitlines()[0][:140]
            lines.append(f"  > {first_line}")

    lines.append(f"\n## Review Threads Overview ({len(threads)})")
    for idx, t in enumerate(threads, 1):
        nodes = (t.get("comments") or {}).get("nodes", [])
        authors = []
        for n in nodes:
            login = (n.get("author") or {}).get("login") or "unknown"
            if login not in authors:
                authors.append(login)
        cur_range = f"{t.get('startLine')}-{t.get('line')}"
        lines.append(
            f"- T{idx} `{t.get('path')}` ({cur_range}) "
            f"resolved={t.get('isResolved')} outdated={t.get('isOutdated')} "
            f"msgs={len(nodes)} authors={','.join('@' + a for a in authors)}"
        )

    issue_comments = pr.get("comments") or []
    if issue_comments:
        lines.append(f"\n## Issue Comments ({len(issue_comments)})")
        for c in issue_comments:
            ca = (c.get("author") or {}).get("login") or "unknown"
            first_line = ((c.get("body") or "").strip().splitlines() or [""])[0][:120]
            lines.append(f"- `{c.get('createdAt')}` `@{ca}`: {first_line}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch live PR context for review.")
    parser.add_argument("repo", help="owner/repo (e.g. sgl-project/sglang)")
    parser.add_argument("pr", type=int, help="PR number")
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory (default: tmp/pr<pr>)",
    )
    args = parser.parse_args()

    if "/" not in args.repo:
        sys.exit("repo must be in owner/repo format")
    owner, name = args.repo.split("/", 1)
    out_dir = Path(args.out or os.path.join("tmp", f"pr{args.pr}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    pr_json_str = _run(
        [
            "gh",
            "pr",
            "view",
            str(args.pr),
            "--repo",
            args.repo,
            "--json",
            "title,body,state,isDraft,mergeable,headRefName,headRefOid,"
            "baseRefName,baseRefOid,author,commits,comments,reviews,files,"
            "url,statusCheckRollup",
        ]
    )
    pr = json.loads(pr_json_str)
    (out_dir / "pr_view.json").write_text(pr_json_str, encoding="utf-8")

    gql_str = _run(
        [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={GRAPHQL_THREADS_QUERY}",
            "-F",
            f"owner={owner}",
            "-F",
            f"name={name}",
            "-F",
            f"number={args.pr}",
        ]
    )
    gql = json.loads(gql_str)
    threads = (
        gql.get("data", {})
        .get("repository", {})
        .get("pullRequest", {})
        .get("reviewThreads", {})
        .get("nodes", [])
    )
    (out_dir / "threads.json").write_text(gql_str, encoding="utf-8")

    diff_str = _run(["gh", "pr", "diff", str(args.pr), "--repo", args.repo])
    (out_dir / "pr.diff").write_text(diff_str, encoding="utf-8")
    numbered_diff = _number_diff(diff_str)
    (out_dir / "pr.numbered.diff").write_text(numbered_diff, encoding="utf-8")

    threads_md = _format_threads(threads)
    (out_dir / "threads.md").write_text(threads_md, encoding="utf-8")

    summary_md = _format_summary(pr, threads)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    print(summary_md)
    print(f"Saved full artifacts to: {out_dir}/ (summary.md, threads.md, pr.diff, pr.numbered.diff)")


if __name__ == "__main__":
    main()
