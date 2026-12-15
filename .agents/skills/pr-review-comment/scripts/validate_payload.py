#!/usr/bin/env python3
"""Validate GitHub PR review JSON payload before POSTing to /pulls/<pr>/reviews.

Checks schema, single/multi-line invariants, optional right-side diff hunk bounds
against pr.numbered.diff (preventing HTTP 422), and outbound Ascend chip naming.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_text_conventions():
    mod_name = "check_text_conventions"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = REPO_ROOT / "scripts/check_text_conventions.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec and spec.loader, f"Cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_text_conventions = _load_text_conventions()

ALLOWED_EVENTS = {"COMMENT", "REQUEST_CHANGES", "APPROVE"}
DIFF_FILE_RE = re.compile(r"^diff --git a/.+ b/(.+)$")
NUMBERED_LINE_RE = re.compile(r"^\s*(\d+) [ +] ")


def parse_numbered_diff_lines(diff_text: str) -> dict[str, set[int]]:
    """Return {path: set(valid_right_line_numbers)} from pr.numbered.diff."""
    valid: dict[str, set[int]] = {}
    current_path: str | None = None
    for raw in diff_text.splitlines():
        m = DIFF_FILE_RE.match(raw)
        if m:
            current_path = m.group(1)
            valid.setdefault(current_path, set())
            continue
        if current_path is not None:
            lm = NUMBERED_LINE_RE.match(raw)
            if lm:
                valid[current_path].add(int(lm.group(1)))
    return valid


def validate_payload(
    payload: dict,
    expected_commit_id: str | None = None,
    diff_lines: dict[str, set[int]] | None = None,
) -> list[str]:
    errors: list[str] = []
    for req in ("commit_id", "event", "body", "comments"):
        if req not in payload:
            errors.append(f"Missing required top-level field '{req}'.")
    if errors:
        return errors

    commit_id = payload["commit_id"]
    if not isinstance(commit_id, str) or len(commit_id) < 7:
        errors.append("Field 'commit_id' must be a valid commit SHA string.")
    elif expected_commit_id and commit_id != expected_commit_id:
        errors.append(f"commit_id '{commit_id}' does not match expected headRefOid '{expected_commit_id}'.")

    event = payload["event"]
    if event not in ALLOWED_EVENTS:
        errors.append(f"Invalid event '{event}'; must be one of {sorted(ALLOWED_EVENTS)}.")

    if not isinstance(payload["body"], str):
        errors.append("Field 'body' must be a string (use '' when empty).")

    comments = payload["comments"]
    if not isinstance(comments, list):
        errors.append("Field 'comments' must be a list.")
        return errors

    if event == "COMMENT" and 1 <= len(comments) <= 2 and payload["body"].strip():
        errors.append(
            "For 1-2 routine COMMENT inline suggestions, leave top-level 'body' empty (\"\")."
        )

    for idx, c in enumerate(comments):
        prefix = f"comments[{idx}]"
        if not isinstance(c, dict):
            errors.append(f"{prefix}: must be an object.")
            continue
        path = c.get("path")
        body = c.get("body")
        if not isinstance(path, str) or not path:
            errors.append(f"{prefix}: missing non-empty 'path'.")
        if not isinstance(body, str) or not body.strip():
            errors.append(f"{prefix}: missing non-empty 'body'.")
        else:
            for err in _text_conventions.check_review_text(body):
                errors.append(f"{prefix}: {err}")

        if c.get("subject_type") == "file":
            for forbidden in ("line", "start_line", "side", "start_side"):
                if forbidden in c:
                    errors.append(f"{prefix}: file-level comment must omit '{forbidden}'.")
            if diff_lines is not None and isinstance(path, str) and path not in diff_lines:
                errors.append(f"{prefix}: path '{path}' not found in PR diff.")
            continue

        line = c.get("line")
        side = c.get("side")
        start_line = c.get("start_line")
        start_side = c.get("start_side")

        if not isinstance(line, int) or line <= 0:
            errors.append(f"{prefix}: inline comment requires positive integer 'line'.")
        if side != "RIGHT":
            errors.append(f"{prefix}: inline comment must set side='RIGHT' (got {side!r}).")

        if start_line is not None or start_side is not None:
            if not isinstance(start_line, int) or not isinstance(line, int) or start_line >= line:
                errors.append(f"{prefix}: multi-line comment requires start_line < line (omit start_line/start_side for single-line).")
            if start_side != "RIGHT":
                errors.append(f"{prefix}: multi-line comment must set start_side='RIGHT' (got {start_side!r}).")

        if diff_lines is not None and isinstance(path, str):
            if path not in diff_lines:
                errors.append(f"{prefix}: path '{path}' not found in PR diff (would HTTP 422).")
            else:
                valid_set = diff_lines[path]
                if isinstance(line, int) and line not in valid_set:
                    errors.append(f"{prefix}: line {line} in '{path}' is outside diff hunks (would HTTP 422); use a Permalink or code excerpt.")
                if isinstance(start_line, int) and start_line not in valid_set:
                    errors.append(f"{prefix}: start_line {start_line} in '{path}' is outside diff hunks (would HTTP 422).")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a GitHub PR review JSON payload.")
    parser.add_argument("payload", type=Path, help="Path to JSON payload file")
    parser.add_argument("--diff", type=Path, default=None, help="Path to pr.numbered.diff for hunk bounds check")
    parser.add_argument("--head-sha", default=None, help="Expected headRefOid to match commit_id")
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.payload.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: Invalid JSON in {args.payload}: {exc}", file=sys.stderr)
        return 1

    diff_lines = parse_numbered_diff_lines(args.diff.read_text(encoding="utf-8")) if args.diff else None
    errors = validate_payload(data, expected_commit_id=args.head_sha, diff_lines=diff_lines)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK ({len(data['comments'])} comments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
