#!/usr/bin/env python3
"""Validate SGLang PR titles, Gitmoji commit messages, and upstream Ascend chip naming.

Pure stdlib (Python 3.9+). Run directly or import functions in tests.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GITMOJI_TABLE = REPO_ROOT / ".agents/skills/gitmoji-commit/references/gitmoji-table.md"

PR_TYPES = ("Feat", "Fix", "Refactor", "Perf", "Doc", "Test", "CI", "Chore")
HARDWARE_BRAND_CASES = {"Intel", "Apple", "Huawei", "Ascend"}
CUSTOM_GITMOJI_CODES = {":robot:"}

COMMIT_RE = re.compile(
    r"^(?P<emoji>:[a-z0-9_+-]+:) (?P<type>[a-z]+)(?:\((?P<scope>[A-Za-z0-9._/-]+)\))?: (?P<subject>.+)$"
)
PR_TITLE_RE = re.compile(
    r"^\[(?P<type>[A-Za-z]+)\] (?:\[(?P<hw>[A-Za-z0-9_-]+)\] )?"
    r"(?P<scope>[A-Za-z0-9._/-]+): (?P<emoji>:[a-z0-9_+-]+:) (?P<title>\S.*)$"
)
RAW_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
INFORMAL_CHIP_RE = re.compile(r"\b(A5|A2|A3)\b")
CHIP_REPLACEMENTS = {
    "A5": "Ascend 950 (or 950 / Ascend950*)",
    "A2": "Ascend 910B",
    "A3": "Ascend 910C",
}
FLATTERY_RE = re.compile(
    r"^\s*(?:good catch|good point|great suggestion|thanks for pointing this out|makes sense)\b",
    re.IGNORECASE,
)


def load_gitmoji_codes(table_path: Path = GITMOJI_TABLE) -> set[str]:
    codes = set(CUSTOM_GITMOJI_CODES)
    if table_path.is_file():
        codes.update(re.findall(r"`(:[a-z0-9_+-]+:)`", table_path.read_text(encoding="utf-8")))
    return codes


def strip_code_spans(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]+`", "", text)


def check_ascend_names(text: str) -> list[str]:
    cleaned = strip_code_spans(text)
    errors: list[str] = []
    for match in INFORMAL_CHIP_RE.finditer(cleaned):
        chip = match.group(1)
        errors.append(
            f"Informal Ascend chip name '{chip}' in upstream text; use {CHIP_REPLACEMENTS[chip]} instead."
        )
    return errors


def check_review_text(text: str) -> list[str]:
    """Validate outbound PR review comment or reply text (single source of truth)."""
    cleaned = strip_code_spans(text)
    errors = check_ascend_names(text)
    if FLATTERY_RE.search(cleaned):
        errors.append(
            "Remove filler/flattery opener ('Good catch!' / 'Good point!' / 'Great suggestion!' / 'Makes sense!')."
        )
    return errors


def check_pr_title(title: str, valid_codes: set[str] | None = None) -> list[str]:
    if title != title.strip():
        return ["PR title must not have leading or trailing whitespace."]
    if re.match(r'^Revert ".+"$', title):
        return []
    codes = valid_codes if valid_codes is not None else load_gitmoji_codes()
    errors: list[str] = []
    if RAW_EMOJI_RE.search(title):
        errors.append("PR title must use :gitmoji_code: text codes instead of raw Unicode emoji.")
    m = PR_TITLE_RE.match(title)
    if not m:
        errors.append(
            "PR title must match '[Type] [Hardware] scope: :gitmoji_code: English title' "
            "(or '[Type] scope: :gitmoji_code: English title'), with :gitmoji_code: placed after 'scope: '."
        )
        return errors
    pr_type, hw, emoji, body = m.group("type"), m.group("hw"), m.group("emoji"), m.group("title")
    if pr_type not in PR_TYPES:
        errors.append(f"Invalid PR Type '[{pr_type}]'; use one of {', '.join(PR_TYPES)} (use GitHub Draft instead of [WIP]).")
    if hw is not None and not (hw.isupper() or hw in HARDWARE_BRAND_CASES):
        errors.append(
            f"Invalid hardware tag '[{hw}]'; use ALL_CAPS (e.g. [NPU], [AMD]) or brand case ({', '.join(sorted(HARDWARE_BRAND_CASES))})."
        )
    if emoji not in codes:
        errors.append(f"Unknown gitmoji code '{emoji}'; pick an official code from .agents/skills/gitmoji-commit/references/gitmoji-table.md.")
    if "  " in title:
        errors.append("Use a single space between PR title segments.")
    if CJK_RE.search(body):
        errors.append("Upstream SGLang PR title must be in English.")
    errors.extend(check_ascend_names(body))
    return errors


def check_commit_msg(
    subject: str, repo: str = "main", valid_codes: set[str] | None = None
) -> list[str]:
    if subject != subject.strip():
        return ["Commit subject must not have leading or trailing whitespace."]
    codes = valid_codes if valid_codes is not None else load_gitmoji_codes()
    errors: list[str] = []
    if RAW_EMOJI_RE.search(subject):
        errors.append("Commit message must use :gitmoji_code: text codes instead of raw Unicode emoji.")
    m = COMMIT_RE.match(subject)
    if not m:
        errors.append("Commit subject must match ':gitmoji_code: type(scope): subject'.")
        return errors
    emoji, body = m.group("emoji"), m.group("subject")
    if emoji not in codes:
        errors.append(f"Unknown gitmoji code '{emoji}'; pick an official code from .agents/skills/gitmoji-commit/references/gitmoji-table.md.")
    if repo == "main":
        if not CJK_RE.search(body):
            errors.append(
                "Main-repo (sglang-forge) commit subject must be in Chinese; pass --repo upstream for English commits."
            )
    elif repo == "upstream":
        if CJK_RE.search(body):
            errors.append("Upstream commit subject must be in English.")
        if len(body) > 50:
            errors.append(f"Upstream commit subject exceeds 50 chars ({len(body)} chars); shorten it.")
        errors.extend(check_ascend_names(body))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate upstream PR titles, commit messages, and Ascend chip names.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pr = sub.add_parser("pr-title", help="Validate an upstream SGLang PR title")
    p_pr.add_argument("title")

    p_cm = sub.add_parser("commit-msg", help="Validate a Gitmoji commit subject")
    p_cm.add_argument("--repo", choices=("main", "upstream"), default="main")
    p_cm.add_argument("subject")

    p_an = sub.add_parser("ascend-names", help="Check outbound text or file for informal A2/A3/A5 names")
    p_an.add_argument("target", help="Text string, or file path when --file is set")
    p_an.add_argument("--file", action="store_true")

    p_rr = sub.add_parser("review-reply", help="Check outbound PR review reply for flattery openers and Ascend chip names")
    p_rr.add_argument("target", help="Reply text string, or file path when --file is set")
    p_rr.add_argument("--file", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "pr-title":
        errors = check_pr_title(args.title)
    elif args.cmd == "commit-msg":
        errors = check_commit_msg(args.subject, repo=args.repo)
    elif args.cmd == "review-reply":
        text = Path(args.target).read_text(encoding="utf-8") if args.file else args.target
        errors = check_review_text(text)
    else:
        text = Path(args.target).read_text(encoding="utf-8") if args.file else args.target
        errors = check_ascend_names(text)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
