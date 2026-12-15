"""Main-repo governance, launcher, markdown link, and skill validator contract tests.

Run from repo root:
    ./.venv/bin/python -m pytest tests/test_repo_contracts.py -v
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NON_LAUNCHER_NPU_SCRIPTS = {"npu-cleaner.sh", "npu_fault_kernel.sh"}
TEMPLATE_SHELL_SUFFIXES = ("template.sh", ".template.sh")


def discover_personal_ignored_skills(gitignore_path: Path = REPO_ROOT / ".gitignore") -> list[str]:
    """Derive personal ignored skill names from .gitignore (single source of truth)."""
    skills: list[str] = []
    for line in gitignore_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^/\.agents/skills/([^/]+)/$", line.strip())
        if m:
            skills.append(m.group(1))
    return sorted(set(skills))


def check_executable_script_modes(stage_lines: list[str]) -> list[str]:
    """Ensure runnable tracked scripts carry git executable mode 100755."""
    errors: list[str] = []
    for line in stage_lines:
        if "\t" not in line:
            continue
        meta, path = line.split("\t", 1)
        mode = meta.split()[0]
        is_runnable_sh = path.endswith(".sh") and not path.endswith(TEMPLATE_SHELL_SUFFIXES)
        is_cli_py = (
            path.startswith("scripts/")
            or (path.startswith(".agents/skills/") and "/scripts/" in path)
        ) and path.endswith(".py")
        is_githook = path.startswith(".githooks/")
        if (is_runnable_sh or is_cli_py or is_githook) and mode != "100755":
            errors.append(
                f"{path}: tracked mode is {mode}, expected 100755 (run 'chmod +x {path} && git add {path}')."
            )
    return errors


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


text_conv = _load_module("check_text_conventions", REPO_ROOT / "scripts/check_text_conventions.py")
PR_PAYLOAD_PATH = REPO_ROOT / ".agents/skills/pr-review-comment/scripts/validate_payload.py"
pr_payload = (
    _load_module("validate_payload", PR_PAYLOAD_PATH)
    if PR_PAYLOAD_PATH.is_file()
    else None
)

WEEKLY_VALIDATOR_PATH = REPO_ROOT / ".agents/skills/weekly-report/scripts/validate_report.py"
weekly_report = (
    _load_module("validate_report", WEEKLY_VALIDATOR_PATH)
    if WEEKLY_VALIDATOR_PATH.is_file()
    else None
)


def _github_slugify(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[^\w\s\-\u4e00-\u9fff]", "", s)
    return s.replace(" ", "-")


def _extract_anchors(md_text: str) -> set[str]:
    anchors = set(re.findall(r"""<a\s+id=["']([^"']+)["']""", md_text))
    counts: dict[str, int] = {}
    for line in md_text.splitlines():
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            base = _github_slugify(m.group(1))
            n = counts.get(base, 0)
            anchors.add(base if n == 0 else f"{base}-{n}")
            counts[base] = n + 1
    return anchors


def find_broken_markdown_links(md_files: list[Path]) -> list[str]:
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    anchor_cache: dict[Path, set[str]] = {}
    errors: list[str] = []
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        cleaned = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
        cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
        for m in link_re.finditer(cleaned):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                resolved, anchor = path, target[1:]
            elif "#" in target:
                file_part, anchor = target.split("#", 1)
                resolved = (path.parent / file_part).resolve()
            else:
                resolved, anchor = (path.parent / target).resolve(), None
            if not resolved.exists():
                errors.append(f"{path.relative_to(REPO_ROOT)}: broken link '{target}' (target missing)")
            elif anchor and resolved.is_file() and resolved.suffix == ".md":
                anchors = anchor_cache.setdefault(
                    resolved, _extract_anchors(resolved.read_text(encoding="utf-8"))
                )
                if anchor not in anchors:
                    errors.append(
                        f"{path.relative_to(REPO_ROOT)}: broken anchor '{target}' (missing #{anchor} in {resolved.relative_to(REPO_ROOT)})"
                    )
    return errors


def check_npu_launcher_text(script_name: str, text: str, *, is_llm: bool) -> list[str]:
    errors: list[str] = []
    code_lines = [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    code_body = "\n".join(code_lines)

    if re.search(r"\bgit\s+(?:fetch|checkout|switch|worktree|pull|reset)\b", code_body):
        errors.append(f"{script_name}: launcher must not run git fetch/checkout/switch/worktree.")
    if re.search(r"(?:^|\s)(?:export\s+)?PYTHONPATH=", code_body, re.MULTILINE):
        errors.append(f"{script_name}: NPU launcher must not modify PYTHONPATH.")

    if is_llm and script_name.startswith("qwen"):
        expected_family = "qwen3.5" if script_name.startswith("qwen3.5_") else "qwen3"
        expected_mode = (
            "online" if "_online_" in script_name else "offline" if "_offline_" in script_name else "bf16"
        )
        if re.search(r"\bsglang\s+serve\b", code_body):
            errors.append(
                f"{script_name}: Qwen launcher must delegate to npu_serve_qwen in llm/npu/common/npu-launch.sh instead of duplicating 'sglang serve'."
            )
        m = re.search(
            r"\bnpu_serve_qwen\s+(qwen3(?:\.5)?)\s+(bf16|online|offline)\s+(\S+)\s+\"\$@\"\s*\|\|\s*exit\s+\$\?",
            code_body,
        )
        if not m:
            errors.append(
                f"{script_name}: must call 'npu_serve_qwen {expected_family} {expected_mode} <quant|none> \"$@\" || exit $?' from llm/npu/common/npu-launch.sh."
            )
        else:
            family, mode, quant = m.groups()
            if family != expected_family:
                errors.append(f"{script_name}: npu_serve_qwen family '{family}' does not match expected '{expected_family}'.")
            if mode != expected_mode:
                errors.append(f"{script_name}: npu_serve_qwen mode '{mode}' does not match expected '{expected_mode}'.")
            if mode in ("bf16", "offline") and quant != "none":
                errors.append(f"{script_name}: {mode} mode must pass quant='none' (got '{quant}').")
            if mode == "online" and quant in ("none", "modelslim"):
                errors.append(f"{script_name}: online mode must pass an online quantization method, not '{quant}'.")
        if expected_mode == "online":
            bf16_name = script_name.split("_online_", 1)[0] + "_bf16.sh"
            if f'npu_default_bf16_model_path "$script_dir/{bf16_name}"' not in code_body:
                errors.append(
                    f"{script_name}: online Qwen launcher must derive default MODEL_PATH via npu_default_bf16_model_path \"$script_dir/{bf16_name}\" (single source of truth)."
                )
        return errors

    if not re.search(r"npu_prepare_launch\b.*\|\|\s*exit\s+\$\?", code_body):
        errors.append(f"{script_name}: must guard 'npu_prepare_launch ... || exit $?'.")

    if is_llm and "export ASCEND_USE_FIA=1" not in code_body:
        errors.append(f"{script_name}: LLM NPU serving script must export ASCEND_USE_FIA=1.")

    if "_online_" in script_name and "npu_check_online_model_path" not in code_body:
        errors.append(f"{script_name}: online launcher must call npu_check_online_model_path.")

    is_offline = "_offline_" in script_name or script_name == "ti2v_int8.sh"
    if is_offline:
        if "npu_check_offline_model_path" not in code_body:
            errors.append(f"{script_name}: offline launcher must call npu_check_offline_model_path.")
        if re.search(r"--quantization\s+modelslim\b", code_body):
            errors.append(
                f"{script_name}: offline ModelSlim launcher must rely on quant_model_description.json auto-detection, not '--quantization modelslim'."
            )
    return errors


class RepoContractTests(unittest.TestCase):
    def test_agents_md_line_limit(self):
        lines = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(
            len(lines),
            150,
            f"AGENTS.md has {len(lines)} lines (>150); move task-specific rules to docs/agents/ or on-demand skills.",
        )

    def test_repo_markdown_internal_links_and_anchors(self):
        tracked = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files"], text=True
        ).splitlines()
        md_files = [
            REPO_ROOT / p
            for p in tracked
            if p.endswith(".md") and (REPO_ROOT / p).is_file()
        ]
        for skill in discover_personal_ignored_skills():
            skill_md = REPO_ROOT / ".agents/skills" / skill / "SKILL.md"
            if skill_md.is_file():
                md_files.append(skill_md)

        errors = find_broken_markdown_links(md_files)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_markdown_link_checker_fails_on_real_violation(self):
        # Verify our link checker fails on a missing file and a missing anchor.
        fake_md = REPO_ROOT / "tmp/_test_broken_link_probe.md"
        fake_md.parent.mkdir(parents=True, exist_ok=True)
        try:
            fake_md.write_text(
                "[missing](../docs/does-not-exist.md) [bad-anchor](../AGENTS.md#no-such-heading)\n",
                encoding="utf-8",
            )
            errors = find_broken_markdown_links([fake_md])
            self.assertEqual(len(errors), 2, errors)
            self.assertTrue(any("target missing" in e for e in errors))
            self.assertTrue(any("missing #no-such-heading" in e for e in errors))
        finally:
            fake_md.unlink(missing_ok=True)

    def test_gitignore_and_no_subrepo_gitlinks(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for entry in ("/sglang/", "/sgl-kernel-npu/", "/tmp/", "/.cache/"):
            self.assertIn(
                entry,
                gitignore,
                f".gitignore must ignore '{entry}' so sub-repo worktrees and local artifacts are never committed.",
            )
        gitlinks = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--stage"], text=True
        ).splitlines()
        tracked_gitlinks = {
            line.split("\t", 1)[1] for line in gitlinks if line.startswith("160000 ")
        }
        self.assertNotIn("sglang", tracked_gitlinks)
        self.assertNotIn("sgl-kernel-npu", tracked_gitlinks)

    def test_npu_launchers_invariants(self):
        llm_scripts = sorted(
            p for p in (REPO_ROOT / "llm/npu").glob("*.sh") if p.name not in NON_LAUNCHER_NPU_SCRIPTS
        )
        diff_scripts = sorted(
            p for p in (REPO_ROOT / "diffusion/npu").glob("*.sh") if p.name != "i2v_profile.sh"
        )
        self.assertTrue(llm_scripts)
        self.assertTrue(diff_scripts)

        all_errors: list[str] = []
        for p in llm_scripts:
            all_errors.extend(check_npu_launcher_text(p.name, p.read_text(encoding="utf-8"), is_llm=True))
        for p in diff_scripts:
            all_errors.extend(check_npu_launcher_text(p.name, p.read_text(encoding="utf-8"), is_llm=False))
        self.assertEqual(all_errors, [], "\n".join(all_errors))

        # Hardware-specific NPU launchers stay isolated under */npu/ (ADR-0001).
        for top_dir in (REPO_ROOT / "llm", REPO_ROOT / "diffusion"):
            top_npu = [p.name for p in top_dir.glob("*npu*.sh")] + [
                p.name for p in top_dir.glob("qwen*.sh")
            ]
            self.assertEqual(
                top_npu,
                [],
                f"Hardware-specific NPU launchers {top_npu} must live in {top_dir.name}/npu/ per ADR-0001.",
            )

        # Single-owner npu_serve_qwen in llm/npu/common/npu-launch.sh must carry shared invariants.
        npu_launch_txt = (REPO_ROOT / "llm/npu/common/npu-launch.sh").read_text(encoding="utf-8")
        for needle in (
            "npu_serve_qwen()",
            "npu_default_bf16_model_path()",
            "export ASCEND_USE_FIA=1",
            'export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-bfloat16}"',
            "npu_check_online_model_path || return $?",
            "npu_check_offline_model_path || return $?",
            'npu_prepare_launch 1 "$@" || return $?',
        ):
            self.assertIn(needle, npu_launch_txt)

        # Stale path regression guard in npu_fault_kernel.sh
        fault_txt = (REPO_ROOT / "llm/npu/npu_fault_kernel.sh").read_text(encoding="utf-8")
        self.assertNotIn("diagnostics/npu_fault_kernel.sh", fault_txt)

    def test_npu_launcher_checker_fails_on_real_violations(self):
        # Real past mistakes: copy-pasted Qwen launcher bypassing npu_serve_qwen (pre-9ea0f2e / pre-21ed507)
        copy_pasted_qwen = (
            "#!/usr/bin/env bash\n"
            'MODEL_PATH="/mnt/share/weight/Drifted-Path"\n'
            'exec sglang serve --model-path "$MODEL_PATH" --quantization mxfp_w4a8\n'
        )
        q_errors = check_npu_launcher_text("qwen3.5_dense_online_w4a8.sh", copy_pasted_qwen, is_llm=True)
        self.assertEqual(len(q_errors), 3, q_errors)
        self.assertTrue(any("npu_serve_qwen" in e for e in q_errors))
        self.assertTrue(any("npu_default_bf16_model_path" in e for e in q_errors))

        # Standalone NPU launcher violations (git/PYTHONPATH/unguarded prepare/missing FIA/modelslim)
        bad_online = "#!/usr/bin/env bash\ngit fetch origin\nexport PYTHONPATH=/foo\nnpu_prepare_launch 1 \"$@\"\n"
        errors = check_npu_launcher_text("custom_online_w4a8.sh", bad_online, is_llm=True)
        self.assertEqual(len(errors), 5, errors)

        bad_offline = "#!/usr/bin/env bash\nnpu_prepare_launch 1 \"$@\" || exit $?\nsglang serve --quantization modelslim\n"
        off_errors = check_npu_launcher_text("t2v_offline_mxfp4.sh", bad_offline, is_llm=False)
        self.assertEqual(len(off_errors), 2, off_errors)

    def test_all_tracked_shell_scripts_syntax(self):
        tracked = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "*.sh"], text=True
        ).splitlines()
        sh_files = [
            REPO_ROOT / p
            for p in tracked
            if (REPO_ROOT / p).is_file()
            and not p.endswith(TEMPLATE_SHELL_SUFFIXES)
        ]
        for sh in sh_files:
            with self.subTest(script=str(sh.relative_to(REPO_ROOT))):
                res = subprocess.run(["bash", "-n", str(sh)], check=False, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)

    def test_tracked_scripts_are_executable(self):
        stage_lines = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", "--stage"], text=True
        ).splitlines()
        errors = check_executable_script_modes(stage_lines)
        for line in stage_lines:
            if "\t" not in line:
                continue
            meta, path = line.split("\t", 1)
            if meta.startswith("100755 ") and (REPO_ROOT / path).is_file():
                if not os.access(REPO_ROOT / path, os.X_OK):
                    errors.append(f"{path}: missing +x bit on disk (run 'chmod +x {path}').")
        self.assertEqual(errors, [], "\n".join(errors))

    def test_executable_script_checker_fails_on_real_violations(self):
        # Real past mistakes fixed in 138084f and 60f4c57 (scripts tracked as 100644).
        bad_stage = [
            "100644 0000000000000000000000000000000000000000 0\tllm/npu/qwen3.5_moe_bf16.sh",
            "100644 0000000000000000000000000000000000000000 0\tdiffusion/npu/i2v_offline_mxfp8.sh",
            "100644 0000000000000000000000000000000000000000 0\tscripts/check_text_conventions.py",
            "100644 0000000000000000000000000000000000000000 0\t.agents/skills/wizard/template.sh",
        ]
        errors = check_executable_script_modes(bad_stage)
        self.assertEqual(len(errors), 3, errors)
        self.assertTrue(all("chmod +x" in e for e in errors))

    def test_githook_commit_msg_rejects_real_past_bad_commits(self):
        hook = REPO_ROOT / ".githooks/commit-msg"
        self.assertTrue(hook.is_file() and os.access(hook, os.X_OK), "Missing executable .githooks/commit-msg")
        tmp_msg = REPO_ROOT / "tmp/_test_commit_msg.txt"
        tmp_msg.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Real past mistakes that slipped into main (6be54f4, 6da7ac0, db56087)
            for bad in (
                ":heavy_plus_sign: 新增 cann/ops-transformer 参考子模块\n",
                ":sparkles: 新增 Ascend 多卡 Diffusion SP 通信量化微基准探针\n",
                "🤖 chore(sglang): bump submodule for circular import fix\n",
                ":bug: fix(llm): english commit in main repo\n",
            ):
                tmp_msg.write_text(bad, encoding="utf-8")
                res = subprocess.run([str(hook), str(tmp_msg)], check=False, capture_output=True, text=True)
                self.assertNotEqual(res.returncode, 0, f"Hook should reject: {bad!r}")

            for good in (
                ":memo: docs(repo): 更新规则强检对照表\n",
                'Revert ":memo: docs(repo): 更新规则强检对照表"\n',
                "Merge branch 'main' into feat\n",
            ):
                tmp_msg.write_text(good, encoding="utf-8")
                res = subprocess.run([str(hook), str(tmp_msg)], check=False, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"Hook rejected valid msg {good!r}: {res.stderr}")
        finally:
            tmp_msg.unlink(missing_ok=True)

    def test_ci_workflow_runs_single_check_repo_entrypoint(self):
        workflow = REPO_ROOT / ".github/workflows/repo-checks.yml"
        self.assertTrue(workflow.is_file(), "Missing CI workflow .github/workflows/repo-checks.yml")
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("scripts/check_repo.sh", text)
        self.assertIn("--commit-range", text)

    def test_all_tracked_and_personal_skills_frontmatter_and_scripts(self):
        tracked_skills = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files", ".agents/skills/*/SKILL.md"], text=True
        ).splitlines()
        skills_to_check = {p.split("/")[2] for p in tracked_skills if (REPO_ROOT / p).is_file()}
        for personal in discover_personal_ignored_skills():
            if (REPO_ROOT / ".agents/skills" / personal / "SKILL.md").is_file():
                skills_to_check.add(personal)
        self.assertTrue(skills_to_check)

        for name in sorted(skills_to_check):
            skill_dir = REPO_ROOT / ".agents/skills" / name
            skill_md = skill_dir / "SKILL.md"
            text = skill_md.read_text(encoding="utf-8")
            with self.subTest(skill=name):
                self.assertTrue(text.startswith("---\n"), f"{skill_md} missing YAML frontmatter")
                fm = text.split("---\n", 2)[1]
                self.assertRegex(fm, rf"(?m)^name:\s*{re.escape(name)}\s*$")
                self.assertRegex(fm, r"(?m)^description:\s*\S+")
                for ref in re.findall(r"(?:\.agents/skills/[A-Za-z0-9_.-]+/)?scripts/[A-Za-z0-9_.-]+\.(?:py|sh)", text):
                    candidate = (REPO_ROOT / ref) if (REPO_ROOT / ref).is_file() else (skill_dir / ref)
                    self.assertTrue(
                        candidate.is_file(),
                        f"{skill_md} references missing script '{ref}'",
                    )


class TextConventionValidatorTests(unittest.TestCase):
    def test_pr_title_valid_and_violations(self):
        self.assertEqual(
            text_conv.check_pr_title("[Feat] [Ascend] quantization: :sparkles: Support online W4A8 MoE"),
            [],
        )
        self.assertEqual(
            text_conv.check_pr_title("[Fix] loader: :bug: Preserve scale offsets across ranks"),
            [],
        )
        self.assertEqual(text_conv.check_pr_title('Revert "[Fix] loader: :bug: Foo"'), [])

        # Violations must fail with actionable messages
        self.assertTrue(text_conv.check_pr_title(":sparkles: [Feat] [Ascend] quant: Support W4A8"))
        self.assertTrue(text_conv.check_pr_title("[WIP] [Ascend] quant: :construction: Support W4A8"))
        self.assertTrue(text_conv.check_pr_title("[Feat] [Ascend] quant: ✨ Support W4A8"))
        self.assertTrue(text_conv.check_pr_title("[Feat] [Ascend] quant: :fake_emoji: Support W4A8"))
        self.assertTrue(text_conv.check_pr_title("[Feat] [Ascend] quant: :sparkles: Support A5 MoE"))
        self.assertTrue(text_conv.check_pr_title("[Feat] [ascend] quant: :sparkles: Support Ascend 950"))

    def test_commit_msg_valid_and_violations(self):
        self.assertEqual(
            text_conv.check_commit_msg(":memo: docs(repo): 更新文档入口", repo="main"),
            [],
        )
        self.assertEqual(
            text_conv.check_commit_msg(":bug: fix(loader): preserve scale offsets across ranks", repo="upstream"),
            [],
        )
        self.assertTrue(text_conv.check_commit_msg("🐛 fix(loader): raw emoji", repo="upstream"))
        self.assertTrue(text_conv.check_commit_msg(":not_real: fix(loader): invented code", repo="main"))
        self.assertTrue(text_conv.check_commit_msg(":sparkles: feat(llm): english subject in main repo", repo="main"))
        self.assertTrue(text_conv.check_commit_msg(":bug: fix(loader): 中文提交", repo="upstream"))
        self.assertTrue(text_conv.check_commit_msg(":bug: fix(npu): enable A5 kernel", repo="upstream"))
        self.assertTrue(
            text_conv.check_commit_msg(":bug: fix(loader): " + "x" * 51, repo="upstream")
        )

    def test_ascend_names_ignores_backtick_identifiers(self):
        self.assertEqual(
            text_conv.check_ascend_names("Use Ascend 950 with `SGL_KERNEL_ENABLE_A3_ONLY_OPS`."),
            [],
        )
        errs = text_conv.check_ascend_names("Run this on A5 and A2 devices.")
        self.assertEqual(len(errs), 2)
        self.assertIn("Ascend 950", errs[0])
        self.assertIn("Ascend 910B", errs[1])

    def test_review_reply_validator_and_single_source_of_truth(self):
        self.assertEqual(text_conv.check_review_text("Fixed!"), [])
        self.assertEqual(
            text_conv.check_review_text("Fixed in `2db3f70c16`. Kept Ascend 950 path with `A5_FLAG`."),
            [],
        )
        errs = text_conv.check_review_text("Good catch! Fixed on A5.")
        self.assertEqual(len(errs), 2, errs)
        self.assertTrue(any("Ascend 950" in e for e in errs))
        self.assertTrue(any("flattery" in e for e in errs))
        self.assertTrue(text_conv.check_review_text("Makes sense! Updated."))

        # Single source of truth: validate_payload.py must reuse scripts/check_text_conventions.py
        if PR_PAYLOAD_PATH.is_file():
            vp_text = PR_PAYLOAD_PATH.read_text(encoding="utf-8")
            self.assertNotIn("INFORMAL_CHIP_RE", vp_text)
            self.assertNotIn("FLATTERY_RE", vp_text)


@unittest.skipIf(pr_payload is None, "pr-review-comment skill validator not present")
class ReviewPayloadValidatorTests(unittest.TestCase):
    SAMPLE_DIFF = (
        "diff --git a/python/sglang/foo.py b/python/sglang/foo.py\n"
        "@@ -10,3 +10,4 @@\n"
        "    10   def f(x):\n"
        "    11 +     y = x + 1\n"
        "    12 +     return y\n"
    )

    def test_valid_single_and_multiline_payload(self):
        diff_lines = pr_payload.parse_numbered_diff_lines(self.SAMPLE_DIFF)
        payload = {
            "commit_id": "abcdef1234567",
            "event": "COMMENT",
            "body": "",
            "comments": [
                {"path": "python/sglang/foo.py", "line": 11, "side": "RIGHT", "body": "Could you guard `x is None`?"},
                {
                    "path": "python/sglang/foo.py",
                    "start_line": 10,
                    "line": 12,
                    "start_side": "RIGHT",
                    "side": "RIGHT",
                    "body": "Ascend 950 requires contiguous input here.",
                },
            ],
        }
        self.assertEqual(
            pr_payload.validate_payload(payload, expected_commit_id="abcdef1234567", diff_lines=diff_lines),
            [],
        )

    def test_payload_violations_caught(self):
        diff_lines = pr_payload.parse_numbered_diff_lines(self.SAMPLE_DIFF)
        bad = {
            "commit_id": "wrongsha",
            "event": "INVALID",
            "body": "",
            "comments": [
                {
                    "path": "python/sglang/foo.py",
                    "start_line": 12,
                    "line": 11,
                    "side": "LEFT",
                    "body": "Good catch! Fix on A5.",
                },
                {
                    "path": "python/sglang/foo.py",
                    "line": 999,
                    "side": "RIGHT",
                    "body": "Out of hunk line.",
                },
            ],
        }
        errs = pr_payload.validate_payload(bad, expected_commit_id="abcdef1234567", diff_lines=diff_lines)
        joined = "\n".join(errs)
        self.assertIn("headRefOid", joined)
        self.assertIn("Invalid event", joined)
        self.assertIn("start_line < line", joined)
        self.assertIn("Ascend 950", joined)
        self.assertIn("flattery", joined)
        self.assertIn("outside diff hunks", joined)

        # 1-2 routine COMMENT suggestions must leave top-level body empty
        noisy_summary = {
            "commit_id": "abcdef1234567",
            "event": "COMMENT",
            "body": "LGTM overall, just one small nit.",
            "comments": [
                {"path": "python/sglang/foo.py", "line": 11, "side": "RIGHT", "body": "Could you guard `x is None`?"},
            ],
        }
        s_errs = pr_payload.validate_payload(noisy_summary, expected_commit_id="abcdef1234567", diff_lines=diff_lines)
        self.assertTrue(any("empty" in e for e in s_errs), s_errs)


@unittest.skipIf(weekly_report is None, "personal weekly-report skill not present")
class WeeklyReportValidatorTests(unittest.TestCase):
    def test_real_state_json_passes_and_violations_fail(self):
        state_path = REPO_ROOT / ".agents/skills/weekly-report/state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(
            weekly_report.validate_state_and_report(state, state["last_report_plaintext"]),
            [],
        )

        # Violate PR number, backticks, CI noise, dataset score, excluded scope, arithmetic, and tag duplication
        bad_report = (
            state["last_report_plaintext"]
            .replace("精度正常", "GSM8K 97.12% CI 全绿 #12345 `foo` Mac")
            .replace("【已审批】", "【已审批】获审批")
            .replace("22 个已合入", "99 个已合入")
        )
        errs = weekly_report.validate_state_and_report(state, bad_report)
        joined = "\n".join(errs)
        for expected in ("PR number", "backticks", "CI status", "dataset score", "excluded scope", "duplicates 【已审批】", "arithmetic mismatch"):
            self.assertIn(expected, joined)

        bad_state = copy.deepcopy(state)
        bad_state["pr_ledger"]["公共维护"]["in_flight"] = ["sgl-project/sglang#1"]
        self.assertTrue(weekly_report.validate_state_and_report(bad_state, state["last_report_plaintext"]))


if __name__ == "__main__":
    unittest.main()
