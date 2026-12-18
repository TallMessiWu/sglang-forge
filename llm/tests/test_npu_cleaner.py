"""Isolated shell/PTY regression tests; no real NPU, model launch, or kill calls."""

import fcntl
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import sys
import tempfile
import termios
import time
import unittest


LLM_DIR = Path(__file__).resolve().parents[1]
LLM_NPU_DIR = LLM_DIR / "npu"
CLEANER = LLM_NPU_DIR / "npu-cleaner.sh"
LLM_LAUNCHERS = sorted(LLM_NPU_DIR.glob("qwen*.sh")) + [
    LLM_NPU_DIR / "a5_fia_mixed_split_serve.sh"
]
DIFFUSION_DIR = LLM_DIR.parent / "diffusion"
DIFFUSION_NPU_DIR = DIFFUSION_DIR / "npu"
I2V_PROFILER = DIFFUSION_NPU_DIR / "i2v_profile.sh"
# Profiling and USP benchmarks take mode arguments and have dedicated tests.
DIFFUSION_LAUNCHERS = sorted(
    script for script in DIFFUSION_NPU_DIR.glob("*.sh") if script != I2V_PROFILER and script.name != "wan22_usp.sh"
)
LAUNCHERS = LLM_LAUNCHERS + DIFFUSION_LAUNCHERS
HYBRID_LAUNCHERS = [
    script for script in LAUNCHERS
    if script.name.startswith("qwen3.5_") or script.name == "a5_fia_mixed_split_serve.sh"
]
OWN_PID = "900000001"
OTHER_PID = "900000002"
OTHER_CARD_PID = "900000003"
ROWS = f"| 0 | {OWN_PID} | python |\n| 0 | {OTHER_PID} | python |\n| 1 | {OTHER_CARD_PID} | python |\n"


class NpuCleanerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.kill_log = self.root / "kill.log"
        self.launch_log = self.root / "launch.log"
        self.query_log = self.root / "query.log"
        self.device_log = self.root / "devices.log"
        self.pwdx_log = self.root / "pwdx.log"
        self.online = self.root / "online"
        self.offline = self.root / "offline"
        self.online.mkdir()
        self.offline.mkdir()
        (self.offline / "quant_model_description.json").write_text("{}")
        self.bash_env = self.root / "bash-env.sh"
        self.bash_env.write_text(
            'kill() { printf "%s\\n" "$*" >> "$TEST_KILL_LOG"; '
            'return "${TEST_KILL_STATUS:-0}"; }\n'
            'sleep() { :; }\nexport -f kill sleep\n'
            'if [[ "${TEST_PWDX_MISSING:-0}" == 1 ]]; then\n'
            '    command() {\n'
            '        if [[ "${1:-}" == -v && "${2:-}" == pwdx ]]; then return 1; fi\n'
            '        builtin command "$@"\n'
            '    }\n'
            '    export -f command\n'
            'fi\n'
        )
        self.mock(
            "npu-smi",
            'printf "query\\n" >> "$TEST_QUERY_LOG"\n'
            'if [[ $(wc -l < "$TEST_QUERY_LOG") -gt 1 ]]; then\n'
            '    printf "%s" "${TEST_SMI_ROWS_AFTER-$TEST_SMI_ROWS}"\n'
            '    exit "${TEST_SMI_STATUS_AFTER:-${TEST_SMI_STATUS:-0}}"\nfi\n'
            'printf "%s" "$TEST_SMI_ROWS"\nexit "${TEST_SMI_STATUS:-0}"\n',
        )
        self.identity_log = self.root / "identity.log"
        self.mock(
            "id",
            'printf "id\\n" >> "$TEST_IDENTITY_LOG"\n'
            'printf "%s\\n" "${TEST_UID:-1000}"\n',
        )
        self.mock(
            "ps",
            'if [[ "${4:-}" == lstart= ]]; then\n'
            '    echo "Wed Oct 14 08:30:00 2026"; exit 0\nfi\n'
            'if [[ "${4:-}" != uid= ]]; then\n'
            '    if [[ "${TEST_PS_STATUS:-0}" != 0 ]]; then exit "$TEST_PS_STATUS"; fi\n'
            '    if [[ "$2" == "${TEST_PS_MISSING_PID:-}" ]]; then exit 1; fi\n'
            '    case "$2" in\n'
            f'        {OWN_PID}) cmd="${{TEST_PS_COMMAND:-python own}}" ;;\n'
            f'        {OTHER_PID}) cmd="python other" ;;\n'
            f'        {OTHER_CARD_PID}) cmd="python unselected" ;;\n'
            '        *) exit 1 ;;\n    esac\n'
            '    printf "%s\\n" "$cmd"\n'
            '    exit 0\nfi\n'
            'printf "ps uid\\n" >> "$TEST_IDENTITY_LOG"\n'
            'case "$2" in\n'
            f'    {OWN_PID}) echo "${{TEST_FIRST_UID:-1000}}" ;;\n'
            f'    {OTHER_PID}|{OTHER_CARD_PID}) echo 2000 ;;\n'
            '    *) exit 1 ;;\nesac\n',
        )
        self.mock(
            "pwdx",
            'printf "%s\\n" "$1" >> "$TEST_PWDX_LOG"\n'
            'if [[ "$1" == "${TEST_PWDX_FAILURE_PID:-}" ]]; then\n'
            '    printf "%s: %s\\n" "$1" "${TEST_PWDX_ERROR:-Permission denied}" >&2\n'
            '    exit 1\nfi\n'
            'case "$1" in\n'
            f'    {OWN_PID}) directory=/work/alice/models ;;\n'
            f'    {OTHER_PID}) directory="/work/bob/my project" ;;\n'
            f'    {OTHER_CARD_PID}) directory=/work/carol/models ;;\n'
            '    *) exit 1 ;;\nesac\n'
            'printf "%s: %s\\n" "$1" "$directory"\n',
        )
        self.mock(
            "sglang",
            'printf "ssm_dtype:%s\\n" "${SGLANG_MAMBA_SSM_DTYPE-<unset>}" '
            '>> "$TEST_LAUNCH_LOG"\n'
            'printf "mxfp8_attention:%s\\n" "${SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION-<unset>}" '
            '>> "$TEST_LAUNCH_LOG"\n'
            'printf "visible:%s\\nargs:%s\\n" "${ASCEND_RT_VISIBLE_DEVICES-<unset>}" '
            '"$*" >> "$TEST_LAUNCH_LOG"\n',
        )
        self.mock(
            "python3",
            'if [[ "$1" == -c ]]; then\n'
            '    printf "%s\\n" "${ASCEND_RT_VISIBLE_DEVICES-<unset>}" >> "$TEST_DEVICE_LOG"\n'
            '    printf "%s\\n" "${TEST_NPU_COUNT:-8}"\n'
            '    exit "${TEST_DEVICE_STATUS:-0}"\nfi\n'
            'if [[ "$1" == -m && "$2" == sglang.launch_server ]]; then\n'
            '    exec sglang "$@"\nfi\nexit 2\n',
        )
        self.mock(
            "python",
            '[[ -f "$1" ]] || exit 2\n'
            'exec sglang "$@"\n',
        )
        self.env = os.environ.copy()
        for name in (
            "SUDO_UID", "MTP", "EXTRA_ARGS", "SGLANG_MAMBA_SSM_DTYPE",
            "SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION",
            "SGLANG_NPU_W4A8_MOE_FUSE_ROUTING_QUANT",
            "SGLANG_NPU_W4A8_MOE_UNFUSED_ROUTING_MIN_TOKENS",
            "SGLANG_NPU_MAMBA_CLEAR_USE_INDEX_COPY",
            "SGLANG_NPU_MAMBA_CLEAR_TRACE",
        ):
            self.env.pop(name, None)
        self.env.update(
            PATH=f"{self.bin_dir}:{self.env['PATH']}",
            BASH_ENV=str(self.bash_env),
            TEST_KILL_LOG=str(self.kill_log),
            TEST_LAUNCH_LOG=str(self.launch_log),
            TEST_QUERY_LOG=str(self.query_log),
            TEST_DEVICE_LOG=str(self.device_log),
            TEST_PWDX_LOG=str(self.pwdx_log),
            TEST_IDENTITY_LOG=str(self.identity_log),
            TEST_SMI_ROWS=ROWS,
            TEST_UID="1000",
            MODEL_PATH=str(self.online),
            BENCH_ROOT=str(self.root / "bench"),
            ASCEND_RT_VISIBLE_DEVICES="stale-mask",
            TP_SIZE="99",
            NPU_TP_SIZE="99",
            ADAPTER_A_PATH=str(self.root / "adapter-a"),
            ADAPTER_B_PATH=str(self.root / "adapter-b"),
        )

    def mock(self, name, body):
        path = self.bin_dir / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)

    def clear_logs(self):
        for path in (self.kill_log, self.launch_log, self.query_log, self.device_log, self.identity_log, self.pwdx_log):
            path.unlink(missing_ok=True)

    @staticmethod
    def contents(path):
        return path.read_text() if path.exists() else ""

    def assert_parallel_size(self, script, launch, size):
        option = "--num-gpus" if script in DIFFUSION_LAUNCHERS else "--tp"
        self.assertRegex(launch, rf"{option} {size}(?: |$)")

    def process_row(self, output, pid):
        rows = [line for line in output.splitlines() if line.split() and line.split()[0] == pid]
        self.assertEqual(len(rows), 1, output)
        return rows[0]

    def command(self, script, args):
        if script.name == "a5_fia_mixed_split_serve.sh" and (not args or args[0] not in ("on", "off")):
            args = ["on", *args]
        # Execute via the shebang so missing executable bits fail like on servers.
        return [str(script), *args]

    def environment(self, script, overrides):
        env = self.env | (overrides or {})
        if ("_offline_" in script.name or script.name == "ti2v_int8.sh") and (
            overrides is None or "MODEL_PATH" not in overrides
        ):
            env["MODEL_PATH"] = str(self.offline)
        return env

    def run_script(self, script=CLEANER, args=("0",), overrides=None):
        self.clear_logs()
        return subprocess.run(
            self.command(script, list(args)),
            env=self.environment(script, overrides),
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,  # No inherited controlling terminal.
            timeout=5,
        )

    def run_interactive(self, key, script=CLEANER, overrides=None, args=("0",), before_key=None,
                        on_output=None, timeout=5):
        self.clear_logs()
        master, slave = pty.openpty()

        def controlling_terminal():
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        process = subprocess.Popen(
            self.command(script, list(args)),
            env=self.environment(script, overrides),
            cwd=self.root,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            preexec_fn=controlling_terminal,
        )
        os.close(slave)
        output = b""
        sent = False
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                if select.select([master], [], [], 0.05)[0]:
                    try:
                        chunk = os.read(master, 8192)
                    except OSError:
                        break  # Linux PTY reports EIO after the child closes.
                    if not chunk:
                        break
                    output += chunk
                    if sent and on_output is not None:
                        response = on_output(output.decode(errors="replace"))
                        if response:
                            os.write(master, response)
                if not sent and "Esc 取消：".encode() in output:
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertEqual(self.contents(self.launch_log), "")
                    if before_key is not None:
                        before_key(output.decode(errors="replace"))
                    os.write(master, key)
                    sent = True
            self.assertTrue(sent, output.decode(errors="replace"))
            code = process.wait(timeout=1)
            return code, output.decode(errors="replace")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            os.close(master)

    def test_no_selected_processes_or_pid_zero(self):
        result = self.run_script(overrides={"TEST_SMI_ROWS": "| 1 | 900000003 |\n| 0 | 0 |\n| NPU | Process id |\n"})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("暂无运行进程", result.stdout)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_offline_w4a8_existing_same_uid_pid_requires_confirmation(self):
        result = self.run_script(
            LLM_NPU_DIR / "qwen3.5_dense_offline_w4a8.sh",
            overrides={"TEST_SMI_ROWS": f"| 0 | {OWN_PID} | python |\n"},
        )
        self.assertEqual(self.contents(self.kill_log), "", result.stdout)
        self.assertEqual(self.contents(self.launch_log), "", result.stdout)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("没有可用的交互终端", result.stdout)
        self.assertEqual(self.contents(self.identity_log), "")

    def test_existing_processes_deduplicated_after_confirmation(self):
        row = f"| 0 | {OWN_PID} | python |\n"
        code, output = self.run_interactive(b"\n", overrides={"TEST_SMI_ROWS": row * 2})
        self.assertEqual(code, 0, output)
        self.assertIn("Enter 确认", output)
        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID}\n")
        self.assertEqual(self.contents(self.identity_log), "")

    def test_existing_processes_without_terminal_fail_closed(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("没有可用的交互终端", result.stdout)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_enter_confirms_all_selected_processes(self):
        code, output = self.run_interactive(b"\n")
        self.assertEqual(code, 0, output)
        self.assertRegex(self.process_row(output, OTHER_PID), rf"^{OTHER_PID}\s+2026-10-14 08:30:00\s+python other\s+/work/bob/my project$")
        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID} {OTHER_PID}\n")

    def test_skip_keeps_processes_and_returns_success(self):
        for key in (b"p", b"P"):
            for args in (("0",), ("all",)):
                with self.subTest(key=key, args=args):
                    code, output = self.run_interactive(
                        key, args=args, overrides={"TEST_KILL_STATUS": "1"}
                    )
                    self.assertEqual(code, 0, output)
                    self.assertIn("P 保留进程并继续", output)
                    self.assertIn("已跳过清理", output)
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertNotIn("清理完成！", output)

    def test_escape_cancels_without_killing_any_process(self):
        code, output = self.run_interactive(b"\x1b")
        self.assertEqual(code, 130, output)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_process_table_has_working_directory_as_last_column(self):
        result = self.run_script(args=("-f", "0"))
        self.assertEqual(result.returncode, 0, result.stdout)
        headers = [line for line in result.stdout.splitlines() if line.split() == ["PID", "START_TIME", "COMMAND", "工作目录"]]
        self.assertEqual(len(headers), 1, result.stdout)
        for pid, command, directory in (
            (OWN_PID, "python own", "/work/alice/models"),
            (OTHER_PID, "python other", "/work/bob/my project"),
        ):
            rows = [line for line in result.stdout.splitlines() if line.split() and line.split()[0] == pid]
            self.assertEqual(len(rows), 1, result.stdout)
            self.assertRegex(rows[0], rf"^{pid}\s+2026-10-14 08:30:00\s+{command}\s+{directory}$")
        self.assertNotIn("USER", result.stdout)
        self.assertNotIn("进程当前工作目录", result.stdout)
        self.assertNotIn(f"{OWN_PID}: /work/alice/models", result.stdout)

    def test_table_keeps_long_commands_and_aligns_working_directories(self):
        command = 'python /work/alice/server.py --model-path "/weights/a model with spaces" --port 6969'
        result = self.run_script(args=("-f", "0"), overrides={"TEST_PS_COMMAND": command})
        self.assertEqual(result.returncode, 0, result.stdout)
        own_row = self.process_row(result.stdout, OWN_PID)
        other_row = self.process_row(result.stdout, OTHER_PID)
        self.assertIn(command, own_row)
        self.assertEqual(own_row.index("/work/alice/models"), other_row.index("/work/bob/my project"))

    def test_unavailable_process_metadata_does_not_shift_directory_rows(self):
        result = self.run_script(args=("-f", "0"), overrides={"TEST_PS_MISSING_PID": OWN_PID})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertRegex(self.process_row(result.stdout, OWN_PID), rf"^{OWN_PID}\s+2026-10-14 08:30:00\s+\?\s+/work/alice/models$")
        self.assertRegex(self.process_row(result.stdout, OTHER_PID), rf"^{OTHER_PID}\s+2026-10-14 08:30:00\s+python other\s+/work/bob/my project$")

    def test_pwdx_directories_are_shown_before_confirmation(self):
        def check_display(output):
            self.assertEqual(self.contents(self.pwdx_log), f"{OWN_PID}\n{OTHER_PID}\n")
            for pid, directory in ((OWN_PID, "/work/alice/models"), (OTHER_PID, "/work/bob/my project")):
                row = self.process_row(output, pid)
                self.assertTrue(row.endswith(directory), output)
                self.assertLess(output.index(row), output.index("Enter 确认"))
            self.assertNotIn(OTHER_CARD_PID, self.contents(self.pwdx_log))

        code, output = self.run_interactive(b"\x1b", before_key=check_display)
        self.assertEqual(code, 130, output)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_pwdx_failure_does_not_skip_confirmation(self):
        for error in ("Permission denied", "No such process"):
            with self.subTest(error=error):
                def check_display(output):
                    self.assertTrue(self.process_row(output, OWN_PID).endswith("不可获取"), output)
                    self.assertTrue(self.process_row(output, OTHER_PID).endswith("/work/bob/my project"), output)
                    self.assertEqual(self.contents(self.pwdx_log), f"{OWN_PID}\n{OTHER_PID}\n")

                code, output = self.run_interactive(
                    b"\x1b",
                    overrides={"TEST_PWDX_FAILURE_PID": OWN_PID, "TEST_PWDX_ERROR": error},
                    before_key=check_display,
                )
                self.assertEqual(code, 130, output)
                self.assertEqual(self.contents(self.kill_log), "")

    def test_missing_pwdx_is_explicit_and_confirmation_still_required(self):
        def check_display(output):
            for pid in (OWN_PID, OTHER_PID):
                self.assertTrue(self.process_row(output, pid).endswith("不可获取（未安装 pwdx）"), output)
            self.assertEqual(self.contents(self.pwdx_log), "")

        code, output = self.run_interactive(
            b"\x1b", overrides={"TEST_PWDX_MISSING": "1"}, before_key=check_display
        )
        self.assertEqual(code, 130, output)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_pwdx_queries_only_deduplicated_selected_pids(self):
        row = f"| 0 | {OWN_PID} | python |\n"
        result = self.run_script(args=("-f", "0"), overrides={"TEST_SMI_ROWS": row * 2 + f"| 1 | {OTHER_CARD_PID} |\n"})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.contents(self.pwdx_log), f"{OWN_PID}\n")
        self.assertTrue(self.process_row(result.stdout, OWN_PID).endswith("/work/alice/models"), result.stdout)
        self.assertLess(result.stdout.index("/work/alice/models"), result.stdout.index("锁定进程"))

    def test_empty_target_card_does_not_query_pwdx(self):
        result = self.run_script(overrides={"TEST_SMI_ROWS": f"| 1 | {OTHER_CARD_PID} |\n"})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.contents(self.pwdx_log), "")

    def test_every_launcher_shows_pwdx_before_confirmation(self):
        def check_display(output):
            for pid, directory in ((OWN_PID, "/work/alice/models"), (OTHER_PID, "/work/bob/my project")):
                row = self.process_row(output, pid)
                self.assertTrue(row.endswith(directory), output)
                self.assertLess(output.index(row), output.index("Enter 确认"))

        for script in LAUNCHERS:
            with self.subTest(script=script.name):
                code, output = self.run_interactive(b"\x1b", script, before_key=check_display)
                self.assertEqual(code, 130, output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.launch_log), "")

    def test_other_keys_do_not_authorize_cleanup(self):
        for key in (b"y", b"s", b"S"):
            with self.subTest(key=key):
                code, output = self.run_interactive(key + b"\x1b")
                self.assertEqual(code, 130, output)
                self.assertIn("请按 Enter", output)
                self.assertEqual(self.contents(self.kill_log), "")

    def test_force_short_and_long_flags_in_any_position(self):
        for args in (("-f", "0"), ("0", "--force")):
            with self.subTest(args=args):
                result = self.run_script(args=args)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("跳过确认", result.stdout)
                self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID} {OTHER_PID}\n")

    def test_all_cards(self):
        result = self.run_script(args=("all", "-f"))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID} {OTHER_PID} {OTHER_CARD_PID}\n")

    def test_uid_and_sudo_never_exempt_existing_pids(self):
        for uid, owner_uid, sudo_uid in (("1000", "1000", "1000"), ("0", "0", "0"), ("0", "1000", "1000"), ("1000", "2000", "1000")):
            with self.subTest(uid=uid, owner_uid=owner_uid, sudo_uid=sudo_uid):
                result = self.run_script(overrides={"TEST_UID": uid, "TEST_FIRST_UID": owner_uid, "SUDO_UID": sudo_uid, "TEST_SMI_ROWS": f"| 0 | {OWN_PID} |\n"})
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("没有可用的交互终端", result.stdout)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.identity_log), "")

    def test_ps_failure_cannot_skip_confirmation(self):
        result = self.run_script(overrides={"TEST_PS_STATUS": "1"})
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("没有可用的交互终端", result.stdout)
        self.assertEqual(self.contents(self.kill_log), "")
        code, output = self.run_interactive(b"\x1b", overrides={"TEST_PS_STATUS": "1"})
        self.assertEqual(code, 130, output)
        self.assertEqual(self.contents(self.kill_log), "")

    def test_all_cards_require_confirmation(self):
        code, output = self.run_interactive(b"\n", args=("all",))
        self.assertEqual(code, 0, output)
        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID} {OTHER_PID} {OTHER_CARD_PID}\n")

    def test_query_and_kill_failures_are_not_success(self):
        for overrides in ({"TEST_SMI_STATUS": "1"}, {"TEST_KILL_STATUS": "1"}):
            with self.subTest(overrides=overrides):
                result = self.run_script(args=("-f", "0"), overrides=overrides)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertNotIn("清理完成！", result.stdout)

    def test_invalid_arguments_never_query_or_kill(self):
        for args in ((), ("-f",), ("-1",), ("0", "oops")):
            with self.subTest(args=args):
                result = self.run_script(args=args)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertEqual(self.contents(self.query_log), "")
                self.assertEqual(self.contents(self.kill_log), "")

    def test_every_launcher_force_flags_do_not_pollute_device_mask(self):
        for script in LAUNCHERS:
            for args in (("-f", "0", "1"), ("0", "--force"), ("-f", "all")):
                with self.subTest(script=script.name, args=args):
                    result = self.run_script(script, args)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    mask = "0,1,2,3,4,5,6,7" if "all" in args else "0,1" if "1" in args else "0"
                    launch = self.contents(self.launch_log)
                    self.assertIn(f"visible:{mask}\n", launch)
                    self.assert_parallel_size(script, launch, len(mask.split(',')))
                    self.assertNotIn("--force", launch)
                    self.assertNotIn("-f ", launch)

    def test_every_launcher_no_devices_means_no_cleanup(self):
        for script in LAUNCHERS:
            for args in ((), ("-f",)):
                with self.subTest(script=script.name, args=args):
                    result = self.run_script(script, args)
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertIn("visible:0,1,2,3,4,5,6,7\n", self.contents(self.launch_log))
                    self.assert_parallel_size(script, self.contents(self.launch_log), 1)
                    self.assertEqual(self.contents(self.device_log), "<unset>\n")
                    self.assertEqual(self.contents(self.query_log), "")
                    self.assertEqual(self.contents(self.kill_log), "")

    def test_every_launcher_noninteractive_and_kill_failure_abort(self):
        for script in LAUNCHERS:
            for overrides in ({}, {"TEST_KILL_STATUS": "1"}):
                with self.subTest(script=script.name, overrides=overrides):
                    args = ("-f", "0") if overrides else ("0",)
                    result = self.run_script(script, args, overrides)
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertEqual(self.contents(self.launch_log), "")
                    if not overrides:
                        self.assertEqual(self.contents(self.kill_log), "")

    def test_every_launcher_escape_aborts(self):
        for script in LAUNCHERS:
            with self.subTest(script=script.name):
                code, output = self.run_interactive(b"\x1b", script)
                self.assertEqual(code, 130, output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.launch_log), "")

    def test_every_launcher_enter_continues(self):
        for script in LAUNCHERS:
            with self.subTest(script=script.name):
                code, output = self.run_interactive(b"\n", script)
                self.assertEqual(code, 0, output)
                self.assertIn("visible:0\n", self.contents(self.launch_log))

    def test_every_launcher_skip_continues_without_killing(self):
        for script in LAUNCHERS:
            for args in (("0",), ("all",)):
                with self.subTest(script=script.name, args=args):
                    code, output = self.run_interactive(
                        b"p", script, args=args, overrides={"TEST_KILL_STATUS": "1"}
                    )
                    self.assertEqual(code, 0, output)
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertIn("已跳过清理", output)
                    self.assertNotIn("清理完毕", output)
                    mask = "0,1,2,3,4,5,6,7" if args == ("all",) else "0"
                    launch = self.contents(self.launch_log)
                    self.assertIn(f"visible:{mask}\n", launch)
                    self.assert_parallel_size(script, launch, len(mask.split(',')))

    def test_every_launcher_reassigns_only_busy_cards_without_killing(self):
        # Card 2 must be reserved before filling card 0's slot, not reused.
        for script in LAUNCHERS:
            for key in (b"r", b"R"):
                with self.subTest(script=script.name, key=key):
                    code, output = self.run_interactive(
                        key, script, args=("0", "2", "1"),
                        overrides={"TEST_KILL_STATUS": "1"},
                    )
                    self.assertEqual(code, 0, output)
                    self.assertIn("R 换到空闲卡", output)
                    self.assertIn("0 2 1 -> 3 2 4", output)
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertEqual(self.contents(self.query_log), "query\nquery\n")
                    self.assertEqual(self.contents(self.device_log), "<unset>\n")
                    launch = self.contents(self.launch_log)
                    self.assertIn("visible:3,2,4\n", launch)
                    self.assert_parallel_size(script, launch, 3)

    def test_reassign_can_replace_all_cards_or_preserve_nonascending_order(self):
        script = LLM_NPU_DIR / "qwen3.5_dense_bf16.sh"
        for args, mask in (
            (("0",), "2"),
            (("1", "0"), "2,3"),
            (("5", "0", "3", "1"), "5,2,3,4"),
        ):
            with self.subTest(args=args):
                code, output = self.run_interactive(b"r", script, args=args)
                self.assertEqual(code, 0, output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertIn(f"visible:{mask}\n", self.contents(self.launch_log))
                self.assert_parallel_size(script, self.contents(self.launch_log), len(args))

    def test_reassign_shared_pid_on_multiple_cards_marks_all_busy(self):
        rows = f"| 0 | {OWN_PID} | python |\n| 1 | {OWN_PID} | python |\n"
        code, output = self.run_interactive(
            b"r", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh", args=("0", "1"),
            overrides={"TEST_SMI_ROWS": rows * 2},
        )
        self.assertEqual(code, 0, output)
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertIn("visible:2,3\n", self.contents(self.launch_log))

    def test_reassign_insufficient_cards_stays_in_menu_without_launch_or_kill(self):
        for script in LAUNCHERS:
            for args in (("0", "1", "2", "3"), ("all",)):
                with self.subTest(script=script.name, args=args):
                    code, output = self.run_interactive(
                        b"r\x1b", script, args=args,
                        overrides={"TEST_NPU_COUNT": "4"},
                    )
                    self.assertEqual(code, 130, output)
                    self.assertIn("需要 4 张卡，当前仅 2 张空闲", output)
                    self.assertIn("空闲卡：2 3", output)
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertEqual(self.contents(self.launch_log), "")

    def test_reassign_insufficient_cards_keeps_original_enter_and_skip_options(self):
        script = LLM_NPU_DIR / "qwen3.5_dense_bf16.sh"
        for key in (b"\n", b"p"):
            with self.subTest(key=key):
                code, output = self.run_interactive(
                    b"r" + key, script, args=("0", "1", "2", "3"),
                    overrides={"TEST_NPU_COUNT": "4"},
                )
                self.assertEqual(code, 0, output)
                self.assertIn("需要 4 张卡，当前仅 2 张空闲", output)
                self.assertIn("visible:0,1,2,3\n", self.contents(self.launch_log))
                self.assert_parallel_size(script, self.contents(self.launch_log), 4)
                if key == b"p":
                    self.assertEqual(self.contents(self.kill_log), "")
                else:
                    self.assertEqual(
                        self.contents(self.kill_log),
                        f"-9 -- {OWN_PID} {OTHER_PID} {OTHER_CARD_PID}\n",
                    )

    def test_reassign_rechecks_processes_when_key_is_pressed(self):
        script = LLM_NPU_DIR / "qwen3.5_dense_bf16.sh"
        cases = (
            # Card 1 became free; card 2 became busy while waiting for input.
            (f"| 0 | {OWN_PID} |\n| 2 | {OTHER_CARD_PID} |\n", "1,3"),
            ("", "0,2"),  # All originally selected cards became free.
        )
        for rows, mask in cases:
            with self.subTest(rows=rows):
                code, output = self.run_interactive(
                    b"r", script, args=("0", "2"),
                    overrides={"TEST_SMI_ROWS_AFTER": rows},
                )
                self.assertEqual(code, 0, output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.query_log), "query\nquery\n")
                self.assertIn(f"visible:{mask}\n", self.contents(self.launch_log))

    def test_reassign_can_retry_after_insufficient_capacity(self):
        self.mock(
            "npu-smi",
            'printf "query\\n" >> "$TEST_QUERY_LOG"\n'
            'if [[ $(wc -l < "$TEST_QUERY_LOG") -lt 3 ]]; then\n'
            '    printf "%s" "$TEST_SMI_ROWS"\nfi\n',
        )
        code, output = self.run_interactive(
            b"rr", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh", args=("all",),
            overrides={"TEST_NPU_COUNT": "4"},
        )
        self.assertEqual(code, 0, output)
        self.assertIn("需要 4 张卡，当前仅 2 张空闲", output)
        self.assertIn("原选卡当前均已空闲", output)
        self.assertEqual(self.contents(self.query_log), "query\nquery\nquery\n")
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertIn("visible:0,1,2,3\n", self.contents(self.launch_log))
        self.assert_parallel_size(LLM_NPU_DIR / "qwen3.5_dense_bf16.sh", self.contents(self.launch_log), 4)

    def test_launch_selection_protocol_cancels_on_ctrl_c(self):
        code, output = self.run_interactive(b"\x03", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh")
        self.assertNotEqual(code, 0, output)
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertEqual(self.contents(self.launch_log), "")

    def test_wait_immediately_uses_free_cards_and_preserves_parallel_size(self):
        for script, key in (
            (LLM_NPU_DIR / "qwen3.5_dense_bf16.sh", b"w"),
            (DIFFUSION_LAUNCHERS[0], b"W"),
        ):
            with self.subTest(script=script.name, key=key):
                code, output = self.run_interactive(key, script, args=("0", "2", "1"))
                self.assertEqual(code, 0, output)
                self.assertIn("W 自动等待空闲卡", output)
                self.assertIn("等待结束，共等待", output)
                self.assertEqual(self.contents(self.query_log), "query\nquery\n")
                self.assertEqual(self.contents(self.kill_log), "")
                launch = self.contents(self.launch_log)
                self.assertIn("visible:3,2,4\n", launch)
                self.assert_parallel_size(script, launch, 3)

    def test_wait_rechecks_every_fifteen_seconds_until_enough_cards_are_free(self):
        poll_times = self.root / "poll-times.log"
        self.mock(
            "npu-smi",
            'printf "query\\n" >> "$TEST_QUERY_LOG"\n'
            'date +%s >> "$TEST_POLL_TIMES"\n'
            'if [[ $(wc -l < "$TEST_QUERY_LOG") -lt 4 ]]; then\n'
            '    printf "%s" "$TEST_SMI_ROWS"\n'
            'else\n'
            f'    printf "| 0 | {OWN_PID} | python |\\n"\nfi\n',
        )
        script = LLM_NPU_DIR / "qwen3.5_dense_bf16.sh"
        code, output = self.run_interactive(
            b"w", script, args=("0", "2", "1"), timeout=45,
            overrides={"TEST_NPU_COUNT": "4", "TEST_POLL_TIMES": str(poll_times)},
        )
        self.assertEqual(code, 0, output)
        self.assertIn("空闲 2/3", output)
        self.assertIn("已等待 00:00:01", output)
        self.assertIn("已等待 00:00:15", output)
        self.assertIn("秒后检查", output)
        waiting_output = output.split("已等待", 1)[1].split("等待结束", 1)[0]
        self.assertNotIn("\n", waiting_output, "轮询应覆盖同一行，不能追加换行")
        times = [int(value) for value in poll_times.read_text().splitlines()]
        self.assertEqual(len(times), 4, output)
        self.assertGreaterEqual(times[2] - times[1], 14)
        self.assertGreaterEqual(times[3] - times[2], 14)
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertIn("visible:3,2,1\n", self.contents(self.launch_log))
        self.assert_parallel_size(script, self.contents(self.launch_log), 3)

    def test_wait_cancellation_and_other_keys_never_kill_or_launch(self):
        for cancel in (b"\x1b", b"\x03"):
            with self.subTest(cancel=cancel):
                responses = iter([cancel])
                code, output = self.run_interactive(
                    b"w\npR", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh",
                    overrides={"TEST_NPU_COUNT": "2"},
                    on_output=lambda output: next(responses, None) if "已等待 00:00:01" in output else None,
                )
                self.assertNotEqual(code, 0, output)
                self.assertIn("空闲 0/1", output)
                self.assertEqual(self.contents(self.query_log), "query\nquery\n")
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.launch_log), "")

    def test_wait_query_failure_keeps_waiting_without_launching(self):
        code, output = self.run_interactive(
            b"w\x1b", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh",
            overrides={"TEST_SMI_STATUS_AFTER": "1"},
        )
        self.assertEqual(code, 130, output)
        self.assertIn("无法查询 NPU 进程", output)
        self.assertIn("取消等待", output)
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertEqual(self.contents(self.launch_log), "")

    def test_reassign_query_failures_do_not_launch_or_authorize_cleanup(self):
        for overrides in (
            {"TEST_DEVICE_STATUS": "1"},
            {"TEST_NPU_COUNT": "0"},
            {"TEST_NPU_COUNT": "invalid"},
            {"TEST_SMI_STATUS_AFTER": "1"},
        ):
            with self.subTest(overrides=overrides):
                code, output = self.run_interactive(
                    b"r\x1b", LLM_NPU_DIR / "qwen3.5_dense_bf16.sh",
                    overrides=overrides,
                )
                self.assertEqual(code, 130, output)
                self.assertIn("无法换卡", output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.launch_log), "")

    def test_reassign_zero_free_cards_and_unavailable_target_fail_closed(self):
        script = LLM_NPU_DIR / "qwen3.5_dense_bf16.sh"
        for args, overrides, message in (
            (("0",), {"TEST_NPU_COUNT": "2"}, "需要 1 张卡，当前仅 0 张空闲"),
            (("0", "7"), {"TEST_NPU_COUNT": "4"}, "卡号 7 不在当前可访问范围"),
        ):
            with self.subTest(args=args):
                code, output = self.run_interactive(b"r\x1b", script, args=args, overrides=overrides)
                self.assertEqual(code, 130, output)
                self.assertIn(message, output)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(self.contents(self.launch_log), "")

    def test_standalone_cleaner_does_not_offer_launch_only_reassignment(self):
        code, output = self.run_interactive(b"rw\x1b")
        self.assertEqual(code, 130, output)
        self.assertNotIn("R 换到空闲卡", output)
        self.assertNotIn("W 自动等待空闲卡", output)
        self.assertEqual(self.contents(self.kill_log), "")
        self.assertEqual(self.contents(self.device_log), "")

    def test_every_launcher_single_same_uid_pid_requires_confirmation(self):
        for script in LAUNCHERS:
            for key in (b"\x1b", b"\n"):
                with self.subTest(script=script.name, key=key):
                    code, output = self.run_interactive(key, script, overrides={"TEST_SMI_ROWS": f"| 0 | {OWN_PID} |\n"})
                    self.assertIn("Enter 确认", output)
                    self.assertEqual(self.contents(self.identity_log), "")
                    if key == b"\x1b":
                        self.assertEqual(code, 130, output)
                        self.assertEqual(self.contents(self.kill_log), "")
                        self.assertEqual(self.contents(self.launch_log), "")
                    else:
                        self.assertEqual(code, 0, output)
                        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID}\n")
                        self.assertIn("visible:0\n", self.contents(self.launch_log))

    def test_every_launcher_empty_target_card_continues_without_prompt(self):
        for script in LAUNCHERS:
            with self.subTest(script=script.name):
                result = self.run_script(script, overrides={"TEST_SMI_ROWS": f"| 1 | {OTHER_CARD_PID} |\n"})
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertNotIn("Enter", result.stdout)
                self.assertEqual(self.contents(self.kill_log), "")
                self.assertIn("visible:0\n", self.contents(self.launch_log))

    def test_online_launchers_default_to_matching_bf16_weights(self):
        # Exercise default CLI arguments without creating checkpoint directories
        # on the system disk. Only the online MODEL_PATH file checks are mocked.
        self.env["MODEL_PATH"] = ""
        with self.bash_env.open("a") as stream:
            stream.write(
                '[() {\n'
                '    if [[ "$#" == 4 && "$1" == ! && "$2" == -d && "$3" == "${MODEL_PATH:-}" ]]; then return 1; fi\n'
                '    if [[ "$#" == 3 && "$1" == -f && "$2" == "${MODEL_PATH:-}/quant_model_description.json" ]]; then return 1; fi\n'
                '    builtin [ "$@"\n'
                '}\n'
            )
        online_launchers = [script for script in LAUNCHERS if "_online_" in script.name]
        self.assertTrue(online_launchers)
        for online in online_launchers:
            with self.subTest(script=online.name):
                baseline = online.with_name(online.name.split("_online_", 1)[0] + "_bf16.sh")
                self.assertTrue(baseline.is_file(), f"Missing BF16 baseline: {baseline}")
                model_paths = []
                for script in (baseline, online):
                    result = self.run_script(script, args=())
                    self.assertEqual(result.returncode, 0, result.stdout)
                    launch = self.contents(self.launch_log).split()
                    self.assertEqual(launch.count("--model-path"), 1, launch)
                    model_paths.append(launch[launch.index("--model-path") + 1])
                    self.assertEqual(self.contents(self.kill_log), "")
                self.assertEqual(model_paths[0], model_paths[1])

    def test_moe_launcher_does_not_load_retired_experiment_api(self):
        result = self.run_script(
            LLM_NPU_DIR / "qwen3.5_moe_online_w4a8.sh", args=(),
            overrides={"SGLANG_NPU_W4A8_MOE_UNFUSED_ROUTING_MIN_TOKENS": "2048"},
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--quantization mxfp_w4a8", self.contents(self.launch_log))

    def test_moe_bf16_and_w4a8_forward_explicit_cache_budget(self):
        extra = "--max-mamba-cache-size 872 --max-total-tokens 2828544"
        for name in ("qwen3.5_moe_bf16.sh", "qwen3.5_moe_online_w4a8.sh"):
            for value in ("", extra):
                with self.subTest(script=name, extra=value):
                    result = self.run_script(
                        LLM_NPU_DIR / name, args=("6", "7"),
                        overrides={"TEST_SMI_ROWS": "", "EXTRA_ARGS": value},
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    launch = self.contents(self.launch_log)
                    self.assertIn("--tp 2", launch)
                    self.assertEqual("--quantization mxfp_w4a8" in launch, "online" in name)
                    if value:
                        self.assertIn(extra, launch)
                    else:
                        self.assertNotIn("--max-mamba-cache-size", launch)
                        self.assertNotIn("--max-total-tokens", launch)
                    self.assertEqual(self.contents(self.kill_log), "")

    def test_moe_extra_args_are_not_shell_code_or_globs(self):
        marker = self.root / "must-not-be-created"
        extra = f"--dummy * $(touch {marker})"
        for name in ("qwen3.5_moe_bf16.sh", "qwen3.5_moe_online_w4a8.sh"):
            with self.subTest(script=name):
                result = self.run_script(
                    LLM_NPU_DIR / name, args=(), overrides={"EXTRA_ARGS": extra}
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn(extra, self.contents(self.launch_log))
                self.assertFalse(marker.exists())

    def test_dense_online_explicit_model_path_is_preserved(self):
        result = self.run_script(LLM_NPU_DIR / "qwen3.5_dense_online_w4a8.sh", args=())
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"--model-path {self.online} ", self.contents(self.launch_log))

    def test_launchers_default_ssm_dtype_by_model_family(self):
        for script in LLM_LAUNCHERS:
            with self.subTest(script=script.name):
                result = self.run_script(script, args=())
                self.assertEqual(result.returncode, 0, result.stdout)
                expected = "bfloat16" if script in HYBRID_LAUNCHERS else "<unset>"
                self.assertIn(f"ssm_dtype:{expected}\n", self.contents(self.launch_log))
                self.assertEqual(self.contents(self.kill_log), "")

    def test_hybrid_launchers_empty_ssm_dtype_uses_bfloat16(self):
        for script in HYBRID_LAUNCHERS:
            with self.subTest(script=script.name):
                result = self.run_script(
                    script, args=(), overrides={"SGLANG_MAMBA_SSM_DTYPE": ""}
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("ssm_dtype:bfloat16\n", self.contents(self.launch_log))

    def test_launchers_preserve_explicit_ssm_dtype(self):
        # Only tests env forwarding, not NPU support for these override values.
        for script in LLM_LAUNCHERS:
            for dtype in ("float32", "float16", "bfloat16"):
                with self.subTest(script=script.name, dtype=dtype):
                    result = self.run_script(
                        script, args=(), overrides={"SGLANG_MAMBA_SSM_DTYPE": dtype}
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertIn(f"ssm_dtype:{dtype}\n", self.contents(self.launch_log))

    def test_mtp_and_fia_modes_use_bfloat16_ssm_state(self):
        cases = [
            (LLM_NPU_DIR / "qwen3.5_dense_bf16.sh", (), {"MTP": "1"}),
            (LLM_NPU_DIR / "a5_fia_mixed_split_serve.sh", ("on",), {}),
            (LLM_NPU_DIR / "a5_fia_mixed_split_serve.sh", ("off",), {}),
        ]
        for script, args, overrides in cases:
            with self.subTest(script=script.name, args=args, overrides=overrides):
                result = self.run_script(script, args, overrides)
                self.assertEqual(result.returncode, 0, result.stdout)
                launch = self.contents(self.launch_log)
                self.assertIn("ssm_dtype:bfloat16\n", launch)
                if overrides.get("MTP") == "1":
                    self.assertIn("--speculative-algorithm NEXTN", launch)

    def test_launchers_are_executable(self):
        for script in [CLEANER, *LAUNCHERS]:
            with self.subTest(script=script.name):
                self.assertTrue(os.access(script, os.X_OK), f"Not executable: {script}")

    def test_shell_syntax(self):
        for script in [CLEANER, LLM_NPU_DIR / "common/npu-launch.sh", *LAUNCHERS]:
            with self.subTest(script=script.name):
                result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_device_count_and_all_for_every_launcher(self):
        for script in LAUNCHERS:
            for count in (1, 2, 8):
                with self.subTest(script=script.name, count=count):
                    result = self.run_script(
                        script, ("all",),
                        {"TEST_NPU_COUNT": str(count), "TEST_SMI_ROWS": ""},
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    mask = ",".join(map(str, range(count)))
                    launch = self.contents(self.launch_log)
                    self.assertIn(f"visible:{mask}\n", launch)
                    self.assert_parallel_size(script, launch, count)
                    self.assertEqual(self.contents(self.device_log), "<unset>\n")

    def test_nonzero_device_ids_determine_tp_by_count(self):
        for script in LAUNCHERS:
            for devices in (("3",), ("5", "3")):
                with self.subTest(script=script.name, devices=devices):
                    result = self.run_script(script, devices, {"TEST_SMI_ROWS": ""})
                    self.assertEqual(result.returncode, 0, result.stdout)
                    launch = self.contents(self.launch_log)
                    self.assertIn(f"visible:{','.join(devices)}\n", launch)
                    self.assert_parallel_size(script, launch, len(devices))
                    self.assertEqual(self.contents(self.device_log), "")

    def test_default_tp_two_is_preserved_with_all_devices_visible(self):
        script = self.root / "default-tp-two.sh"
        script.write_text(
            '#!/usr/bin/env bash\n'
            f'source "{LLM_NPU_DIR}/common/npu-launch.sh"\n'
            'npu_prepare_launch 2 "$@" || exit $?\n'
            'sglang serve --tp "$NPU_TP_SIZE"\n'
        )
        script.chmod(0o755)
        for args, tp in (((), 2), (("-f",), 2), (("3",), 1), (("all",), 8)):
            with self.subTest(args=args):
                result = self.run_script(script, args, {"TEST_SMI_ROWS": ""})
                self.assertEqual(result.returncode, 0, result.stdout)
                mask = "3" if args == ("3",) else "0,1,2,3,4,5,6,7"
                self.assertIn(f"visible:{mask}\n", self.contents(self.launch_log))
                self.assertRegex(self.contents(self.launch_log), rf"--tp {tp}(?: |$)")
                if not args or args == ("-f",):
                    self.assertEqual(self.contents(self.query_log), "")

    def test_invalid_devices_and_failed_count_abort_before_cleanup(self):
        cases = [(("all", "0"), {}), (("all", "all"), {}), (("3", "3"), {}), (("oops",), {})]
        for args in ((), ("all",)):
            for overrides in ({"TEST_DEVICE_STATUS": "1"}, {"TEST_NPU_COUNT": "0"}, {"TEST_NPU_COUNT": "invalid"}):
                cases.append((args, overrides))
        for script in LAUNCHERS:
            for args, overrides in cases:
                with self.subTest(script=script.name, args=args, overrides=overrides):
                    result = self.run_script(script, args, overrides)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(self.contents(self.query_log), "")
                    self.assertEqual(self.contents(self.kill_log), "")
                    self.assertEqual(self.contents(self.launch_log), "")

    def test_all_confirmation_can_continue_or_cancel(self):
        for script in LAUNCHERS:
            for key in (b"\n", b"\x1b"):
                with self.subTest(script=script.name, key=key):
                    code, output = self.run_interactive(key, script, args=("all",))
                    self.assertEqual(code, 0 if key == b"\n" else 130, output)
                    if key == b"\n":
                        self.assertEqual(self.contents(self.kill_log), f"-9 -- {OWN_PID} {OTHER_PID} {OTHER_CARD_PID}\n")
                        self.assertIn("visible:0,1,2,3,4,5,6,7\n", self.contents(self.launch_log))
                    else:
                        self.assertEqual(self.contents(self.kill_log), "")
                        self.assertEqual(self.contents(self.launch_log), "")

    def test_diffusion_uses_native_parallelism_not_llm_tp(self):
        self.assertEqual(len(DIFFUSION_LAUNCHERS), 10)
        for script in DIFFUSION_LAUNCHERS:
            with self.subTest(script=script.name):
                result = self.run_script(script, ("5", "3"), {"TEST_SMI_ROWS": ""})
                self.assertEqual(result.returncode, 0, result.stdout)
                launch = self.contents(self.launch_log)
                self.assertIn("visible:5,3\n", launch)
                self.assert_parallel_size(script, launch, 2)
                self.assertNotIn("--tp", launch)
                self.assertNotIn("TP=", result.stdout)

    def test_diffusion_resource_paths_are_independent_of_cwd(self):
        result = self.run_script(DIFFUSION_NPU_DIR / "ti2v_bf16.sh", args=())
        self.assertEqual(result.returncode, 0, result.stdout)
        launch = self.contents(self.launch_log)
        self.assertIn("args:generate ", launch)
        self.assertIn(f"--image-path {DIFFUSION_DIR}/assets/gyro.jpg ", launch)
        self.assertIn("--output-path ./outputs_bf16", launch)
        self.assertIn("--guidance-scale 5.0 --fps 24 --seed 42", launch)

        result = self.run_script(DIFFUSION_NPU_DIR / "i2v_offline_mxfp8.sh", args=())
        self.assertEqual(result.returncode, 0, result.stdout)
        launch = self.contents(self.launch_log)
        self.assertIn(f"--image-path {DIFFUSION_DIR}/assets/gyro.jpg ", launch)
        self.assertIn(f"--output-path {self.root}/outputs_i2v_mxfp8_fa_check ", launch)
        self.assertTrue((self.root / "outputs_i2v_mxfp8_fa_check/run.log").exists())

    def mock_i2v_profiler(self):
        package = self.root / "mock_modules/torch_npu/profiler"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "profiler.py").write_text(
            'import os\nfrom pathlib import Path\n'
            'def analyse(path, max_process_number, export_type):\n'
            '    assert export_type == "text" and max_process_number == 1\n'
            '    with open(os.environ["TEST_ANALYSIS_LOG"], "a") as log:\n'
            '        log.write(path + "\\n")\n'
            '    if os.getenv("TEST_TRACE") == "0": return\n'
            '    output = Path(path) / "ASCEND_PROFILER_OUTPUT"\n'
            '    output.mkdir(exist_ok=True)\n'
            '    (output / "trace_view.json").write_text("{}")\n'
        )
        self.env.update(
            TEST_MOCK_PACKAGE=str(package.parents[1]),
            TEST_REAL_PYTHON=sys.executable,
            TEST_ANALYSIS_LOG=str(self.root / "analysis.log"),
        )
        original_python = (self.bin_dir / "python3").read_text()
        self.mock(
            "python3",
            'if [[ "$1" == */wait_npu_profile.py ]]; then\n'
            '    exec env PYTHONPATH="$TEST_MOCK_PACKAGE" "$TEST_REAL_PYTHON" "$@"\n'
            'fi\n' + original_python,
        )
        self.mock(
            "sglang",
            'printf "attention:%s\\ncache_dit:%s\\nvisible:%s\\ntrace_dir:%s\\n" '
            '"$SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION" "$SGLANG_CACHE_DIT_ENABLED" '
            '"$ASCEND_RT_VISIBLE_DEVICES" "$SGLANG_DIFFUSION_TORCH_PROFILER_DIR" '
            '> "$TEST_LAUNCH_LOG"\n'
            'printf "arg:%s\\n" "$@" >> "$TEST_LAUNCH_LOG"\n'
            'args=("$@"); ranks=1\n'
            'for i in "${!args[@]}"; do\n'
            '    if [[ "${args[$i]}" == --num-gpus ]]; then ranks=${args[$((i + 1))]}; fi\n'
            'done\n'
            'ranks=${TEST_CAPTURE_RANKS:-$ranks}\n'
            'if [[ "${TEST_RAW:-1}" == 1 ]]; then\n'
            '    for ((rank=0; rank<ranks; rank++)); do\n'
            '        capture="$SGLANG_DIFFUSION_TORCH_PROFILER_DIR/rank${rank}_ascend_pt"\n'
            '        mkdir -p "$capture"\n'
            '        printf "raw" > "$capture/raw.data"\n'
            '        if [[ "${TEST_ASYNC:-0}" == 1 ]]; then\n'
            '            printf \'{"state":"running"}\' > "$capture/sglang_analysis.json"\n'
            '            (\n'
            '                /bin/sleep 0.2\n'
            '                if [[ "${TEST_ASYNC_FAIL:-0}" == 1 && "$rank" == 1 ]]; then\n'
            '                    printf \'{"state":"failed","error":"rank1 parser failed"}\' > "$capture/status.tmp"\n'
            '                else\n'
            '                    mkdir -p "$capture/ASCEND_PROFILER_OUTPUT"\n'
            '                    printf "{}" > "$capture/ASCEND_PROFILER_OUTPUT/trace_view.json"\n'
            '                    printf \'{"state":"succeeded"}\' > "$capture/status.tmp"\n'
            '                fi\n'
            '                mv "$capture/status.tmp" "$capture/sglang_analysis.json"\n'
            '            ) > "$capture/test-parser.log" 2>&1 < /dev/null &\n'
            '        elif [[ "${TEST_TRACE:-1}" == 1 ]]; then\n'
            '            mkdir -p "$capture/ASCEND_PROFILER_OUTPUT"\n'
            '            printf "{}" > "$capture/ASCEND_PROFILER_OUTPUT/trace_view.json"\n'
            '        else\n'
            '            printf \'{"state":"failed","error":"no nonempty trace_view.json"}\' > "$capture/sglang_analysis.json"\n'
            '        fi\n'
            '    done\n'
            'fi\n'
            'if [[ "$SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION" == 1 && "${TEST_FA:-1}" == 1 ]]; then\n'
            '    echo "Using MXFP8 quantized Ascend Flash Attention."\n'
            'fi\n'
            'exit "${TEST_GENERATE_STATUS:-0}"\n',
        )

    def test_i2v_profile_matched_parameters_and_separate_outputs(self):
        self.mock_i2v_profiler()
        launches = []
        for mode, attention in (("bf16", "0"), ("mxfp8", "1")):
            result = self.run_script(
                I2V_PROFILER, (mode, "5", "3"),
                {"TEST_SMI_ROWS": "", "SGLANG_CACHE_DIT_ENABLED": "1",
                 "SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION": str(1 - int(attention))},
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            launch = self.contents(self.launch_log)
            launches.append(launch)
            self.assertIn(f"attention:{attention}\ncache_dit:0\nvisible:5,3\n", launch)
            self.assertIn("arg:--num-gpus\narg:2\n", launch)
            self.assertNotIn("arg:--num-profiled-timesteps\n", launch)
            self.assertIn("arg:--num-inference-steps\narg:2\n", launch)
            self.assertIn("arg:--warmup-mode\narg:request\narg:--warmup-steps\narg:2\n", launch)
            self.assertNotIn("arg:--attention-backend\n", launch)
            self.assertNotIn("arg:--quantization\n", launch)
            self.assertIn("arg:--profile-all-stages\n", launch)
            self.assertIn(f"arg:{DIFFUSION_DIR}/assets/gyro.jpg\n", launch)
            directories = list((self.root / "outputs_i2v_profile").glob(f"{mode}-*"))
            self.assertEqual(len(directories), 1)
            self.assertTrue((directories[0] / "run.log").is_file())
            self.assertIn("NPU trace:", result.stdout)
            self.assertFalse((self.root / "analysis.log").exists())
            self.assertFalse((directories[0] / "analysis.log").exists())
            self.assertIn(f"trace_dir:{directories[0]}/traces\n", launch)
            self.assertTrue((directories[0] / "traces/rank0_ascend_pt/raw.data").exists())
        # With the same mock model, only the run's output directory differs in argv.
        def without_output(launch):
            return [line for line in launch.splitlines() if line.startswith("arg:")
                    and not line.startswith(f"arg:{self.root}/outputs_i2v_profile/")]
        self.assertEqual(without_output(launches[0]), without_output(launches[1]))
        self.assertEqual(self.contents(self.kill_log), "")

    def test_i2v_profile_custom_step_count_and_no_overwrite(self):
        self.mock_i2v_profiler()
        model = self.root / "model with spaces"
        model.mkdir()
        for _ in range(2):
            result = self.run_script(
                I2V_PROFILER, ("bf16",),
                {"MODEL_PATH": str(model), "PROFILE_STEPS": "3"},
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            launch = self.contents(self.launch_log)
            self.assertIn("arg:--num-inference-steps\narg:3\n", launch)
            self.assertIn(f"arg:--model-path\narg:{model}\n", launch)
        self.assertEqual(len(list((self.root / "outputs_i2v_profile").glob("bf16-*"))), 2)

    def test_i2v_profile_rejects_fallback_missing_trace_and_generate_failure(self):
        self.mock_i2v_profiler()
        for overrides, status, message in (
            ({"TEST_FA": "0"}, 1, "fallback"),
            ({"TEST_TRACE": "0"}, 1, "trace_view.json"),
            ({"TEST_RAW": "0"}, 1, "未找到原始"),
            ({"TEST_GENERATE_STATUS": "42"}, 42, ""),
        ):
            with self.subTest(overrides=overrides):
                result = self.run_script(I2V_PROFILER, ("mxfp8",), overrides)
                self.assertEqual(result.returncode, status, result.stdout)
                self.assertIn(message, result.stdout)
                self.assertNotIn("采集结束", result.stdout)
                # A broken native export must not be masked by offline auto-repair.
                self.assertFalse((self.root / "analysis.log").exists())

    def test_i2v_profile_waits_for_async_analysis_on_all_ranks(self):
        self.mock_i2v_profiler()
        result = self.run_script(
            I2V_PROFILER, ("bf16", "0", "1"),
            {"TEST_SMI_ROWS": "", "TEST_ASYNC": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("生成命令成功", result.stdout)
        self.assertIn("开始等待自动解析结果", result.stdout)
        self.assertEqual(result.stdout.count("NPU trace:"), 2)
        self.assertFalse((self.root / "analysis.log").exists())

    def test_i2v_profile_separates_generation_and_async_parser_failure(self):
        self.mock_i2v_profiler()
        result = self.run_script(
            I2V_PROFILER, ("bf16", "0", "1"),
            {"TEST_SMI_ROWS": "", "TEST_ASYNC": "1", "TEST_ASYNC_FAIL": "1"},
        )
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("生成命令成功", result.stdout)
        self.assertIn("生成成功，但 profiling 验证失败", result.stdout)
        self.assertIn("rank1 parser failed", result.stdout)
        self.assertNotIn("采集结束", result.stdout)
        self.assertFalse((self.root / "analysis.log").exists())

    def test_i2v_profile_rejects_incomplete_rank_set(self):
        self.mock_i2v_profiler()
        result = self.run_script(
            I2V_PROFILER, ("bf16", "0", "1"),
            {"TEST_SMI_ROWS": "", "TEST_CAPTURE_RANKS": "1"},
        )
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("期望 2 份", result.stdout)
        self.assertFalse((self.root / "analysis.log").exists())

    def test_i2v_profile_bad_inputs_do_not_launch_or_clean(self):
        cases = [(("oops",), {}), (("bf16",), {"MODEL_PATH": ""}),
                 (("bf16",), {"MODEL_PATH": str(self.offline)}),
                 (("mxfp8",), {"MODEL_PATH": str(self.root / "missing")})]
        cases += [(("bf16",), {"PROFILE_STEPS": value})
                  for value in ("0", "1", "-1", "-2", "41", "abc")]
        for args, overrides in cases:
            with self.subTest(args=args, overrides=overrides):
                result = self.run_script(I2V_PROFILER, args, overrides)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertEqual(self.contents(self.launch_log), "")
                self.assertEqual(self.contents(self.query_log), "")
                self.assertEqual(self.contents(self.kill_log), "")

    def test_i2v_profile_help_and_shell_syntax(self):
        result = self.run_script(I2V_PROFILER, ("--help",), {"MODEL_PATH": ""})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("PROFILE_STEPS", result.stdout)
        self.assertEqual(self.contents(self.device_log), "")
        result = subprocess.run(["bash", "-n", str(I2V_PROFILER)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_i2v_mxfp8_attention_check_defaults(self):
        result = self.run_script(DIFFUSION_NPU_DIR / "i2v_offline_mxfp8.sh", args=())
        self.assertEqual(result.returncode, 0, result.stdout)
        launch = self.contents(self.launch_log)
        self.assertIn("mxfp8_attention:1\n", launch)
        # The launcher must not print the runtime success marker itself.
        self.assertNotIn("Using MXFP8 quantized Ascend Flash Attention.", result.stdout)
        self.assertIn("--height 720 --width 1024 ", launch)
        self.assertIn("--num-frames 81 --num-inference-steps 40 ", launch)
        self.assertIn("steps=40", result.stdout)
        self.assertNotIn("--attention-backend", launch)
        self.assertNotIn("--quantization", launch)
        self.assertIn(f"--image-path {DIFFUSION_DIR}/assets/gyro.jpg ", launch)
        self.assertFalse((self.root / "outputs_i2v_mxfp8").exists())

    def test_i2v_mxfp8_attention_check_preserves_explicit_opt_out(self):
        result = self.run_script(
            DIFFUSION_NPU_DIR / "i2v_offline_mxfp8.sh", args=(),
            overrides={"SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION": "0"},
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("mxfp8_attention:0\n", self.contents(self.launch_log))

    def test_a5_modes_accept_all(self):
        script = LLM_NPU_DIR / "a5_fia_mixed_split_serve.sh"
        for mode in ("on", "off"):
            result = self.run_script(script, (mode, "-f", "all"))
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertRegex(self.contents(self.launch_log), r"--tp 8(?: |$)")

    def test_a5_default_bench_root_resolves_to_repo_llm_fia_bench(self):
        script = LLM_NPU_DIR / "a5_fia_mixed_split_serve.sh"
        env_file = self.root / "bash-env-no-mkdir.sh"
        env_file.write_text(
            self.bash_env.read_text() + "mkdir() { :; }\nexport -f mkdir\n"
        )
        result = self.run_script(
            script,
            ("on", "-f", "0"),
            {"BASH_ENV": str(env_file), "BENCH_ROOT": "", "TEST_SMI_ROWS": ""},
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"profiler 目录: {LLM_DIR}/fia_bench/on", result.stdout)
        self.assertNotIn("/llm/llm/fia_bench", result.stdout)

    def test_all_launchers_use_portable_shebang_strict_mode_and_default_weight_root(self):
        import re

        env_file = self.root / "bash-env-default-weights.sh"
        env_file.write_text(
            self.bash_env.read_text()
            + '[() {\n'
            '    if [[ "$#" == 4 && "$1" == ! && "$2" == -d && "$3" == /mnt/share/weight/* ]]; then return 1; fi\n'
            '    if [[ "$#" == 3 && "$1" == -f && "$2" == /mnt/share/weight/*/quant_model_description.json ]]; then\n'
            '        [[ "${TEST_OFFLINE:-0}" == 1 ]] && return 0 || return 1\n'
            '    fi\n'
            '    if [[ "$#" == 4 && "$1" == ! && "$2" == -f && "$3" == /mnt/share/weight/*/quant_model_description.json ]]; then\n'
            '        [[ "${TEST_OFFLINE:-0}" == 1 ]] && return 1 || return 0\n'
            '    fi\n'
            '    builtin [ "$@"\n'
            '}\n'
        )
        for script in [*LAUNCHERS, I2V_PROFILER]:
            text = script.read_text()
            with self.subTest(script=script.name):
                self.assertEqual(text.splitlines()[0], "#!/usr/bin/env bash")
                self.assertIn("set -euo pipefail", text)
                if script in [*DIFFUSION_LAUNCHERS, I2V_PROFILER]:
                    self.assertIsNone(re.search(r"(?:^|\s)--warmup(?:\s|$)", text))
        for script in LAUNCHERS:
            is_offline = "_offline_" in script.name or script.name == "ti2v_int8.sh"
            with self.subTest(script=script.name):
                result = self.run_script(
                    script, args=(),
                    overrides={
                        "BASH_ENV": str(env_file),
                        "MODEL_PATH": "",
                        "TEST_OFFLINE": "1" if is_offline else "0",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                tokens = self.contents(self.launch_log).split()
                self.assertIn("--model-path", tokens)
                model_path = tokens[tokens.index("--model-path") + 1]
                self.assertTrue(model_path.startswith("/mnt/share/weight/"), model_path)

    def test_all_launchers_forward_extra_args_without_shell_expansion(self):
        marker = self.root / "must-not-be-created"
        extra = f"--dummy * $(touch {marker})"
        for script in LAUNCHERS:
            with self.subTest(script=script.name):
                result = self.run_script(script, args=(), overrides={"EXTRA_ARGS": extra})
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn(extra, self.contents(self.launch_log))
                self.assertFalse(marker.exists())
        self.mock_i2v_profiler()
        result = self.run_script(I2V_PROFILER, args=("mxfp8",), overrides={"EXTRA_ARGS": extra})
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"arg:--dummy\narg:*\narg:$(touch\narg:{marker})\n", self.contents(self.launch_log))
        self.assertFalse(marker.exists())

    def test_all_qwen35_launchers_support_mtp_mode(self):
        qwen35_launchers = [s for s in LLM_LAUNCHERS if s.name.startswith("qwen3.5_")]
        self.assertEqual(len(qwen35_launchers), 12)
        for script in qwen35_launchers:
            with self.subTest(script=script.name):
                result = self.run_script(script, args=(), overrides={"MTP": "1"})
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("--speculative-algorithm NEXTN", self.contents(self.launch_log))


if __name__ == "__main__":
    unittest.main()
