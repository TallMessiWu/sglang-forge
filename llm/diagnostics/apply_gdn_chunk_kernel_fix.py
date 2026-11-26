#!/usr/bin/env python3
"""Apply sgl-kernel-npu commit 489731a to the current Python installation."""

from importlib.metadata import PackageNotFoundError, distribution
from os import environ
from pathlib import Path
from subprocess import run

OPERATOR_PATH = Path("sgl_kernel_npu/operators/attention/gdn/chunk_gated_delta_rule.py")
PATCH = """\
--- a/sgl_kernel_npu/operators/attention/gdn/chunk_gated_delta_rule.py
+++ b/sgl_kernel_npu/operators/attention/gdn/chunk_gated_delta_rule.py
@@ -17,11 +17,11 @@
     return torch.ops.npu.chunk_gated_delta_rule(
         query,
         key,
         value,
-        beta,
-        initial_state,
-        actual_seq_lengths,
-        scale,
-        g,
-        chunk_state,
+        beta=beta,
+        initial_state=initial_state,
+        actual_seq_lengths=actual_seq_lengths,
+        scale=scale,
+        g=g,
+        chunk_state=chunk_state,
     )
"""


def main() -> None:
    try:
        package = distribution("sgl-kernel-npu")
    except PackageNotFoundError:
        raise SystemExit("sgl-kernel-npu is not installed in this Python.") from None

    site_packages = Path(package.locate_file("")).resolve()
    operator_file = site_packages / OPERATOR_PATH
    if not operator_file.is_file():
        raise SystemExit(f"Installed GDN wrapper not found: {operator_file}")

    apply = ["git", "apply", "--no-index"]
    # An environment inside a checkout must still apply paths relative to site-packages.
    options = dict(
        cwd=site_packages,
        env={**environ, "GIT_CEILING_DIRECTORIES": str(site_packages.parent)},
        input=PATCH,
        text=True,
        capture_output=True,
    )
    if run([*apply, "--check", "--reverse"], **options).returncode == 0:
        print(f"GDN fix already applied: {operator_file}")
        return

    result = run(apply, **options)
    if result.returncode:
        raise SystemExit(
            f"Cannot apply the GDN fix to {operator_file}\n{result.stderr}"
        )
    print(f"Applied the GDN fix: {operator_file}")


if __name__ == "__main__":
    main()
