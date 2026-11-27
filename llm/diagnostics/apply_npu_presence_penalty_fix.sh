#!/usr/bin/env bash
set -euo pipefail

# Apply the temporary sampling fix to the SGLang checkout used on the server.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sglang_checkout="$(cd -- "$script_dir/../.." && pwd)/sglang"

if [[ ! -e "$sglang_checkout/.git" ||
      ! -f "$sglang_checkout/python/sglang/srt/sampling/penalties.py" ]]; then
    printf 'SGLang sampling source not found under %s\n' "$sglang_checkout" >&2
    exit 1
fi

sampling_patch=$(cat <<'PATCH'
--- a/python/sglang/srt/sampling/penalties.py
+++ b/python/sglang/srt/sampling/penalties.py
@@ -543,7 +543,11 @@ def _compute_logit_penalties(
         if frequency is not None:
             additive.addcmul_(counts, frequency, value=-1)
         if presence is not None:
-            additive.addcmul_(present, presence, value=-1)
+            if _is_npu:
+                # ACLNN addcmul does not accept a bool tensor input.
+                additive.sub_(torch.where(present, presence, 0.0))
+            else:
+                additive.addcmul_(present, presence, value=-1)
         if min_new_tokens is not None:
             stop_penalties = torch.zeros(
                 (counts.shape[0], vocab_size + 1), dtype=torch.float32, device=device
PATCH
)

if git -C "$sglang_checkout" apply --check --reverse <<< "$sampling_patch" 2>/dev/null; then
    printf 'NPU presence penalty fix already applied: %s\n' "$sglang_checkout"
    exit 0
fi

git -C "$sglang_checkout" apply <<< "$sampling_patch"
printf 'Applied the NPU presence penalty fix: %s\n' "$sglang_checkout"
