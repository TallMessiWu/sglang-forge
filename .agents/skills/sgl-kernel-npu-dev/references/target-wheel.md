# Target-specific wheel contract

## Stable APIs

Both target wheels provide the same entry points:

```python
from sgl_kernel_npu.norm.gemma_rmsnorm import npu_gemma_rms_norm
from sgl_kernel_npu.norm.add_rmsnorm_bias import add_gemma_rms_norm
```

- `npu_gemma_rms_norm(input, weight, eps=1e-6) -> (output, rstd)`
- `add_gemma_rms_norm(hidden_state, weight, residual, variance_epsilon) -> (norm_output, residual_sum)`

Gemma checkpoint weights are offsets. The `Ascend910` wheel uses the native Gemma operator. The `Ascend950` wheel uses `npu_rms_norm(input, 1 + weight, eps)`. Both use `npu_add_rms_norm(hidden_state, residual, 1 + weight, variance_epsilon)` for the residual API.

## Packaging

Under `python/sgl_kernel_npu/target_providers/<target>/`, each provider's relative path is its installed module path. For example, `Ascend950/norm/gemma_rmsnorm.py` becomes `sgl_kernel_npu/norm/gemma_rmsnorm.py`.

During setuptools `build_py`, `build_tools/target_provider.py` requires `SGL_KERNEL_NPU_BUILD_TARGET` to be `Ascend910` or `Ascend950`. It copies the selected target's Python files into `build_lib/sgl_kernel_npu/` and rejects collisions with common modules. Both targets must supply the same module set. The wheel excludes the source `target_providers` tree and contains one implementation per public module.

The logical wheel target selects the Python provider. The compiler target selects the architecture and operations built into the native kernels. Use the [build guide](../../../../docs/sgl-kernel-npu-build.md#构建) for target selection and its [validation section](../../../../docs/sgl-kernel-npu-build.md#验证) for staged, packaged and installed checks.
