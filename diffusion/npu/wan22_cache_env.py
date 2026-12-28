"""Validate the execution environment shared by Wan cache runs and profiles."""


def validate_stack(stack: dict, cards: int, *, cache_dit: bool = False) -> dict:
    """Return the versions and model common to serial and parallel CFG."""
    required = ["sglang", "torch", "torch-npu", "CANN_VERSION", "SGLANG_REV"]
    if cache_dit:
        required.append("cache-dit")
    for name in required:
        value = stack.get(name)
        if not isinstance(value, str) or value.strip().lower() in (
            "",
            "mock",
            "unknown",
        ):
            raise ValueError(f"缺少 {name} 版本")
    hardware = stack.get("hardware")
    if (
        not isinstance(hardware, list)
        or cards not in (1, 2, 8)
        or len(hardware) != cards
    ):
        raise ValueError("设备数量与 CFG 计划不符")
    models = {str(name).upper().replace(" ", "") for name in hardware}
    if len(models) != 1 or "950DT" not in next(iter(models)):
        raise ValueError("设备与 Ascend 950DT 计划不符")
    return {"model": models.pop(), **{name: stack[name] for name in required}}
