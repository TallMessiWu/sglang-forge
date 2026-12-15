---
name: pr-review-reply
description: 以 PR 作者视角起草并发送简洁的 GitHub PR 检视意见回复（review comment replies），遵循用户偏好的精炼风格。适用于拟定、润色或回复已有 PR review thread / 检视意见。不适用于作为评审者撰写新的 review comments（请用 pr-review-comment）或撰写 PR 描述（请用 pr）。
---

# PR 检视意见回复规范

以 PR 作者视角起草或发送 GitHub PR 检视意见（review thread）回复时遵循以下规范。

## 工作流

1. **先拟稿再发送**：调用任何 GitHub 写入 API 前，先向用户展示全部拟定回复并等待确认，除非用户明确要求直接发送。
2. **清晰标注对应线程**：按文件与 review thread 分组列出草稿，附带文件路径和对应评论/讨论引用，方便用户快速核对。
3. **语言跟随评审者**：回复语言与 reviewer 评论保持一致（开源 PR 通常为英文）。
4. **强检并回复到对应评论下**：发送前用 `./.venv/bin/python scripts/check_text_conventions.py review-reply "<body_text>"` 校验（拦客套开场与非正式 Ascend 芯片简称），通过后通过 `gh api repos/<owner>/<repo>/pulls/<pr>/comments/<comment_id>/replies --method POST -f body=...` 直接回复目标评论，发送后附上已发送评论的链接。

## 语气与篇幅

- **去掉客套和捧场语**：不要使用 `Good catch!`、`Good point!`、`Great suggestion!`、`Thanks for pointing this out!`、`Makes sense!` 等开场客套话。
- **极简直入主题**：优先控制在 1 句话以内；能用一个短语说清时绝不展开成多句总结。
- **避免信息堆砌**：必要时用反引号标出关键符号名或短 commit SHA，不要罗列冗长的内部测试函数名或琐碎实现细节。
- **去 AI 味校验（复用 `unslop`）**：英文回复（尤其是场景 2、3 的说明句）定稿前读取并对照 [unslop](../unslop/SKILL.md) 过一遍（重点遵守 `#3`、`#7`–`#10`、`#13`–`#14`、`#22`–`#23`、`#26`–`#29`、`#31`–`#32`），**跳过 `#33`** 以保留 `Fixed!`、`Fixed in <sha>.` 等极简口语格式。

## 分场景回复模板

### 1. 完全按 reviewer 明确建议修改
当 reviewer 给出了具体修改方案，且我们完全按其建议落实改动时，直接回复：
- `Fixed!`

不要重复复述改了什么。

### 2. reviewer 指出问题或给出多选方案（需要交代实际改法）
以 ``Fixed in `<short_sha>`.``（若无对应 commit 可用 `Fixed.`）开头，紧跟 **1 句**简明说明所选方案或关键行为变化。若补充了单测，末尾顺带一句即可（`..., with a unit test added.`）。

示例：
> Fixed in `2db3f70c16`. `should_split_merged_linear` now checks `merged_prefix` as well and raises `ValueError` when both packed and split entries exist, with a unit test added.

示例（在 reviewer 给出的多个选项中选定其一）：
> Fixed in `2db3f70c16`. Explicitly rejected `gate_up_proj` LoRA targeting a split mixed-precision MLP in `LoRAManager.init_lora_modules` (while keeping other LoRA targets working), with a unit test added.

### 3. 回答疑问或说明为何不改 / 暂缓处理
用 1–2 句直接给出结论和具体原因或权衡，保持中性客观，不加致歉或客套修饰。

示例：
> Kept this as-is because `LoRAMemoryPool` packs `gate_up_proj` weights together; routing split projections would require broader memory-pool changes outside this PR.
