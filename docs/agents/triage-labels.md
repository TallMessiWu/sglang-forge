# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual Chinese label strings used in `TallMessiWu/sglang_quant_eval` (a solo research/eval repository).

| Label in mattpocock/skills | Label in our tracker | Meaning |
| --- | --- | --- |
| `needs-triage` | `待梳理` | 随手记的想法或新问题，待明确范围与优先级 |
| `needs-info` | `待补信息` | 缺前提条件（如真机日志、CANN/`torch_npu`/wheel 版本、上游 PR 状态） |
| `ready-for-agent` | `可交付agent` | 规格清晰，agent 可直接改代码/脚本/单测并做静态或 CPU 验证 |
| `ready-for-human` | `需人工处理` | 需人工介入（Ascend 真机验证、上游沟通/评审决策、需授权操作） |
| `wontfix` | `不予处理` | 上游已修、无净收益放弃或超出本仓范围 |

Category roles use the repository's existing GitHub labels: `bug` and `enhancement`.

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

Edit the "Label in our tracker" column to match whatever vocabulary you actually use.
