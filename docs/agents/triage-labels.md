# 分诊标签映射（Triage Labels）

第三方 skills 以五个标准分诊角色来表述状态；本文件将这些角色映射到 `TallMessiWu/sglang-forge`（个人研发与评测仓库）实际使用的中文标签字符串。

| Label in mattpocock/skills | 本仓标签 | 含义 |
| --- | --- | --- |
| `needs-triage` | `待梳理` | 随手记的想法或新问题，待明确范围与优先级 |
| `needs-info` | `待补信息` | 缺前提条件（如真机日志、CANN/`torch_npu`/wheel 版本、上游 PR 状态） |
| `ready-for-agent` | `可交付agent` | 规格清晰，agent 可直接改代码/脚本/单测并做静态或 CPU 验证 |
| `ready-for-human` | `需人工处理` | 需人工介入（Ascend 真机验证、上游沟通/评审决策、需授权操作） |
| `wontfix` | `不予处理` | 上游已修、无净收益放弃或超出本仓范围 |

类别角色使用本仓标签：`bug`（缺陷，保留英文惯用词）与 `功能`（对应 skill 中的 `enhancement`）。

长期父追踪与 RFC 蓝图 Issue（如演进总纲、各 RFC 父单、重构总跟踪）标记 `追踪` 标签，不挂上述 5 个状态标签，也不纳入 `/triage` 的待分诊队列；实际排期与分诊仅针对其拆出的具体子 Issue 进行。

当某个 skill 提及分诊角色时（例如 `"apply the AFK-ready triage label"`），请使用上表中对应的本仓标签字符串。

若本仓调整了实际使用的标签词汇，直接修改上表的“本仓标签”列即可。
