# 领域文档（Domain Docs）

本仓库采用**单上下文（`single-context`）**布局：仓库根目录放置 `GLOSSARY.md`，`docs/adr/` 存放架构决策记录（ADR）。

## 探索代码前先读这些

- 仓库根目录的 **`GLOSSARY.md`**（若已存在）
- **`docs/adr/`**：阅读与你即将改动的领域相关的 ADR

若两者尚未创建，请**静默继续**——不要提示它们缺失，也不要建议提前创建。当实际敲定术语或架构决策时，`/domain-modeling` skill（通过 `/grill-with-docs` 与 `/improve-codebase-architecture` 触发）会按需懒创建它们。

## 目录结构

```text
/
├── GLOSSARY.md
├── docs/
│   ├── adr/
│   │   └── 0001-<slug>.md
│   └── agents/
└── AGENTS.md
```

## 与现有文档的分工

- `AGENTS.md`：工作流规则、worktree 约束、验证边界与文档索引。
- `GLOSSARY.md`：纯粹的领域词汇表（不放实现细节、规格说明或状态追踪）。
- `docs/adr/`：低频、难以逆转的重大架构权衡决策。

## 遵循词汇表术语

在输出中提及领域概念时（包括 Issue 标题、重构提案、假设陈述、测试命名等），使用 `GLOSSARY.md` 中定义的标准术语，不要漂移到词汇表明确规避的同义词。

若你需要的概念尚未收录进词汇表，这是一个信号：要么你在自造项目并未使用的表述（请重新斟酌），要么确实存在词汇缺口（记录下来留待 `/domain-modeling` 补充）。

## 显式标注 ADR 冲突

若你的方案或结论与现有 ADR 相悖，必须显式点出，切勿静默覆盖：

> _Contradicts ADR-0001 (...)，但值得重新讨论，因为……_
