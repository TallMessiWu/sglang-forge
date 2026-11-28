# Domain Docs

This repository uses a **single-context** layout: `GLOSSARY.md` at the repo root and `docs/adr/` for architecture decision records.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root (when present)
- **`docs/adr/`**: read ADRs that touch the area you're about to work in

If either doesn't exist yet, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill (reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates them lazily when terms or decisions actually get resolved.

## File structure

```text
/
├── GLOSSARY.md
├── docs/
│   ├── adr/
│   │   └── 0001-<slug>.md
│   └── agents/
└── AGENTS.md
```

## Division with existing docs

- `AGENTS.md`: workflow rules, worktree constraints, validation boundaries, and doc index.
- `GLOSSARY.md`: pure domain vocabulary (no implementation details, specs, or status tracking).
- `docs/adr/`: rare, hard-to-reverse architectural trade-offs.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0001 (...), but worth reopening because…_
