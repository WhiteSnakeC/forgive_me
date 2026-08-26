# AAAAA Codex Project Instructions

This repository uses a Titan-derived hard workflow adapted for this package.

## Active Rule Chain

1. `AGENTS.md`
2. `docs/ops/AAAA_CODEX_RULES.md`
3. `docs/ops/CODEX_RULES.md` as copied Titan provenance/reference
4. `docs/ops/CODEX_SKILL_ROUTING.md`
5. `docs/ops/CODEX_WORKCHAIN.md`
6. `.agents/skills/`
7. `skills/external/`
8. `rules/common/`
9. `rules/python/`

If these conflict, use `docs/ops/AAAA_CODEX_RULES.md` for AAAAA project work.
Titan-specific lane rules are not active unless the user explicitly asks to work in Titan.

## Mandatory Defaults

- Default language: Chinese, with technical terms kept in English.
- Default response shape: apply `skills/external/caveman` after higher-priority response rules.
- Default evidence policy: read local files/logs/configs before asserting behavior.
- Default change posture: smallest safe diff, no unrelated edits.
- Default verification posture: run fresh local verification before saying work is complete.

## Mandatory Planning

Use `skills/external/planning-with-files` for long-lived or multi-phase work.

Plan file layout:

```text
_plans/YYYY-MM-DD-short-task/
  plan.md
  findings.md
  progress.md
```

Each plan must record:

- objective;
- constraints;
- success gate;
- rollback gate;
- durable findings;
- verification;
- blockers and next gate.

## Mandatory Engineering Skills

Use these project-local skills as hard workflow references:

- `.agents/skills/coding-standards`
- `.agents/skills/tdd-workflow`
- `.agents/skills/security-review`
- `.agents/skills/eval-harness`
- `.agents/skills/verification-loop`
- `.agents/skills/strategic-compact`

## Mandatory Rules

Apply `rules/common/` on every task.
Apply `rules/python/` whenever touching Python, ML, dataset, training, or evaluation code.

## Project-Specific Data Rule

Do not track restored local data or archives in Git by default.
Current ignored large artifacts:

- `RectD20260429.zip`
- `ImageGeneration/Data/`

Before any model-quality claim, validate dataset integrity and confirm the inference path matches degraded-to-clean restoration.
