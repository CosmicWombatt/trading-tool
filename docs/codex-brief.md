# Codex task brief template

Claude copies this template into the session scratchpad for each task, fills it in, and passes it to Codex on stdin. Briefs are not committed.

Write it the way you'd brief a colleague who knows the project. Use plain sentences and no capitals for emphasis. Keep it to one screen. If it won't fit, split the task.

```markdown
# Task: <short name> (<phase/milestone>, <PRD requirement IDs, e.g. FR-D3>)

## Outcome
<One or two sentences on what should be true when this is done, from the owner's or the data's point of view.>

## Context
- Relevant PRD sections: <section numbers or requirement IDs>
- Files to read first: <paths>
- Existing code to reuse: <functions, helpers, patterns>
- Behaviour existing callers rely on: <anything that must not change>

## Scope
- Change: <files or areas you expect to touch>
- Leave alone: <files or areas that are out of bounds>

## Tests (write these first)
<Either the exact test cases with expected values (preferred for data, engine, validation and holdout work), or the behaviours the tests must cover. Name the test file and any fixture.>

## Done means
- <criterion 1>
- <criterion 2>
- These checks pass: `uv run ruff check`, `uv run pyright`, `uv run pytest <paths>`

## When I review, I will check
- <for example: look-ahead test covers the new signal; no network in tests; no new dependencies; outputs deterministic>

## Decisions that come back to me
<Choices Codex must not make on its own. Everything else: make reasonable, reversible assumptions and list them.>
```

## Review round

When the review finds problems, send them back to the same Codex session rather than starting a new one. Number each finding and say what "fixed" looks like. Don't paste the brief again; the session still has it.
