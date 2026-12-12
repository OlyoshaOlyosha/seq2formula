# Contributing

Thanks for helping. This is a small local FastAPI + vanilla-JS project, so the process is short.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\pip install -r requirements.txt
# Mac/Linux: pip install -r requirements.txt
run.bat   # or ./run.sh / python app.py
```

The dashboard is served by the same FastAPI server; there is no build step.

## Before opening a PR

```bash
ruff check .   # must pass with zero errors
pytest         # all tests green
```

- Keep the change small and focused: one logical change per PR.
- Code, comments and commit messages in English; commits follow Conventional Commits (`fix:`, `feat:`, `docs:` ...).
- A fixed bug gets a regression test when it can be reproduced in one.
- UI changes: check the dashboard in a browser (desktop viewport) before and after.

## Reporting bugs

Use the issue template and include: the sequence you entered (or the puzzle), what you expected, what happened, and the traceback from the terminal or browser console if there is one.

## Conduct

Be respectful and constructive. Harassment or personal attacks are not welcome and will be removed.
