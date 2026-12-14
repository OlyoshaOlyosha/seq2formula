# Contributing

Thanks for helping. This is a small local Rust + vanilla-JS project, so the process is short.

## Setup

```bash
cargo build --release
run.bat   # or ./run.sh / cargo run --release -p server
```

The dashboard (`static/`) is served by the same axum server; there is no frontend build step.

## Before opening a PR

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

- Keep the change small and focused: one logical change per PR.
- Code, comments and commit messages in English; commits follow Conventional Commits (`fix:`, `feat:`, `docs:` ...).
- A fixed bug gets a regression test when it can be reproduced in one.
- UI changes: check the dashboard in a browser (desktop viewport) before and after.

## Reporting bugs

Use the issue template and include: the sequence you entered (or the puzzle), what you expected, what happened, and the traceback from the terminal or browser console if there is one.

## Conduct

Be respectful and constructive. Harassment or personal attacks are not welcome and will be removed. The full expectations are in [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md).
