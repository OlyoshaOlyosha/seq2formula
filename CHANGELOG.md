# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com); versions follow semver.

## v2.6.0 - 2026-12-20

### Added
- A two-thumb "Formula size" slider in the search controls (the extremes mean no bound) sets the minimum and maximum formula size for the next run.
- Hovering a curve gallery row shows the drawing of that entry in a popover.
- Hover popovers show the formula too: the best formula above the values chart in the results tables, x(t)/y(t) under the drawing preview.
- The curves tab presets are thumbnail cards (each shape drawn small), and the right column previews the current drawing with its stroke/point count before a run.

### Changed
- The formula size bounds also apply to a run in flight, and a paused run picks them up on resume; the two-thumb slider sets them from either side.
- Russian nouns decline by count ("1 поколение", "2 поколения", "5 поколений"): translations can carry inline plural forms, and the generation/stroke counters use them.
- The curve presets and the curve operations fold like the search ones, and the drawing hint moved into a `?` tooltip next to the Drawing title.
- The neuro page's chart cards show a no-data hint instead of empty axes until a run starts, and the token bars are compact (the top token highlighted).
- The Settings tab is tidied: the page title is larger than the section titles, the autopilot field sits in its grid, and the Server section has its own spacing with a plain restart button (no redundant "Running server" label).
- English strings that bypassed the translation map now go through it (results-tab captions, empty-state rows, tier label "Open", chart notes, the drawing preview label); `scripts/check_i18n.mjs` reports the remaining untranslated UI strings.
- Every results table folds on its own header (Library, Shapes, My sequences, Curiosities, Near-hit gallery) instead of one button collapsing them all, and each block is visually separated.
- The neuro page is fully translated in Russian now (status badge, seed hint, puzzle names, best-answer meta, buttons), its speed slider follows the server's configured speed up to the real cap, and Run/Pause share one primary button like the search tab; the terms field spans the card width.
- The "Export" button of the saved curve drawings sits in the gallery header next to its caption instead of alone in the drawing-tools row.
- The min/max formula size fields moved out of the Settings tab into that slider.
- The dashboard starts with something selected: the simplest library puzzle on the search tab, the first puzzle on /neuro, the first preset drawn on the curves tab.
- The card area flows in two columns, so a folded card lets its neighbours move up; a card folds by clicking its title as well as the chevron.
- The neuro page uses the dashboard shell: the same header and section tabs (it is a tab now, not a separate layout), and tabs are deep-linkable (`/#results` and friends).
- The reference-formula and target-formula fields share a row instead of stretching across it.
- Chip toggles apply immediately, even mid-run, instead of on the next Continue; the speed and formula-size sliders sit in the visible controls row, and More keeps only the seed and the resume checkbox.
- Chart, terms and log cards fold to their title with a chevron, and the choice is remembered per tab.
- The operations panel is left-aligned (group names before their chips), its header is full-size text, and the folded summary reads "Active: <chips>" instead of a bare symbol list.

### Fixed
- A collapsed operations panel stays visible as one header line with the active chips, so it can always be expanded again; the statistics tooltips no longer widen the page, and the page declares no favicon request.
- The curve preview popover was invisible on the Results tab because it lived inside the hidden curves pane; it now sits at body level.
- Saved shapes group under their preset again: old entries store the Russian preset name, which is now matched as well.
- A formula blocked by the size bounds no longer disappears from the generation's top list (selection still ignores it).

## v2.5.0 - 2026-12-19

### Added
- A single number in the sequence field searches for a constant formula: the candidate must give that number at several n, so `n` does not match 5 while a constant does; with the pi chip, π solves at the first generation. The terms table shows one column (the value at n = 1 and the worst error, per-point details in the tooltip).
- A "Continue from the best saved result" checkbox: starting a sequence that already has saved history seeds the search with its best saved formula instead of starting from scratch.
- New optional functions and structures, all chips off by default: `atan`, `asin`, `acos`, `exp`, a `Σ` sum over k = 1..n, and a `≈` round-constants mode that charges for long decimals. The operator chips are regrouped into Basic, Functions, Constants and Search options.

### Changed
- The server's default speed comes from the settings (start speed) instead of a hardcoded 100; the built-in default is the 1000 cap.
- The terms table reads Target / Result / Error, and every chart label and legend goes through the interface language instead of staying English. The fitness line, the near-hit gallery caption and the difficulty titles are translated too.
- The live fitness, error and diversity charts keep their full history, with y ranges that only widen during a run, so the curves stop jumping when the maximum changes.
- The Run / Pause / Resume / Keep searching actions are one primary button that follows the run state; Stop is final (the server refuses to continue a run the user stopped).

### Fixed
- The formula copy badge no longer claims "copied" when the clipboard refused the write; it reports the failure instead.
- A very long run could overflow a worker thread's stack: a lineage chain grows by one link per generation and was dropped recursively. The chain is now unlinked iteratively.

## v2.4.0 - 2026-12-17

### Added
- Functional mode: type a target formula (e.g. `sin(n)`) and the search fits an alternative representation of it on `n = -3..3`, with the target's own operators and functions disabled. The dashboard has a target field, and the target curve is plotted against each candidate.
- A conjugate-pair chip (`^cp`, `(a±b)ⁿ`) that builds Binet-style formulas: a conjugate pair of powers, optionally divided by their difference. With it, the Pell, Lucas and Fibonacci puzzles solve.
- Curve seeds fitted to the drawing: a spiral and a star, both opt-in and enabled in the server. All eight presets solve at their previous rate or better; Spiral and Star now solve.

### Changed
- The neuro engine learns at a higher rate (0.1 instead of 0.02): T3+T4 go from 88 to 125 of 270 puzzles solved (9 seeds), every tier improves.

## v2.3.0 - 2026-12-16

### Added
- A "Start speed" setting; the Max speed slider bound now matches the 1000 cap.
- The `ceil` operator next to `floor` (chip, KaTeX, neuro vocabulary).
- A search summary in the log when a run solves: how many formulas were checked, and a hint that "Keep searching" explores further.
- The best formula's lineage is rendered with KaTeX; entries saved before the AST was stored render from their text.

### Changed
- The recurrence terminal is shown as `a(n−1)` (KaTeX `a_{n-1}`) instead of the word `prev`; the internal token stays `prev`.
- Changed operator chips apply when continuing a run: the population is repaired to the new grammar before it evolves.
- Operator chips have beginner-friendly tooltips with examples; the floor and ceil chips read `x↓` and `x↑`.
- Clicking a sequence row stops the previous run and switches to that sequence.

### Fixed
- The speed limit was hard-capped at 240 in the request validation even though the UI allowed 1000.
- Server error messages are translated in the UI, and the search log no longer stays in English in Russian.
- `\lfloor` / `\lceil` without a space before a letter argument failed to parse in KaTeX.

## v2.2.0 - 2026-12-16

### Added
- Curve seeds fitted to the drawing: a piecewise-linear fit and a sinusoid, both opt-in and enabled in the server. On the preset benchmark Line, Angle, Circle, Wave, Zigzag and Heart now solve 9/9 (before only Line did, the rest 0-2 of 9); Spiral and Star stay 0/9.
- Results analytics: each solved sequence is attributed to its engine, a per-tier difficulty funnel, the closest near-miss formula for unsolved puzzles, the last five runs in the summary, and GP / Neuro / "GP + Neuro" badges per puzzle.
- Tier and engine filters for the results tables, foldable tables, and a remembered choice across reloads.
- The speed cap is now 1000 generations/s (the engine does about 550).
- Adaptive GP rates: mutation rises and crossover falls while a run stagnates.

### Changed
- The neuro engine can now build `n^n` and `(expr)^n` whenever the power operator is enabled, not only when a function such as sqrt is: the funcs-empty T5 puzzles go from 26/81 to 39/81 solved (9 seeds). The neuro snapshot fixture was re-recorded from this engine, since the Python reference it came from no longer exists.
- The results summary is grouped into Difficulty, Engines and Operators sections; its chips are buttons that work from the keyboard (an engine chip sets the engine filter).

### Fixed
- Starting a run while a generation was in flight could lose the new run.
- A run could be recorded in the history twice when stop landed around a finished step.
- Data files are written atomically and read-modify-writes are serialized; a corrupt file is moved aside instead of being overwritten with an empty one.
- A near miss is no longer saved for an already solved sequence.

### Performance
- Two full-population clones per GP generation removed, and the new population moves out of breeding instead of being cloned: about +10% generations per second.

## v2.1.0 - 2026-12-14

### Added
- Saved-sequence library: name a sequence and keep it ("My sequences" tab), REST `/api/library` with a 200-entry cap.
- Progress timeline: best fitness per generation in each solved history entry, charted in the hover popover.
- Genealogy of the best formula: each child links to its parents, shown as a bounded tree on hover.
- Portfolio of populations: run K populations at once (`portfolio` setting, 1-16) and keep the best.
- Recurrence puzzles: an opt-in `prev` terminal (`prev(1) = 1`), a `prev` chip and a T4 puzzle.
- `(expr)^k` chip: a power's constant side may be a small constant expression.
- Operator usage in the library summary (which operators appear in the best solved formulas).

### Changed
- `sin`/`cos`/`tan` come from the portable `libm` crate (platform-identical values).
- The neuro engine's production RNG is numpy-compatible PCG64.

### Fixed
- Stop (and pause) now work while a generation is running: the button was refused with "no active run" whenever the engine was mid-step, which was almost always the case in curve mode.

## v2.0.0 - 2026-12-12

### Changed
- The engine and the server are rewritten in Rust (axum + tokio): the whole app now builds with `cargo build --release` and runs as one binary. The Python implementation is gone.
- `run.bat` / `run.sh` start the Rust binary; the dashboard, REST API and WebSocket protocol are unchanged, so `static/` needed no rewrite.
- The puzzle library moved to `sequences.json` in the repository root.

### Added
- A Cargo workspace (`crates/engine`, `crates/server`) with strict lints (clippy pedantic, no unwrap/expect/panic), rustfmt config and a Rust CI workflow (fmt, clippy, tests).
- Rust benches next to the parity fixtures: GP ~5.4x, curves ~5.3x, grammar generation ~16.7x faster than the Python implementation; the neuro engine is at parity (~130 gens/s).

### Removed
- Python implementation (`engine/`, `app.py`, `requirements.txt`, `run.py`), the Python test suite and the parity/dump scripts (their outputs stay as Rust fixtures).

## v1.6.0 - 2026-11-19

### Added
- Bilingual dashboard: English is the canonical UI language with a full Russian translation. The language is detected from the browser on first launch and can be switched in Settings → Interface language; a new language is one locale folder + one entry.
- Power tokens (carried over from the v1.5.x line): expression bases and bare `n^n` under a safety rule (a power is only built from a constant base, a constant exponent, or `n` — no runaway `2^99999`) — the hard tier is now solved 13/13 by the neuro engine.

### Changed
- Inline dismissible error notes instead of alert popups.
- Calmer run badges; no emoji in the UI (icons are inline SVG).

### Fixed
- Horizontal overflow on the Curves tab (graphs no longer escape the viewport).

## v1.5.0 - 2026-11-17

### Added
- Evolution replay: a Play button on the sequence search hero steps through every distinct champion formula the run produced, redrawing the hero chart at each step; click again to stop and restore the final champion.
- Curve playback: the best-fit curve animates as if a pen were drawing it (~2.5 s).
- Server-side saved drawings (My shapes): named drawings persist on the server, available from any browser, with one-click JSON export.
- Snap grid (8/12/16/24/32), eraser and stroke smoothing toggles; drawing limits raised to 12 strokes / 600 points.
- Curve curiosities gallery: finished unsolved runs with error between 0.2% and 10% are collected on the Curiosities tab with a click-to-load.
- New optional floor function in the grammar as a piecewise-linear building block.

### Changed
- Memetic refinement in the neuro engine: after each generation the top formulas get local algebraic refinement (constant nudges, operator swaps, wrapper strips); improvements feed back into training. Hard-tier benchmark: 28/39 → 30/39 runs, 10/13 → 11/13 puzzles — n^2+1 now solves on all seeds, with zero per-generation overhead.

## v1.4.0 - 2026-11-14

### Added
- Curve mode: a second engine fits parametric formulas to 2D point sets. Draw a target shape on canvas (8 presets: line, wave, circle, spiral, zigzag, star, heart...) or build multi-stroke drawings like a smiley, and watch the search match it live with full dashboard statistics.
- Neuro engine (stage 2): reinforcement learning as an alternative to genetic search. A small neural policy (numpy only, no ML framework) assembles formulas token by token and trains live per puzzle via Cross-Entropy Method — 8/9 easy puzzles solved in real time.
- `/neuro` training page: reward/error curves, policy entropy, validity, token probability bars, and the best formula rendered with KaTeX. The main page got a Neuro tab.

### Changed
- Curve search tuning (generic mechanics only): trig-heavy seeds, coherent trig blocks, smoothness fitness penalty, memetic constant refinement — first-ever circle solve (err 2.8%), wave solved, spiral improved from ~4-7% to ~3.2%.
- Engine errors no longer kill the background runner silently; every mode streams its own events over the same WebSocket.
- numpy is now the single agreed extra dependency (curve batch fitness, neuro engine).

## v1.3.0 - 2026-10-27

### Added
- Autopilot (batch mode): run through the entire library automatically, respecting filters and sorting.
- Seed input for reproducible runs: leave empty for a random seed or enter an integer to replay the same evolution.
- Solve notifications: quiet chime and tab-title flash; volume and toggles in Settings.
- JSON export of run history.
- 4 new sequences (Lucas, Fermat, Cullen, Woodall numbers); all sequences capped at 10 terms to prevent overfitting.
- Math verification script that parses reference formulas and automatically expands short sequences.

### Changed
- Dashboard tools: hotkeys (Space, arrows, Esc), clickable table sorting, text filters, status filter (All/Unsolved/Solved/Easy/Hard).
- Unsolved progress is saved on pause/stop and shown immediately in the results table.

### Fixed
- Simplifier rewrote `7 - n` as `-n + 7`, causing a size increase that stalled the shrink phase.

## v1.2.0 - 2026-10-27

### Added
- Custom reference formulas: input your own formula to compare against the search; tabbed layout (Library, My Sequences) and copy-to-clipboard.
- Library statistics summary: overall progress, per-tier completion rates, average generations, top-5 personal records.
- "Keep Searching" button: after a solve, keep running to look for a shorter formula.
- Champion records: attempts and best generation count tracked per puzzle.

### Changed
- Diversity mechanics: fitness sharing against clones, weighted parsimony, anti-stagnation shocks.
- Algebraic simplification (x + x becomes 2x, x * x becomes x^2) for cleaner results.
- Color-coded controls, target sequence plotted side-by-side, speed limit raised to 100 gen/s.
- History saves the exact engine settings of every run, viewable in a tooltip.
- Unsolved runs save their best approximation on pause/stop.

### Fixed
- Speed control overshooting the slider limit due to an OS-level timing issue.
- A correct but longer formula could be ignored when a shorter slightly-wrong one scored better fitness.
- Restarting a puzzle reset the dropdown to "own sequence".
- Tooltip clipping in the dashboard, event-feed text wrapping, port conflicts on server start.

## v1.1.0 - 2026-10-27

### Added
- Grammar v2: square/cube roots, factorials, trigonometry, logarithms, modulo, constants pi and e; the operator picker is split into Basic and Advanced groups.
- 19 new puzzles (library now 41 sequences) with a new T5 tier that requires the advanced operations.
- Settings tab: population size, max generations, mutation rates, speed limits; saved locally between runs.
- Formula plots: a mini-chart of formula vs target on the dashboard, hoverable previews in the history and curiosities tables.
- Rich math rendering of formulas via KaTeX in the event feed and solved notifications.

### Changed
- Roughly 3x faster generations (up to 90-150 gen/s) after rewriting the core evaluation; default speed raised to 30 gen/s.
- Anti-stagnation shocks: fresh random formulas are injected after 60 stagnant generations to keep diversity high.
- Search defaults tuned by automated parameter sweeps over the whole library.
- Clearer per-term accuracy table with plain-language labels.
- "New best" feed messages fire only on real improvements, not on every minor update.

### Fixed
- Chart scaling is no longer stretched by far-out candidates (out-of-window points are hidden).
- Off-by-one in generation counting (a 10,000-generation run now ends on generation 10000).
- The engine could occasionally breed forbidden `n^n` structures.

## v1.0.0 - 2026-10-25

### Added
- Genetic programming engine that finds closed-form formulas behind number sequences using evolution.
- Live dashboard: fitness/error charts, population diversity, per-term accuracy tables.
- Operator picker: choose which operations (addition, subtraction, multiplication, division, power) the engine may use.
- Leaderboard and event feed: live top-5 of the best formulas plus a chronological feed of records, exact hits and formula shrinking.
- Puzzle library: 18 sequences in 3 difficulty tiers.

### Changed
- UI polish: hover tooltips on all metrics, readable chart axis labels, aligned input fields, visually distinct operator selection.

