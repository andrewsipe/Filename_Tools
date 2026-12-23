# Product refinement notes — Filename_Tools

Captured during the 2026-08-21 declutter pass. Use for a later product/release pass. **Not** user-facing docs.

## What was archived (declutter)

| Archived path | Was | Why archived |
|---------------|-----|--------------|
| `_misc/_archive/Filename_Tools/FNT_RegularInserter.py` | Width-focused “insert Regular” tool | Overlapped by `FNT_RegularInserterEnhanced.py`; nothing else imports the base file |

No other base/`*Enhanced*` pairs exist in this package. Other scripts are single-purpose CLIs (keep for now).

## Active tree (after declutter)

| Script | Role |
|--------|------|
| `pipeline.py` | Runs `normalize`, `regular` and `reorder` in a row, one rename per file |
| `FNT_Normalizer.py` | Spelling and capitals of words (took over `capitalize`) |
| `FNT_NumberWordConverter.py` | Number words ↔ digits |
| `FNT_WordDeduplicator.py` | Duplicate word removal |
| `FNT_RegularInserterEnhanced.py` | Insert missing Regular (canonical) |
| `reorder.py` | Standard order in one run, and `--before` / `--after` |
| `word_groups.py` | The word groups `reorder` uses, and the `groups` command |

`pipeline.py` calls the functions of the three commands. It has no naming rules of its own.

## Behavior to revisit — RegularInserter base vs Enhanced

Enhanced is **not** a strict behavioral superset. Declutter chose Enhanced as the daily driver; product pass should merge or document both models.

### Base (archived) — width-only Regular

- **Scope:** Insert `Regular` after a **leading width** when no weight follows (e.g. `…-Condensed` → `…-CondensedRegular`, `…-CondensedItalic` → `…-CondensedRegularItalic`).
- **Does not** turn bare `Family.otf` into `Family-Regular.otf`.
- **Width dictionary:** `BASE_WIDTH_TERMS` including **Compact**, **Tight**, plus generated `Semi|Extra|Ultra|Super` + base, plus `X`…`XXXXXXX` + base.
- **Slope list:** broader (`Slanted`, `Inclined`, `Backslant*`, `Retalic`, `Smallcaps`, …).
- **CLI:** `--add-slope`, `--add-width`, `--conflict` (no `--add-weight` / `--show-reason`).

### Enhanced (active) — conservative + bare Regular

- **Scope:** Also inserts Regular for **empty style** (`Font.otf` → `Font-Regular.otf`) and width/width+slope cases; skips “ambiguous” optical-ish names (Display / Text / Poster called out in docstring).
- **Width dictionary:** small fixed set (`Condensed`, `Compressed`, `Narrow`, `Extended`, `Expanded`, `Expand`, `Wide`). Comment says modifiers are “handled automatically,” but matching is **prefix against that fixed set** — e.g. **`SemiCondensed` is not recognized as a width** the way the base generator would.
- **Missing vs base widths:** Compact, Tight; full Semi/Extra/Ultra/Super and X-prefix matrices.
- **Weight detection:** substring match on core weights (so `SemiBold` skips via `Bold`).
- **CLI extras:** `--add-weight`, `--show-reason`.

### Product decisions later

1. One Regular-inserter with base’s width matrix **or** Enhanced’s minimal list + bare-family behavior.
2. Whether Compact/Tight / Semi\* widths matter enough to port into Enhanced.
3. Rename drop `Enhanced`; wire console script; align README (still mentioned base name historically).

## Safe non-archive notes

- No metrics-checkpoint junk found in this folder.
- `raw_github_urls.txt` is PushCore noise (same as other packages). (File removed and gitignored 2026-11-20.)

## Packaging pass (2026-11-20)

- Package `filenametools/` with a thin dispatcher (`filenametools <target>`); scripts unchanged inside it. Targets are a mechanical kebab-case of the script names; revisit when the tools are regrouped.
- Used most: `normalize`, `reorder-widths`, `reorder-slopes`, `capitalize-after-hyphen`. Some scripts were bespoke one-offs.
- Fixed 2026-11-20 (0.2.1): `corpus` divided by zero when no terms were discovered. Open: the two RegularInserter versions still overlap.

## Regrouping pass (2026-11-22)

- `filenametools -h` and the README now group the 17 targets by job, in the order a run usually goes: look first (`check`, `patterns`, `corpus`), the one-go `cleaner`, fix the words, fix hyphens and add Regular, put the terms in order. Names are unchanged, so nothing that calls them breaks.
- `patterns` and `corpus` read their arguments by hand, so `-h` used to run them on a path called `-h`. The dispatcher now answers `-h` for both. `patterns` reads a *text file of filenames*, not fonts; `corpus` reads fonts.

## One reorder command (2026-12-23)

- The four `FNT_Reorder*` scripts (3,377 lines) became `reorder.py` and `word_groups.py`. The grammar is the owner's: WHAT, `--before` or `--after`, WHERE, with groups as ordinary arguments on both sides instead of subcommands.
- Each word belongs to one group, and the longest match wins, so `UltraCondensed` is a width and not the weight Ultra.
- A named word goes right beside WHERE. A group moves only when it's on the wrong side of something that is in the name.
- Edited groups reach `reorder` only. A word that is right everywhere goes into FontCore.
- Not built: groups of your own (`effects: Outline,Shadow`), and moving numbers.

## Fewer word commands (2026-12-23)

- `capitalize` is part of `normalize`. `compound`, `abbreviations`, `styles` and `hyphenation` are gone: the owner found that their word lists caused more problems than they solved, and tests on library names agreed.
- `normalize` has no list of abbreviations on purpose. It joins real weights only (Semi, Demi, Extra or Ultra with Bold, Black, Light, Thin, Hairline or Heavy).
- `dedupe-words` is for batches where a site repeats long pieces in every name. It is not an everyday command, and it works on variable fonts too.
- `pipeline` replaced `cleaner`, which had its own copies of the steps and picked its lightest level for all 1,595 intake families. `pipeline` has no levels and no switches on purpose: to do one step, run that command. It repeats the three steps until nothing changes, because one step can make work for another.
- `patterns` and `corpus` (1,357 lines) are gone. They were research reports on which words filenames use and in what order, and FontCore's word lists and `reorder` now hold those answers. If a new batch needs it, a "words I don't recognize" list in `check` would serve better.
