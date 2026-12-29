# Filename Tools

**Version 0.11.4** · [Docs](https://andrewsipe.github.io/Filename_Tools/)

A font collection gathered from many sources ends up with filenames in every style: `Probe Semi Bold Italic.otf`, `Probe-BdIt.otf`, `Probe_ItalicCondensed.ttf`. That makes a folder hard to scan, and the other font tools build names from these filenames.

`filenametools` cleans them up into one pattern, `Family-WidthWeightSlope`: it fixes the spelling and capitals of words, puts them in a consistent order and adds a missing `Regular`.

## What it does

- **Finds the problems first.** `check` lists filenames that need a look, without renaming anything.
- **Cleans up in one go.** `pipeline` runs `normalize`, `regular` and `reorder` in a row and renames each file once.
- **Fixes one thing at a time** when you'd rather: turn `Semi Bold` into `Semibold`, `One` into `1`, remove repeated words.
- **Puts words in order**, so widths, weights and slopes always sit in the same place.
- **Leaves variable fonts alone.** Their filenames follow their own form, which [FileRenamer](https://github.com/andrewsipe/FileRenamer) sets.

## Install

You need [uv](https://docs.astral.sh/uv/), a small tool that installs Python command-line apps:

```bash
uv tool install "git+https://github.com/andrewsipe/Filename_Tools.git"
```

To update later, run `uv tool upgrade filenametools`.

## Try it safely

Every command except `check` and `groups` renames files, with no backup. Work on a copy and preview with `-n`:

```bash
filenametools check -r fonts/           # what needs a look; renames nothing
filenametools pipeline -n -r fonts/     # preview the clean-up
filenametools pipeline -r fonts/        # preview, ask, then rename
```

A good order: `check`, then `pipeline`. Or run its steps one by one: `normalize`, `regular`, `reorder`.

## Part of a set of font tools

Filename_Tools is one of a few small tools for collecting and cleaning up fonts. Each does one job, and they're meant to run in this order:

| Tool | What it does |
|---|---|
| [FontCatalyst](https://github.com/andrewsipe/FontCatalyst) | Turns web fonts (WOFF, WOFF2) back into fonts you can install |
| **Filename_Tools** | Tidies filenames into one pattern |
| [FileRenamer](https://github.com/andrewsipe/FileRenamer) | Renames font files from the names inside them, and sets aside duplicates |
| [FontNameID](https://github.com/andrewsipe/FontNameID) | Fixes the names inside the fonts |
| [FontFixer](https://github.com/andrewsipe/FontFixer) | Fixes italic, bold and other technical settings |
| [Ebrium](https://github.com/andrewsipe/Ebrium) | Evens out line spacing across a family |

The [run order](https://andrewsipe.github.io/FontCore/run-order.html) page explains why. For variable fonts, [VarFontStudio](https://github.com/andrewsipe/VarFontStudio) is a Mac app for the step after these: planning instances and their names.

## Reference

`filenametools <command> -h` lists each command's options. Most take `-r` (include subfolders), `-n` (preview) and `-v` (more detail).

| Command | What it does |
|---|---|
| `check` | Lists filenames that need a look: no hyphen, extra hyphens, stray spaces, cut-short words like `Cond` or `Bd`, copy marks like `~001`, a filename that disagrees with the font's names |
| `pipeline` | Runs `normalize`, `regular` and `reorder` in one go: `Probe-italic Condensed` → `Probe-CondensedRegularItalic` |
| `normalize` | Fixes the spelling and capitals of words: `Semi Bold` → `Semibold`, `bold` → `Bold`. `-F Condensed` also sets a word apart: `boldcondensed` → `BoldCondensed` |
| `numbers` | Number words to digits (`One` → `1`; needs `word2number`) |
| `dedupe-words` | Removes repeated words, for batches where every name repeats them: `ProbeCondensed-ProbeCondensedItalic` → `ProbeCondensed-Italic` |
| `regular` | Adds a missing `Regular` |
| `reorder` | Puts widths, slopes and optical sizes in place, or moves the words you name |
| `groups` | Shows and changes the word lists that `reorder` and `pipeline` use |

### Moving words with `reorder`

On its own, `reorder` writes the standard order, `Family[Optical]-[Width][the rest][Slope]`. An optical size is a word like `Display` or `Text`, for the size a font is drawn for.

A width can also stand in the family name. One at the end moves: `ProbeCondensed-Light` → `Probe-CondensedLight`. One in the middle moves only when the run also has the family without it, or in another width: `ProbeWideSoft-Bold` → `ProbeSoft-WideBold` when there is a `ProbeSoft`. Otherwise it may be part of the name, so it stays and the summary says so. Run whole families together.

```bash
filenametools reorder -n -r fonts/                       # preview the standard order
filenametools reorder widths fonts/                      # only the widths
filenametools reorder Alt --after weights fonts/         # Probe-AltBold  → Probe-BoldAlt
filenametools reorder Large --before hyphen fonts/       # Probe-LargeBold → ProbeLarge-Bold
filenametools reorder weights:Fett --after widths fonts/ # Probe-FettWide → Probe-WideFett
```

The first part moves, and the part after `--before` or `--after` stays where it is. Each can be a group (`weights`, `widths`, `slopes`, `optical`), your own words, or both. A word you name goes right beside the other part. A whole group moves only when it's on the wrong side.

`filenametools groups weights` shows the words in a group. Add one with `filenametools groups weights --add Slim`.

The older names `reorder-widths`, `reorder-slopes`, `reorder-optical`, `capitalize` and `capitalize-after-hyphen` still work. The [docs site](https://andrewsipe.github.io/Filename_Tools/) has more.

## Development

```bash
uv venv && uv pip install -e ".[test]" && pytest
```

The shared code in `FontCore/` is copied in from [FontCore](https://github.com/andrewsipe/FontCore); change it there, not here. Product notes are in `PRODUCT_REFINEMENT_NOTES.md`, and changes in the [changelog](CHANGELOG.md).
