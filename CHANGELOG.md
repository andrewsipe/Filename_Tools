# Changelog

## [Unreleased]

## [0.11.4] - 2026-12-29

FontCore 0.28.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- `check` flags two-letter short forms such as `Bd`, `Lt` and `Cn`, and shows what they may stand for.
- `check` flags a copy number such as `~001`, and copy marks such as `copy 2` and `Copy2`.

### Fixed
- `normalize`, `regular` and `pipeline` leave a copy mark as it is, at the end. Before, `Probe-Bold copy 2` became `Probe-BoldCopy2`, which hid the mark, and `Probe~001` became `Probe~001-Regular` instead of `Probe-Regular~001`.

## [0.11.3] - 2026-12-28

FontCore 0.28.0 vendored (see `FontCore/VENDOR.md`).

### Fixed
- `check` now flags a variable font whose name says so twice, such as `ProbeVF-Variable` or `ProbeVariable-WidthVariable`, and suggests `Probe-Variable` or `Probe-WidthVariable`. `fontrenamer --variable-only` makes the change.

## [0.11.2] - 2026-12-28

FontCore 0.28.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- Each rename is one line: the old and new name stand beside the label. In a narrow window the new name goes right under the old one.
- The question before renaming says how many fonts once, not twice.

## [0.11.1] - 2026-12-28

FontCore 0.26.0 vendored (see `FontCore/VENDOR.md`).

### Fixed
- `reorder` and `pipeline` now move a width that stands in the middle of the family name: `ProbeExtendedInktrapSoft-Bold` becomes `ProbeInktrapSoft-ExtendedBold`. Before, only a width at the end of the family moved, and the others were skipped without a word. The width moves when the run also has the family without it, or in another width. Otherwise it may be part of the name, as in `ProbeWideRule`, so the font is left alone and the summary says why.

## [0.11.0] - 2026-12-23

`pipeline` replaces `cleaner`, and there are fewer commands: 8 instead of 15.

### Added
- `pipeline` runs `normalize`, `regular` and `reorder` in a row and renames each file once. The summary says how many names each step changed. It uses your own word lists from `groups`.

### Changed
- `capitalize` is now part of `normalize`, with its options `-F` and `-t`. The old names still work and run `normalize`. It shows a preview and asks before it renames, unless you add `--no-preview`.
- `normalize` starts every word in the style with a capital, and every word in a family name that has no capitals at all. A family's own capitals stay (`probeSans`), and so does a letter after a digit (`18ptBold`).
- `normalize` keeps underscores. A vendor prefix such as `AB_Probe` is part of the family name.
- `normalize` keeps the spaces in a name with no hyphen, because they are all that shows where the family ends. `check` flags these names.
- `normalize` no longer adds `Regular` after `Pro` or `Std`. That is the job of `regular`.
- `dedupe-words` works on variable fonts, and removes a repeated start: `Probe-Variable-Variable` becomes `Probe-Variable`, and `ProbeCondensed-ProbeCondensedItalic` becomes `ProbeCondensed-Italic`. It leaves a name alone when that would remove the whole style.

### Fixed
- `regular` no longer adds a second weight to a name with several hyphens. `Probe-Light-Italic` became `Probe-Light-RegularItalic`. It also leaves a name such as `Probe Italic` alone, where it used to write `Probe Italic-Regular`. Any other name with spaces and no hyphen stays as it is too.
- `regular` knows compound widths. `Probe-ExtraCondensed` becomes `Probe-ExtraCondensedRegular`.
- `numbers` no longer reads Point as zero. `Probe-12Point` became `Probe-120`.
- `normalize` joins only real weights. `ExtraTall` became `Extratall`, and `NeutralItalic` became `Neutralitalic`.
- `normalize` keeps the only hyphen in a name. `Extra-Black` became `Extrablack`. It also leaves `TypeFaces` alone, where it used to leave a stray `s`.
- `dedupe-words` compares whole pieces. `X37_X51` became `X37_51`.

### Removed
- `cleaner`. Use `pipeline`. A plain `cleaner` run nearly always picked its lightest workflow, so `pipeline` changes many more names. Preview it first. It does not expand abbreviations, and `check` lists the cut-short ones.
- `compound`, `abbreviations`, `styles` and `hyphenation`. `normalize` does the useful part of `compound`, and `reorder` moves a width out of the family name.
- `patterns` and `corpus`. They reported which words the filenames use and in what order. `check` lists the names that need a look.
- The options `-e` and `-w` of `capitalize`. Use `-F` with the width instead of `-w`.

## [0.10.0] - 2026-12-23

`reorder` is one command now. It replaces `reorder widths`, `slopes`, `optical` and `replace`, which were four separate tools.

### Added
- `reorder fonts/` puts everything in the standard order in one run: `Family[Optical]-[Width][the rest][Slope]`. `reorder widths`, `reorder slopes` and `reorder optical` still do one part, and so do the older names such as `reorder-widths`.
- `reorder WHAT --before WHERE` and `--after WHERE` move words next to others. `reorder Alt --after weights` turns `Probe-AltBold` into `Probe-BoldAlt`. WHAT and WHERE can be a group (`weights`, `widths`, `slopes`, `optical`), your own words, or both (`weights:Slim,Fett`). WHERE can also be `hyphen`.
- `groups` shows the words in each group, and `--add`, `--remove` and `--reset` change them. Your changes are saved for `reorder` only, and its preview says when it uses them.

### Changed
- A slope word in the family name stays there. Before, `ProbeCursive-Light` became `Probe-LightCursive`.
- A width leaves the family name only when it's the last word there and the style has no width of its own. Before, it was taken from anywhere in the name.
- A number or a short code in front of a width stays in front, as in `57Condensed` or `LNarrow`.
- Big, Fine, Head, Large, Small and Tall move only when you name them, as in `reorder Large --before hyphen`.
- `Alt` and `Smallcaps` no longer move to the end on their own. Use `reorder Alt,Smallcaps --before slopes`.
- A name with no hyphen or more than one is left alone and counted. So is a name such as `Probe-Text`, which would lose its whole style.
- If a path doesn't exist, `reorder` stops before it renames anything.
- `cleaner` uses the same code, so the same rules apply to its width and optical-size steps.

### Fixed
- Only whole words move. Before, `Probe-TextureBold` became `ProbeText-ureBold`, and `Smallcaps` could be cut into `Small` and `caps`.
- A number stays with the word you move: `Alt4` is no longer split into `4` and `Alt`.
- A copy mark such as `~1` or ` (1)` stays at the end.

- `cleaner` no longer guesses what a short piece of a name means. With `--workflow heavy`, `aggressive` or `balanced`, `Probe-R250` could become `Probe-Roman250` on one run and `Probe-Round250` on the next, and `Post-Bold` became `Poster-Bold`. It now expands only the abbreviations that the `abbreviations` command knows, and never in the family name. It also expands joined ones now, so `Probe-BdIt` becomes `Probe-BoldItalic`. A run without `--workflow` never did this step and is unchanged.

### Removed
- `reorder replace`. Use `reorder WORD --after hyphen`.
- The options `-ma` and `-mb` (use `--before` and `--after`), `--add-width`, `--add-slope` and `--add-optical` (use `groups`, or name the words), `-F` on `reorder`, and `--move-ahead-number`, `--move-behind-number`, `--do-not-move` and `--leading-zero`.

## [0.9.0] - 2026-12-22

### Changed
- `capitalize-after-hyphen` is now `capitalize`. The old name still works. `-F WORD` now sets the word apart: it capitalizes the word itself as well as the letter after it, so `-F Condensed` turns `boldcondensed` into `BoldCondensed`. Before, only the letter after it changed.

### Fixed
- Every command now renames font files only. Eight commands used to rename any file in the folder, so a photo or a PDF next to your fonts could get a new name.
- A change of capitals alone (`Probe-bold` to `Probe-Bold`) no longer goes through a copy number. On a Mac the new name looked taken, so the file became `Probe-Bold (1).otf` until a clean-up pass fixed it.
- `cleaner` and `capitalize-after-hyphen` leave a name with no hyphen as it is. It used to remove the spaces, so `Probe Semi Bold Italic.otf` became `ProbeSemiBoldItalic.otf` and the break between family and style was lost. `check` flags these names instead.
- `corpus` prints its report on screen. It used to write a file into your font folder, though it says it changes nothing.
- WOFF2 fonts open on a normal install: the fonttools dependency now includes its WOFF support (brotli). Before, a WOFF2 font failed with a message asking you to install brotli.

### Removed
- `--conflict overwrite`. It renamed over the other font, so that font was gone. `skip` and `unique` (the default) remain. `cleaner`'s `--conflict` is gone too: it was never read.
- The clean-up pass that removed copy numbers like ` (1)` after a run, with `--cleanup` and `--no-cleanup`. With capitals fixed it has nothing left to do, and it also renamed files the run never made, such as your own `Invoice (1).pdf`.
- `compound --var` and `styles --var`, which rewrote the names inside variable fonts. Filename_Tools changes filenames only. Use FontNameID for the names inside fonts.

## [0.8.4] - 2026-11-30

FontCore 0.22.2 vendored (see `FontCore/VENDOR.md`): filenames are read with a period as a word break, and a width or optical-size word is split off only where a new word starts.

### Fixed
- `check` described variable filenames with an older form. It now names the current one, `Family{OpticalSize}{Width}{Weight}-{Extras}Variable{Slope}`, says a fixed weight belongs in the family (`ProbeBlack-Variable`), and points to `fontrenamer --variable-only`.

### Changed
- A docs site: commands grouped by job, and why variable filenames are left alone.

## [0.8.3] - 2026-11-26

FontCore 0.11.6 vendored (see `FontCore/VENDOR.md`).

### Fixed
- FontCore 0.11.6: `check` treats a copy marker on a variable filename as a copy suffix, not a design variant, and suggests the name without it.

## [0.8.2] - 2026-11-26

FontCore 0.11.2 vendored: a locked weight word is written only when the filename states it. The name table and `usWeightClass` are no longer read for a weight, and there is no `Weight` placeholder (`Probe-Variable` becomes `Probe-CustomVariableUpright`). A locked `Regular` the filename states is still written.

## [0.8.1] - 2026-11-26

FontCore 0.11.1 vendored: a locked `Regular` is written as a weight word (`ProbeRegular-WidthVariable` is not `Probe-WidthVariable`); `Normal` and `Roman` are not read as weights, and ID2 saying Regular is not evidence of one.

## [0.8.0] - 2026-11-26

FontCore 0.11.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- `check` follows the third variable form: `Probe-WidthVariableItalic`, `ProbeLight-WidthVariable`, `ProbeWeight-CustomVariableUpright` and `ProbeAlt-Variable` are house form; `Probe-VariableWidth`, `Probe-VariableBlack` and `Probe-VariableAlt` are flagged with the new name.

## [0.7.2] - 2026-11-26

FontCore 0.10.2 vendored: a locked `Regular` weight word is kept (`Probe-VariableRegular` is no longer mistaken for a free weight), and is dropped only when the font has a free weight axis.

## [0.7.1] - 2026-11-26

FontCore 0.10.1 vendored: a design-variant word after Variable (Alt, Cut, Swash) moves into the family part (`Probe-VariableAlt` becomes `ProbeAlt-Variable`); Rotalic, Tiltalic and Corsiva are read as slope words.

## [0.7.0] - 2026-11-26

FontCore 0.10.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- `check` follows the refined variable rule: `Probe-VariableUpright`, `-VariableWidthItalic`, `-VariableCustom` and `{Family}Collection-Variable` are house form; the old `Slope`, axis-count and Roman forms are flagged with the new name.

## [0.6.0] - 2026-11-25

FontCore 0.9.1 vendored (`core_variable_filename_parser` added; see `FontCore/VENDOR.md`).

### Changed
- Every renaming command and `cleaner` now leave variable-font filenames alone. They moved a locked width behind the hyphen (`ProbeDisplayCondensed-Variable` became `ProbeDisplay-Condensed-Variable`), which undid the variable form. Variable names are set by `fontrenamer`, which reads the axes from the font.
- `check` judges a variable name by the variable house form `{Family}{Optical}{Width}-Variable{Axes}{Weight}{Slope}`: it flags the old forms (`Probe-CondensedVariable`, `Probe-VariableRegular`, `Probe-VF`, `Probe-Var`) with the suggested name, and a weight before Variable.

### Fixed
- `compound` spelled the Slanted marker `VaraibleSlanted`.

## [0.5.0] - 2026-11-25

FontCore 0.8.2 vendored (see `FontCore/VENDOR.md`).

### Changed
- Every renaming command ends with one sentence ("Updated 3, unchanged 1, no problems."; "Would update ..." in a preview), and the chip turns to a warning when a file had a problem. `cleaner` now uses it too, in place of its own five-line summary.
- Files that failed are no longer counted as unchanged.

## [0.4.1] - 2026-11-25

FontCore 0.7.0 vendored (see `FontCore/VENDOR.md`).

### Changed
- File collection follows one set of rules: macOS junk (`._*`, `__MACOSX`) and hidden files and folders are skipped, each real file is listed once (a symlink and its target are one file), and a path that does not exist gets a warning. Binary formats are the default; this tool asks for TTX where it handles it. The commands still include `.ttx` filenames.

## [0.4.0] - 2026-11-22

FontCore 0.6.0 vendored (see `FontCore/VENDOR.md`).

**Behavior change:** `compound` writes the house form (Semibold, SemiCondensed, XXCondensed); `reorder` is one command for the four reorder commands (old names still work).

### Changed
- Install and update instructions use `uv tool install` / `uv tool upgrade` (pipx is no longer mentioned).
- `filenametools reorder widths|slopes|optical|replace` is one command for the four reorder commands. The old names (`reorder-widths`, ...) still work and run the same code.
- `compound` writes the house form: `Semi Bold` and `SemiBold` become `Semibold`, `Semi Condensed` becomes `SemiCondensed`, `XX Condensed` becomes `XXCondensed` (before, an X run came out as `Xx`), `Semi Mono` becomes `SemiMono`, `Small Caps` becomes `Smallcaps`. The family part is left alone. Its description no longer says `SemiBold -> Semi Bold`.
- Help in plain words for every command (`include subfolders`, `preview only; change nothing`, `skip the preview and start right away`, ...), with a help line for each `cleaner --no-*` flag and for the cleanup flags.
- `filenametools -h` and the README group the commands by job, in the order a run usually goes (look first, clean up in one go, fix the words, fix hyphens and add Regular, put the terms in order), with a suggested order and a note that everything outside the first group renames files. Command names are unchanged. A few descriptions are in plainer words.

### Fixed
- `filenametools patterns -h` and `filenametools corpus -h` ran the analysis on a path called `-h`. They now print their usage.

## [0.3.0] - 2026-11-21

FontCore 0.4.0 vendored (see `FontCore/VENDOR.md`).

### Added
- `filenametools check`: lists filenames that need a look and changes nothing. Findings: `no-hyphen`, `extra-hyphens`, `spaces`, `weight-in-family`, `cut-short` (suggests the full word from the font's own name records, or marks a dictionary guess as possible), `lowercase-style`, `copy-suffix`, `name-mismatch` (filename style vs the font's name records) and `name-records-odd` (the records hold no style word). On a 1,539-font library sample only 3 fonts are flagged; on a 2,532-font intake copy, 231.

### Changed
- One vocabulary: the slope, width, hyphenation and optical-size lists in the reorder, hyphenation and style-expander commands now come from FontCore, so a word added there reaches every command. `reorder-slopes` now treats `Cursive` and `Kursiv` as slopes (`Probe-CursiveBold` -> `Probe-BoldCursive`). Nothing else changes: every other list holds the same words as before.
- `regular` reads its slope and width words from FontCore too: `Slanted`, `Backslant`, `Backslanted`, `Inclined`, `Kursiv` count as slopes (`Probe-Slanted` -> `Probe-RegularSlanted`) and `Compact`, `Tight` as widths (`Probe-Compact` -> `Probe-CompactRegular`). Its weight list is unchanged: it matches by substring, so the longer FontCore list would catch numbers inside family names.
- `-F` / `--find WORD` (repeatable, or comma-separated) on `reorder-optical` and `reorder-replace`. On `reorder-optical` it looks only for the named words instead of the built-in optical sizes (`--add-optical` still adds to them). On `reorder-replace` it names a whole word to find and move to just after the hyphen, so the command no longer needs `--prehyphen` or `--posthyphen` for that.
- `reorder-replace` closes the gap a moved word leaves: `Probe Foo-Bold` with `-F Foo` is now `Probe-FooBold`, not `Probe -FooBold`. Only names where a word moved are touched.
- `reorder-optical` keeps its filename-only extras (Big, Fine, Head, Large, Small, Tall, Titling) on top of FontCore's list.

## [0.2.2] - 2026-11-21

### Changed
- Vendored FontCore refreshed to v0.3.1 (5 modules). Console wording and counts change ("1 file" / "3 files", `Finished`).
  The style dictionaries the commands read are unchanged (new helpers were added; no word list changed), and the 26 tests pass as before.

## [0.2.1] - 2026-11-20

### Fixed
- `filenametools corpus` no longer raises `ZeroDivisionError` when it finds no terms (for example a folder of
  single-word filenames); the validation summary shows `n/a` percentages.

## [0.2.0] - 2026-11-20

First installable release.

### Changed
- Packaged as `filenametools`, one command: `filenametools <target> ...` (16 targets, one per original script).
  The scripts moved into the `filenametools/` package and keep their names and options.
- FontCore is vendored in `FontCore/` (5 modules, FontCore v0.2.1) instead of a gitignored symlink.
- Python 3.10+ (the code already used 3.10 syntax).

### Fixed
- The `word2number>=1.3` requirement could not be installed (the newest release is 1.1); now `>=1.1`.
- Saves in `compound` and `styles` keep the font's `head.modified` (fonts opened with `recalcTimestamp=False`).
