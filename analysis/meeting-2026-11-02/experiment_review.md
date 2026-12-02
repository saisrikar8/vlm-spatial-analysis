# Experiment review — November 1, 2026

## Decision

Treat all existing runs as development diagnostics. Do not use their current aggregate accuracy or dependence scores as evidence that VLMs fail to preserve useful numerical relationships. The input-to-label correspondence is not established, and direct numerical scoring is heavily affected by formatting.

This review supersedes the interpretation in the initial meeting brief. The archived files and production scripts have not been altered.

## What was checked

Read the scraper/alignment code, both dataset builders, inference/parser code, random-pair runner/evaluator, plotting and summary logic, batch configuration, tests, frozen metadata, and the prior audit. Recomputed every saved prediction row in the two current runs from raw responses with the current strict parser and arithmetic. Verified all 900 frozen file-hash references, three exported-source hashes, and all 600 target values against the native numerical export and truth CSV. These checks passed. Each run has one internally consistent recorded prompt/model/script/package/settings signature. This is stronger provenance evidence for these specific files than the general evaluator currently enforces.

Reproduce the checks without external dependencies:

```bash
python3 analysis/meeting-2026-11-02/audit_experiment.py
```

This checks the exported native arrays, not fresh reads of the original NetCDF variables. It does not establish that an image pixel corresponds to the assigned native cell. No GPU execution or remote job inspection was performed. Full dependency-based tests were not run: numpy, Pillow, netCDF4 and pyproj are absent from the default local Python.

## 1. Critical: finite numerical cells are not necessarily displayed

`prepare_random_pairs.py` samples finite native cells with valid coordinates and separated projected centers. It never checks whether the selected location has visible data in the figure. In contrast, the older pilot had limited blank-pixel and boundary filters; those filters were dropped from the random-pair builder. Even those older filters were only heuristics, not registration validation.

At rounded target centers in the clean exported images:

- 358/600 centers have RGB channel spread at most 3.
- 344/600 are exactly RGB (191,191,191), the gray background visible in inspected maps.
- Four centers are white. Other gray centers can include coast/border lines.
- 244/300 pairs have at least one flagged center; only 56 have neither flagged.

These flags are a reproducible screen, not a definitive visibility classifier. But direct inspection confirms clear unanswerable targets. In `map-000-4a587de011ddfe3b6677-pair-001.png`, A lies on white outside the globe and B lies on gray ocean, while both receive finite numerical truth. Thus a correct refusal can be penalized as an ordering failure.

The figure/native-data mismatch may involve masks, rendering, geographic registration, or a combination. Do not infer the cause from pixel color alone. The same problem contaminates the previous intact-versus-independent diagnostic: the labels may refer to information absent at the shown targets.

**Fix:** require validated registration and displayed support before assigning a numeric reading target. Keep truly unreadable examples in a separately labeled answerability task. Do not score an intentional null as a numerical error on those examples.

## 2. Critical: one assumed image transform is applied to different globe frames

`prepare_pilot.py:BOUNDS` supplies one reconstructed Robinson rectangle to all current maps. The random builder checks image dimensions and the outer map-image box, but those do not fix the inner globe frame. Inspected map 000 has its top globe boundary around y=45; map 001 has it around y=13. Both receive the same top bound of 45. The white target above is further evidence that the assumed transform does not reliably keep points on the displayed globe.

**Fix:** for the primary experiment, render the figures directly from known arrays and record the renderer's actual coordinate transform, mask, normalization and color bins. For existing ILAMB images, use per-layout/source registration metadata and an acceptance check before inference. A few visual checks can reject a bad mapping, but cannot validate all 600 targets. Geography, coastline landmarks and rendering configuration should agree; pixel size alone is insufficient.

## 3. Major: numerical scoring mostly measures response syntax for direct answers

Raw-to-CSV reconstruction found no prediction mismatch in 600 full-run rows or 2,000 repeated-run rows. However, the strict direct-answer parser rejects a bare number even when its numerical content is usable.

| Run | Query | Format rejections | Of those, bare finite JSON numbers |
| --- | --- | ---: | ---: |
| 300 pairs × 1 repeat | Difference | 226/300 | 223 |
| 300 pairs × 1 repeat | Ratio | 203/300 | 127 |
| 100 pairs × 10 repeats | Difference | 746/1,000 | 734 |
| 100 pairs × 10 repeats | Ratio | 632/1,000 | 359 |

Extraction failures were 70/300 and 185/1,000 null readings. They were not truncations or malformed JSON. The two methods therefore have different failure mechanisms. Current method-specific valid-only numerical errors compare very different subsets.

**Fix:** report format compliance separately. Freeze one parser for future runs that accepts either the requested object or a single unambiguous finite JSON scalar for direct numeric answers; reject prose/multiple candidates. Keep the original strict analysis and label any reparse of these data a post hoc sensitivity analysis. For extraction, require both values and preserve genuine nulls. Never salvage nulls as guessed numbers. Report failure rates and numerical scores on a shared evaluable subset; explicitly state the conditional scope. A benchmark-wide reliability measure needs a prespecified failure/abstention rule.

## 4. Major: the hypothesis and the implemented contrast differ

The handoff asks whether useful relationships survive uncertain numerical readings. The current contrast is extraction-plus-calculation versus separate direct answers. It changes visual extraction, output shape, arithmetic execution, and number of calls simultaneously. It is useful as a baseline comparison, but it does not isolate dependence. “Verbose” is also misleading: the model returns two numbers, not explanations.

**Fix:** name the methods `extract_then_calculate` and `direct_answer` in the next protocol. For the dependence question, make intact readings versus independently recombined versions of those exact same readings the primary contrast. Keep direct answers secondary. Recombining readings across different images or source pairs is invalid; recombine only within one image and one target pair.

## 5. Major: the dataset has no declared ambiguity mechanism

Map values can be hard to read, hidden, or misregistered. Those are different phenomena from multiple valid complete numerical readings with a known dependence structure. An empirical model-output distribution does not tell us which ambiguity the image actually permits.

**Fix:** start with a known controlled ambiguity and its oracle, alongside a readable control. Keep ILAMB as a later transfer setting. A controlled shared-offset example is a diagnostic of one mechanism, not evidence of novelty or broad natural-image behavior.

## 6. Simplify the outcomes and statistical unit

- Ratios add tiny denominators, undefined truths, unequal validity checks and long-tailed errors. The current absolute threshold of 1e-8 mixes units and does not control ratio instability. Remove ratios from the first confirmatory protocol.
- Use A−B as the primary query and A>B as a secondary check, always in that direction. Do not combine old B-relative-to-A pilot rows.
- Do not pool raw difference MAE across physical units. Use a frozen displayed-value range or another preregistered scale. Native P95−P05 can include hidden cells and does not automatically equal the displayed scale.
- Repeats estimate output variability for a fixed example; they do not create independent figures. Source URLs are useful grouping keys but do not guarantee independence across related climate models or shared observations.
- Current per-map binomial p-values assume independent pairs although cells and the image are shared. Drop them from the primary presentation. Give paired effect sizes and, when justified by enough independently generated source fields, source-level uncertainty intervals.
- Do not pool the one-repeat and ten-repeat runs: repeat counts and seed blocks differ. The runs2/run3 copies of job 40147869 are duplicates.
- The ten-repeat data cover only 10 maps locally; establish why before claiming representative coverage. Do not equate absent local files with failed remote tasks.

## 7. Implementation/provenance work before a new accepted result

The October 31 audit's evaluator findings still apply: truth CSV is not bound into the manifest, expected scope comes from the CSV, missing run metadata is allowed, protocol equality omits prompts/code fingerprints, and row trials/methods are not constrained by metadata. The specific saved runs passed the stronger read-only checks above; that does not fix future acceptance behavior. Add rejection checks at these boundaries before scaling. Avoid expanding download/security/resume work into the scientific critical path unless it blocks the selected experiment.

Documentation also diverges from execution: README describes an A40 and ten-minute random-pair task, while the current batch file requests an A5000 and thirty minutes. Keep a single short current protocol page and archive legacy instructions instead of appending more experiment variants to the README.

## Defensible statements now

1. “We implemented and ran direct relationship answering and extraction-plus-calculation on a development collection of 30 ILAMB figures.”
2. “Audit identified targets without visible numerical support and a fixed registration assumption that does not match all inspected layouts. Aggregate scores cannot yet isolate model reasoning ability.”
3. “Direct difference answers frequently violate the requested JSON wrapper: 223 of 300 responses are bare finite numbers. Numerical content and format compliance must be evaluated separately.”
4. “On the available repeated-output subset, preserving A/B pairing did not improve the preliminary ordering score; input validity issues prevent a substantive conclusion about the dependence hypothesis.”

Do not claim that VLMs generally fail at relationships, independence is beneficial, uncertainty is calibrated, or the proposed method improves anything. The next experiment should be able to refute the favored hypothesis; a null result is an acceptable decision outcome.
