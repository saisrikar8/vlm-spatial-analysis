# Continuous-value sweep: more levels, a no-tick value prompt, and colorbar tick count

Written November 29, 2026, before any input for this run was rendered. Development data only: the dev2 maps (41 source groups). The v1 held-out points are not used. Everything here is exploratory: there is no pass/fail rule and no held-out claim.

## Why

Meeting notes (Nov 2026) asked for four things:
1. A value prompt that tells the model not to default to tick labels and to be as exact as possible.
2. More levels for the zoom, context and resolution graphs.
3. R² for predicted vs true.
4. A test of how the number of colorbar ticks changes the answers, plotted like the zoom and context graphs.

## Points

- One map per dev2 source group: the first map in `map_id` order that has a point in all five colorbar fifths (if none does, the one with the most fifths covered). 41 maps.
- One point per fifth on that map: the dev2 point with the lowest index in that fifth. About 205 points.
- Each point's pixel is recovered from where dev2 drew its marker and checked against the source array value.

## Images (all 795 × 625, same rendering as dev2)

| Factor | Levels | Notes |
|---|---|---|
| Zoom | 1, 2, 3, 4, 5, 6, 7, 8× | The 65 × 65 window around the target, enlarged by nearest neighbour and centered, map area gray (as v1). 8× fills the map area. |
| Context | 33, 65, 97, 129, 193, 257, 385 pixels, full map | The window at its native position, the rest of the map area gray (as v1). |
| Resolution | 80, 160, 320 visual tokens, native (616), 1,280, 2,560 | Full map; only the processor's pixel budget changes. |
| Tick count | 2, 3, 5, 7, 9, 11 ticks | Full map and 5× crop. Ticks evenly spaced, labels to 3 significant figures, as dev2. The colorbar is redrawn at every count, 5 included, so all levels share one text renderer. |

Zoom, context and resolution images start from dev2's saved canvas and equal dev2's images where they overlap (full map, 5× crop). A fresh render matches dev2's map pixels exactly; only the antialiasing of the title and labels differs across Pillow builds, which is why the tick images redraw the colorbar at all counts. Comparing `full` with `full-t5` (and `zoom5` with `zoom5-t5`) shows whether that text difference alone changes answers.

Defaults when a factor is not being varied: full map or 5× crop as stated, 5 ticks, native resolution.

## Prompts (every image gets all three)

- **value:** the v1 prompt, unchanged.
- **value_exact (new):** the v1 prompt with this inserted just before its final "Return only one numerical value…" sentence: "The printed tick labels are only reference marks. Do not answer with a tick label unless the target color is exactly at that tick. Interpolate between the neighboring ticks and give your most exact estimate."
- **position:** the dev2 colorbar-position prompt (0 at the left end, 1 at the right end).

## Model

Qwen2.5-VL-7B-Instruct at the pinned revision, BF16, greedy decoding, 24 new tokens. One A40.

## Scoring (fixed before running)

Every answer is converted to a colorbar position (value answers with the map's colorbar limits). Invalid answers count as error 1.0. Each map counts equally. Per condition:
- position MAE, with a map bootstrap interval (2,000 resamples), next to the best constant (each map's median true position) and the midpoint constant
- median within-map Spearman ρ
- R² against the identity line (1 − SS_res/SS_tot; 0 = always answering the mean, negative = worse) and squared Pearson r, pooled over points
- share of answers equal to a printed tick label (using that image's tick count)

## Graphs

One line graph per factor (zoom, context, resolution, tick count), x = level, y = MAE, one line per prompt, with the best-constant line. The same graphs for R². Single-point versions can be drawn from the same answers.

## How results will be read

Descriptively. In particular:
- Does `value_exact` reduce tick-label answers, and does that lower MAE or raise R² compared with `value` on the same images?
- Does MAE change steadily with zoom, context or resolution, or does it stay flat (as in v1)?
- Does a different tick count change MAE or the share of tick answers, for the value prompts and for the position prompt?

Any setting that looks better is a candidate only; a claim would need a new protocol and fresh held-out maps.

## Limitations

One model, one colormap (viridis), fixed prompt wording. Development maps that earlier dev runs already used. Behavioral results only.
