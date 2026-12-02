# Continuous-value isolation test: rings, target size, map, or prompt?

Written November 30, 2026, before any input for this run was rendered. Development only: the 1,479 dev2 points (163 maps, 41 source groups). The v1 held-out points are not used. Exploratory: no pass/fail rule and no held-out claim.

## Why

A plain square in the target color is placed on the colorbar well (context run, job 41666919: median group ρ 0.95, MAE 0.099). The 5× crop with the marker rings is compressed toward the middle (dev2 scale5-position: MAE 0.181, brightest fifth answered 0.50). The context run removed the map and enlarged the colored area, and neither helped. It left three candidate causes it could not separate, because every plain-square condition also used a different prompt:
1. the marker rings,
2. the size of the colored area (a small disk vs a large square),
3. the prompt wording (the "center of the red circular marker" prompt vs the "large plain square" prompt).

This run crosses those factors on the same points, adds the real crop without rings, and uses one neutral prompt that makes sense for every image.

## Images (all 795 × 625, dev2 canvas: map area gray (191), colorbar unchanged)

Each point's target pixel and color come from the filled-marker manifest (`center_xy`, `fill_rgb`), as in the context run. All images put the target at (397, 252).

| Image | What it shows | Same as |
|---|---|---|
| square | 325 × 325 square in the target color, no rings | context `patch-target` image |
| square-rings | the same square with the 5×-enlarged white and red rings on it | context `scale5-uniform` image |
| disk | the filled disk (radius 5, 55 px across after 5× zoom) on gray, no rings | new |
| disk-rings | the disk with the rings | context `scale5-isolated` image |
| crop-rings | the real 5× crop with the marker | dev2 `scale5` image |
| crop | the real 5× crop of the unmarked map, no rings | new |

Reused images are regenerated and checked to be pixel-identical to the earlier run's files before saving.

## Prompts

- **middle (new, neutral):** `position_prompt("the color at the exact middle of the area above the colorbar")`. The middle of that area is where the target is in every image, so this prompt does not mention rings, squares or maps.
- **center:** the dev2 map position prompt ("the single map pixel at the EXACT CENTER of the red circular marker …"), unchanged.
- **patch:** the dev2 patch prompt ("the color of the large plain square above the colorbar"), unchanged.

## Conditions (11 per point, 16,269 calls)

- middle × all six images (the main ladder).
- patch × square and patch × square-rings: the rings effect under the prompt that works.
- center × square-rings, disk-rings and crop-rings: repeats of context `scale5-uniform`, context `scale5-isolated` and dev2 `scale5-position`, plus the prompt effect on the same images.
- patch × square: a repeat of context `patch-target`.

The four repeats use identical images, prompts, model, revision and package versions to the earlier runs. Their answers are compared with the earlier ones as a reproducibility check.

Model: Qwen2.5-VL-7B-Instruct at the pinned revision, BF16, greedy decoding, 24 new tokens, 616 visual tokens. One A40.

## Scoring (fixed before running)

As in dev2 and the context run: strict parsing of a number between 0 and 1, invalid = error 1.0, source groups weighted equally, best constant = group median, 2,000 group bootstrap resamples. Per condition: position MAE with interval, median group Spearman ρ, R² against the identity line, median answer by true colorbar fifth, and "tracks" as in dev2.

Paired comparisons (same points; difference in absolute error, group-weighted mean, group bootstrap interval):

| Comparison | Isolates |
|---|---|
| middle: square → square-rings | rings on a large square |
| patch: square → square-rings | rings on a large square, under the working prompt |
| middle: square → disk | size of the colored area |
| middle: disk → disk-rings | rings on a small disk |
| middle: disk-rings → crop-rings | the real map around the marker |
| middle: crop → crop-rings | rings on the real crop |
| square-rings: patch → center, and middle → center | prompt wording on the same image |
| square: patch → middle | neutral vs patch wording on the plain square |
| crop-rings: center → middle | neutral vs marker wording on the real crop |

## How results will be read

Descriptively. A factor "matters" when its paired-change interval excludes 0 and the change is at least 0.03 in MAE. The main question is which of rings, size, map or prompt accounts for most of the gap between the plain square (MAE ≈ 0.10) and the real crop (≈ 0.18). Of particular interest: whether the real crop without rings, asked with the neutral prompt, does better than dev2 scale5-position. If it does, it is a candidate only; a claim would need a new protocol and fresh held-out maps.

## Limitations

One model, one colormap (viridis), fixed wording. The dev2 points were used in earlier development runs. Without rings, the target in `crop` is defined only as "the middle of the area"; the model may read a neighbouring pixel, which is part of what is being measured. Behavioral results only, nothing about internal mechanisms.
