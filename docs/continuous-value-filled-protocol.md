# Continuous-value filled marker: is the target pixel the problem?

Written November 20, 2026, after dev set 2 (job 41624999) and before any filled-marker input was rendered or run. Development only: same 163 dev2 maps and 1,479 points; the v1 held-out set is not touched.

## Why

On dev2, the 5× crop with the position prompt tracked the target (median group ρ 0.64) but its answers stalled near 0.5 for bright targets. The prompt asks for "the single map pixel at the exact center" of the marker. That pixel is 1 screen pixel on the full map and a 5×5 block on the 5× crop, while one visual token covers 28×28 pixels, and the open hole in the marker usually holds several colors. On dev2, points whose hole was nearly one color were read better (ρ 0.74 vs 0.23 for the most mixed quarter), but bright one-color holes still stalled near 0.5. This run removes the ambiguity: the hole is filled with the target pixel's own color, so the only color inside the ring is the answer's color.

## Inputs

- **Points:** the 1,479 dev2 points, unchanged.
- **Filled marker:** starting from each map's dev2 clean image, a disk of radius 5 around the target pixel is filled with that pixel's color, then the same white and red rings are drawn on top. The visible interior is one solid color, about 9 pixels across on the full map and 45 on the 5× crop. The target pixel itself is unchanged (checked per point).
- **Crop:** the same 5× crop as dev2 (65×65 region, nearest-neighbor resize to 325×325, gray background).
- **Prompts** (both ask for a 0–1 colorbar position, as in dev2):
  - *center*: the dev2 map position prompt, unchanged. Comparing with dev2 scale5-position isolates the image change.
  - *inside*: the target is "the solid color filling the inside of the red circular marker (ignore the red and white ring itself)". Otherwise identical.
- **Conditions:** scale5-filled-center, scale5-filled-inside, full-filled-inside. 4,437 calls.
- **Processing:** same model, revision, 616 visual tokens, BF16, greedy decoding, 24 new tokens.

## Scoring (fixed before running)

Identical to dev2: answers parsed strictly as positions, invalid = error 1.0, source groups weighted equally, best-constant (group median) baseline, 2,000 group bootstrap resamples, no significance tests. **Tracks the target** keeps the dev2 definition.

Added for this question, using dev2's answers on the same points:
- **Paired change vs dev2 scale5-position:** per group, MAE(condition) − MAE(dev2 scale5-position), averaged over groups, with a bootstrap interval.
- **Bright-end reading:** the median answer for points in the top colorbar fifth (dev2: 0.50; plain patch: 0.85) and the MAE on the top two fifths.

## How results will be read

| Outcome (scale5 conditions) | Reading | Next step |
|---|---|---|
| A filled crop tracks, its paired MAE change interval is below 0, and its top-fifth median answer is ≥ 0.7 | The ambiguous target caused most of the stall | Freeze that filled crop and prompt (the lower-MAE one if both qualify); write the held-out protocol |
| Paired change below 0 but top-fifth median < 0.7 | Filling helps, but map context still pulls bright answers toward the middle | Freeze nothing yet; test the bright-end stall directly (e.g. filled marker with the surrounding map removed) |
| Paired change interval includes or exceeds 0 | Target ambiguity was not the bottleneck | Hold-out run of dev2 scale5-position stays the candidate; report this as a negative result |

full-filled-inside is read on its own: if it tracks, filling the marker alone rescues the full map, which would be reported but does not override the table.

## Limitations

- Filling the marker shows the answer's color as a solid disk, so this measures reading a known color in map context, not finding a single pixel in a varied neighborhood. A held-out run with this design answers that narrower question.
- The *center* prompt now refers to a pixel inside a uniform disk, so center and inside ask for the same color in different words.
- The dev2 points and maps were already seen in dev2; this run is development only.
- Behavioral results under fixed prompts; nothing about internal mechanisms.
