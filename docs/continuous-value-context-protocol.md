# Continuous-value context removal: does the surrounding map cause the bright-end stall?

Written November 21, 2026, after the filled-marker run (job 41639304) and before any input for this run was rendered or run. Development only: same 163 dev2 maps and 1,479 points; the v1 held-out set is not touched.

## Why

On the 5× crop with a filled marker, answers for targets in the top colorbar fifth still had a median of 0.50. On plain colorbar patches (dev2) the model answered 0.85 in that fifth. Between those two inputs, three things change: the map around the marker, the size of the colored area, and the marker rings. This run removes them one at a time, always using each point's own target color.

## Inputs

All three conditions use the dev2 points, each point's target color (the `fill_rgb` from the filled run), and the dev2 canvas with the map area painted gray (191) and the colorbar unchanged below it.

- **scale5-isolated:** the filled-marker 5× crop with the surrounding map removed. Only the filled disk (radius 5, so about 55 pixels across after the 5× zoom) and the white and red rings remain, on gray. The center prompt is used.
- **scale5-uniform:** the whole 65×65 crop window (325×325 after zoom) is painted the target color, and the rings are drawn on top. The center prompt is used.
- **patch-target:** the dev2 plain patch (the same 325×325 square at the same place, no rings) painted the target color. The patch prompt is used, unchanged from dev2.

That gives 4,437 calls. The prompts are unchanged: the center prompt is the dev2 map position prompt, and the patch prompt is the dev2 patch prompt. Model, revision, 616 visual tokens, BF16, greedy decoding and 24 new tokens are all as in dev2.

Reading top to bottom, from the filled-marker crop to the plain patch: *map removed* → *colored area enlarged to the whole window* → *rings removed and patch prompt*.

## Scoring (fixed before running)

Scoring is identical to dev2 and the filled run:
- answers are parsed strictly as positions, and an invalid answer counts as error 1.0
- source groups are weighted equally
- the baseline is the best constant (the group median)
- intervals come from 2,000 group bootstrap resamples
- there are no significance tests

**Tracks the target** keeps the dev2 definition. Each condition also reports:
- the **paired MAE change vs scale5-filled-center** on the same points, using the filled run's answers, with a group bootstrap interval
- the **top-fifth median answer**
- the **MAE on the top two fifths**

## How results will be read

A condition **reads the bright end** when its top-fifth median answer is ≥ 0.7.

| Outcome | Reading | Next step |
|---|---|---|
| patch-target does not read the bright end | Real map colors are hard to place on the colorbar even as large plain patches; context is not the main cause | Write the held-out protocol for dev2 scale5-position and report the compression as a limit of colorbar reading |
| scale5-isolated reads the bright end and its paired change interval is below 0 | The surrounding map colors pull bright answers toward the middle | Write the held-out protocol for dev2 scale5-position (real maps always have context); report the context effect as a development finding |
| scale5-uniform reads it but scale5-isolated does not | The small size of the colored target matters more than the map around it | Test a larger zoom on real maps (development) before freezing anything |
| patch-target reads it, but neither scale5 condition does | The marker rings or the crop layout cause the stall | Test the crop without rings, using another way to point at the target (development) |

If more than one row applies, the first matching row from the top is used. No condition here is a held-out candidate, because none shows the real map.

## Limitations

- The plain patches in dev2 were at five fixed colorbar positions; here they take the real targets' colors, so the patch-target result may differ from dev2's 0.85.
- The center prompt asks about "the single map pixel" even where no map remains, so scale5-isolated and scale5-uniform use slightly mismatched wording. Keeping it unchanged keeps the comparison with scale5-filled-center clean.
- The dev2 points and maps were already seen in earlier runs; this run is development only.
- These are behavioral results under fixed prompts; they say nothing about internal mechanisms.
