# Continuous-value held-out run: colorbar position at a marked map point

Written November 21, 2026, before any held-out input for this run was rendered or run. This is the single frozen held-out run that the v1 protocol and every later development run deferred to.

## What was chosen, and on which data

All choices below were made on development data only:
- the two v1 development maps (diagnostic, job 41574481)
- the 163 dev2 maps from 41 other source groups (job 41624999)
- the follow-ups on the same dev2 points (filled marker, job 41639304; context removal, job 41666919)

On dev2, the only map input that tracked the marked pixel was the **5× crop with the colorbar-position prompt** (median group ρ 0.64, MAE 0.181 against a best constant of 0.232). Its answers were compressed toward the middle of the colorbar: bright targets were answered at about 0.5. Follow-ups showed:
- the same colors are read well as a large plain patch (ρ 0.95)
- the compression did not go away when the marker was filled or the map removed

**Exposure of the held-out set.** The 380 held-out points were used once before, in v1 job 41529545, with the value prompt. Those answers were looked at, and they were nearly all colorbar tick labels unrelated to the target. They were not used to choose the prompt, the crop or any threshold here.

## Inputs

- **Points:** the 380 v1 test points (19 source groups, one map and 20 points each), exactly as in `experiments/continuous-value-v1/manifest.json`. No points are added, dropped or resampled.
- **Conditions (1,140 calls):**
  - **scale5-position (primary):** the existing v1 `scale_5x` image of each point, unchanged (same hash), with the dev2 map position prompt. This crop layout is the one dev2 used.
  - **full-position (secondary):** the existing v1 full-map image of each point, unchanged, with the same prompt.
  - **patch-target (control):** the v1 clean canvas with the map area painted gray (191), the colorbar unchanged, and the dev2 plain-patch square painted the point's reference color. Uses the dev2 patch prompt. It checks that these maps' colors can be read from their colorbars without a marker.
- **Prompts:** taken word for word from dev2 (`position_prompt(MAP_TARGET)` and `position_prompt(PATCH_TARGET)` in `scripts/continuous_value_diagnostic.py`).
- **Processing:** Qwen2.5-VL-7B-Instruct at the pinned revision, 616 visual tokens, BF16, greedy decoding, 24 new tokens.

## Scoring (fixed before running)

Scoring is identical to dev2 (`continuous_value_dev2.summarize`):
- answers are parsed strictly as one number giving a position, and an invalid answer counts as error 1.0
- each source group is one map, and groups are weighted equally
- the baseline is the best constant, meaning each group's median true position
- intervals are 2,000 group bootstrap resamples (seed fixed in the script)
- there are no significance tests

The following are reported for every condition:
- median group Spearman ρ and its interval
- position MAE and its interval, next to the best-constant MAE
- **tracks the target**: median group ρ ≥ 0.5 and MAE below the best-constant MAE (the dev2 definition)
- median answer and n for each true colorbar fifth

The best-constant MAE on these points, computed from the true values alone before running, is 0.141 (dev2: 0.232). v1 points were sampled uniformly within each map, so their values cluster and a single constant does well. This makes "tracks the target" stricter here than on dev2. The criterion is kept as defined; the median group ρ is reported alongside so the two parts can be read separately.

For scale5-position only, the **paired MAE change vs v1 scale_5x with the value prompt** is also reported. It uses the same points, the v1 answers converted to positions and the same invalid-answer rule, with a group bootstrap interval.

## How results will be read

| Result | Reading |
|---|---|
| scale5-position tracks | On new maps, the model's colorbar reading at a marked point follows the true value when the point is enlarged and the question asks for the colorbar position. Report the paired change against v1 and the median answer by fifth, which shows how much answers are compressed. |
| scale5-position does not track, but patch-target does | The dev2 result did not generalize. Colors on these maps can be read from their colorbars, but not at a marked point. |
| neither tracks | These maps' colors are hard to place on their colorbars even as plain patches; any marked-point result is limited by that first. |

full-position is expected not to track, as on dev2; if it does, that is reported but does not change the primary reading.

**Expected compression.** On dev2, the top-fifth median answer was 0.50. The held-out set has only 28 top-fifth points (true values lean low), so the bright end is described with its n, not used as a pass/fail criterion.

## Frozen run rules

- One submission from a verified snapshot. The script, launcher, manifest and image hashes are recorded in the submission record before submitting.
- No reruns to change a result. An infrastructure failure (node failure, out of memory, timeout) may be rerun once from the same snapshot, and the failure is reported.
- No change to prompts, inputs or scoring after seeing outputs. Any further analysis is labeled exploratory.

## Limitations

- One model, one colormap (viridis), fixed prompts; behavioral results only, with nothing about internal mechanisms.
- The 19 source groups can share products or model outputs; v1 points were sampled uniformly over land, not balanced by value.
- The held-out maps were seen once before (v1, value prompt), as described above.
- Development showed the marker on a 5× crop, not the map context, is where reading breaks down; this run does not test other ways of pointing at the target.
