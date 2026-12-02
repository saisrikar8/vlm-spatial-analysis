# Continuous-value development set 2: many maps, stratified points

Written November 19, 2026, before any map was prepared or any model call was made. Development only: nothing here selects or changes the v1 held-out set.

## Why

The two-map diagnostic (job 41574481) found that the model ranks plain colors correctly against the colorbar but not the marked pixel in a full map. On the 5× crop, the position prompt answered near the right part of the colorbar while the value prompt copied the middle tick label. That run used two biomass maps whose points were nearly all at the dark end, which is too narrow to decide anything. This run asks the same question on many maps with points spread across the colorbar.

## Maps

- **Source:** the ILAMB CMIP6 catalog (`data/ilamb_maps/catalog.json`), restricted to global, temporally integrated mean-state maps (`timeint`).
- **Groups:** every catalog source group **not** among the 21 groups of continuous-value-v1. v1's held-out groups are excluded by construction.
- **Maps per group:** models are shuffled per group with seed 20261119, and the first 4 two-dimensional latitude/longitude grids are kept. A group is dropped after 2 consecutive non-gridded files; site-based benchmarks such as FLUXNET2015 and WRMC.BSRN provide 1-D site series. Script: `scripts/fetch_dev2_maps.py`. Output: `data/ilamb-dev2/manifest.json`, which records every exclusion.
- **Rendering:** identical to v1 (`scripts/continuous_value_dev2.py`, `render`). Before running, it was checked to reproduce three v1 clean images pixel for pixel. Maps that are curvilinear, nearly all ocean or constant are skipped and recorded.

## Points and inputs

- **Stratified points:** each map's colorbar is split into fifths by position. Up to 2 eligible land pixels are drawn per fifth (seed 20261120), so up to 10 points per map. They use the same eligibility rules as v1: a 4-pixel finite-land margin, 33 pixels from the panel edge, and at least 16 pixels apart. A fifth with no eligible pixel contributes fewer points, and this is recorded per map.
- **Inputs:** the full map with marker, and the 5× crop (the v1 `scale_5x` layout). A control of 5 plain-color patches per map is added at colorbar positions 0.1, 0.3, 0.5, 0.7 and 0.9.
- **Prompts:**
  - *value* is the frozen v1 prompt.
  - *position* is the diagnostic's position prompt, unchanged.
  - Steps prompts are dropped: they behaved like the value prompt in the diagnostic and cost four times as many tokens.
- **Conditions:** full-value, full-position, scale5-value, scale5-position, patch-position.
- **Processing:** baseline resolution (616 visual tokens), same model and revision, BF16, greedy decoding, 24 new tokens.

## Scoring (fixed before running)

Answers are converted to colorbar positions and parsed strictly, exactly as in the diagnostic. **An invalid answer counts as an error of 1.0**, the whole colorbar, so it can never help.

Statistics are computed within each **source group**, pooling its maps, and then summarized across groups with groups weighted equally:
- Spearman correlation between true and predicted position. Undefined (constant answers) counts as 0.
- Position MAE.
- Two constant baselines: always answering 0.5, and the **best constant**, the group's median true position. The best constant is an oracle and is stricter than 0.5. It stops a condition that always answers one dark or bright position from passing.
- Valid share and on-tick count.
- Descriptive source-group bootstrap intervals (2,000 resamples). No significance tests.

**Tracks the target:** the median group Spearman is at least 0.5 **and** the group-equal MAE is below the best-constant MAE.

## How results will be read

| Outcome | Next step |
|---|---|
| scale5-position tracks | Freeze 5× crop + position. Write a held-out protocol and run it once on the 380 v1 held-out points, with value converted from position and the colorbar limits. |
| full-position tracks, scale5-position does not | Freeze full + position for the held-out run instead. |
| Only patch-position tracks | Locating the marked pixel is the bottleneck on many maps, not two. Next: target-isolation interventions, such as marker styles or a separate target swatch. No held-out run. |
| patch-position does not track either | Colorbar reading itself fails on varied maps. Revisit the diagnostic's conclusion. |

If both map position conditions track, the one with lower group-equal MAE goes forward. Only one condition goes forward.

## Limitations

- Maps within a group share a benchmark and variable. Several CMIP6 models appear in every group, and some fields may resemble v1 held-out fields of the same variable from other benchmarks. Groups, not maps, are the unit of analysis.
- Stratified points measure colorbar reading across its range. They do not reflect how values are distributed on real maps; v1's uniform sampling does that.
- Full-range colorbars compress most values into a narrow band on maps with outliers. Upper fifths may then have few eligible pixels.
- These are behavioral results under fixed prompts, not evidence about internal mechanisms.
