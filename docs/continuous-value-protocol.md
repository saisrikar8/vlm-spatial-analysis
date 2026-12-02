# Continuous-value presentation experiment v1

Status: pilot 41526704 completed (4m28s), 40/40 valid numeric responses, exact local rescore and independent MAE checks passed. No prompt, rendering or condition changes followed the pilot. The 3,800-call evaluation was submitted as job 41529545; evaluation results pending.

## Inputs and provenance

Use one available NetCDF map per recorded source group in the existing archive: 21 groups, 20 spatially separated points per group, 420 total points. Groups sorted by source URL; first two are development (40 points), remaining 19 are evaluation (380 points). Shared products/model outputs mean these are not necessarily 21 independent underlying scientific datasets. This is below the proposed 30-source target; additional independent sources remain future collection work.

Read the recorded two-dimensional variable and its own latitude/longitude coordinates. Render a new 750×375 plate-carrée panel on the established 795×625 canvas. Each display pixel uses the nearest source-cell center (cyclic longitude); save source arrays and pixel-to-source lookup arrays. This is a new rendering, not an attempt to register the historical screenshots. No bilinear interpolation or new scientific observations are introduced.

Natural Earth v5.1.2 110m land polygons mask ocean. A target and its surrounding 9×9 display-pixel neighborhood must all be finite land. Crop centers are at least 33 pixels inside panel bounds; points are at least 16 pixels apart. This mask has finite coastline resolution; it does not prove coastline accuracy at arbitrarily fine scales. Point selection is seeded uniform over eligible display pixels, not selected by model responses or color uniformity.

Use a continuous viridis colorbar with five numeric ticks and native units. Limits are each map's full finite-land min/max; targets are not percentile-clipped. Outlier-heavy fields can therefore compress typical values into a narrow color range. The colormap is quantized by PNG encoding, so distinguishability is finite even though numeric targets are continuous. References are original array values, not values inferred back from RGB. All variants retain the exact same colorbar. Exact numerical equality is not the primary metric.

## Prompt

Read the numerical value at the EXACT CENTER of the red circular marker using the continuous colorbar at the bottom. The target is the single map pixel at the center, underneath the marker, before the marker was drawn. Do not average the circle, choose its most common color, or use the marker outline color. Estimate between colorbar ticks when needed. Return only one numerical value in the colorbar's units, with no explanation.

This wording is identical across all new conditions. It differs from the historical classification prompt; historical accuracy percentages cannot be directly compared to new MAE as though only the metric changed.

## Paired interventions

- Full map: low/baseline/high processor settings (154/616/2610 visual tokens expected from the existing canvas).
- Centered 65-pixel region: 1×/3×/4×/5× nearest-neighbor enlargement on gray background, baseline processor.
- Native-position context: 65/129/257-pixel neighborhoods clipped to the map panel; gray elsewhere, baseline processor.

Ten conditions per point, 4,200 prepared entries. Condition order rotates across points. Source pixels, marker and colorbar stay fixed within the relevant comparison; enlargement also enlarges the marker. This is a paired redesign of the previous interventions, not identical historical screenshots or a pure metric-only rescore.

## Evaluation and sequence

Base Qwen2.5-VL-7B-Instruct at the pinned revision; no LoRA or training. Greedy generation. First run only two points from each development group: 4 points × 10 conditions = 40 calls. Inspect prompt adherence, rendering, token counts and scoring, not which scale wins. Freeze any development revisions before evaluation. Then evaluate 380 points × 10 conditions = 3,800 calls. Keep other development points out of evaluation.

Report native-unit MAE separately per source/variable. Aggregate across unlike variables using absolute error divided by each map's fixed displayed range, averaged within source group and then across groups. Report total/valid counts and groups contributing. Invalid/missing predictions retain their rows and are excluded only from explicitly labeled valid-response MAE; they are not zero error. Out-of-range numeric predictions remain un-clipped. There is no failure-inclusive primary score yet, so validity must be considered alongside MAE.

Paired contrasts use only points valid in both conditions and report their denominators. Negative differences mean reduced normalized error in the first condition. Source-group bootstrap intervals are descriptive; correlated underlying datasets and exploratory multiple comparisons limit inference. No permutation tests.

## Files and reproduction

- `scripts/continuous_value.py`: prepare, inference and scoring.
- `tests/test_continuous_value.py`: parser, out-of-range errors and failure-denominator checks.
- `experiments/continuous-value-v1/manifest.json`: all references, prompt, image hashes, source identities and split.
- `experiments/continuous-value-v1/arrays/`: source arrays and per-pixel lookup arrays.
- `experiments/continuous-value-v1/images/`: clean maps and actual condition inputs.
- `experiments/continuous-value-v1/answer_key.csv`: prepared numerical ground truth, not model results.
- `slurm/run_continuous_value.sbatch`: frozen-snapshot HPC launcher; pilot by default.

Prepare with NumPy, Pillow, Matplotlib, netCDF4 and Shapely. Land GeoJSON source URL and pinned hash are in the script and manifest. Existing NetCDF inputs stay in the local data archive. GPU inference uses the existing HPC environment.

Later steps remain ordered after the numerical evaluation: collect additional sources, finer-grid location/value diagnosis, then conference-paper review. No finer-grid results or literature conclusions are claimed here.
