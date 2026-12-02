# VLM Spatial Analysis

Research question: how can a model preserve numerical relationships under specified uncertainty and answer calculations informatively?

## Next steps — November 18, 2026

1. Replace color classification with continuous numerical-value prediction; evaluate MAE against verified source-array values.
2. Repeat the paired scale, context and resolution experiments with more independent maps and points.
3. Test finer-grid localization and value reading on verified land-only points.
4. Review relevant conference papers to position the findings and guide model changes.

[Proposed protocol and evaluation details](docs/next-experiments-2026-11-18.md). No new run has been launched for this plan.

**Continuous-value implementation:** prepared 420 points across 21 available source groups, with new maps rendered directly from verified NetCDF arrays and a land mask. Two groups are development; 380 points across the other 19 are reserved for evaluation. Ten paired conditions cover scale, context and processing resolution. The prompt explicitly requests the single center pixel, not a circle average. The 40-call development pilot **41526704** completed in 4m28s: all 40 responses were valid numbers, expected token counts matched, and local/independent MAE checks passed. The frozen **3,800-call evaluation**, HPC job **41529545** (380 points across 19 held-out source groups), completed and was validated on November 19, 2026. All ten conditions scored at or worse than always answering the colorbar midpoint; most answers were colorbar tick labels unrelated to the true value. See [Continuous-value evaluation](#continuous-value-evaluation--job-41529545-completed). A development-only follow-up, job **41574481**, found that the model ranks a plain color patch correctly against the colorbar but does not do so for the marked pixel in a full map; see [Continuous-value diagnostic](#continuous-value-diagnostic--job-41574481-completed). A larger development run on 163 maps from 41 new source groups, job **41624999**, completed November 20, 2026: only the 5× crop with the position prompt tracked the marked pixel, and its answers are compressed toward the middle of the colorbar; see [Continuous-value development set 2](#continuous-value-development-set-2--job-41624999-completed). A follow-up that fills the marker with the target color, job **41639304**, showed that the mixed colors inside the marker were not the cause: the same prompt gave the same answer on 82% of points and still stalled at 0.5. See [Filled marker](#continuous-value-filled-marker--job-41639304-completed). Job **41666919** removed the map around the target: the model read the same target colors well as a plain patch (ρ 0.95, bright median 0.85), but the marker on gray, or on a field of the target color, did no better than on the map. The stall comes with the marker-and-crop presentation, not the surrounding map. See [Context removal](#continuous-value-context-removal--job-41666919-completed). **Frozen held-out run, job 41685671** (380 v1 test points, protocol fixed before running): the 5× crop with the position prompt did **not** meet the pre-set "tracks" criterion. Its answers rank with the truth (median ρ 0.54) and its error is 0.080 lower than v1's value prompt on the same points, but its MAE (0.159) does not beat the best constant (0.141). The plain-patch control read the same colors well (ρ 0.89, MAE 0.088). See [Held-out run](#continuous-value-held-out-run--job-41685671-completed). [Protocol](docs/continuous-value-protocol.md) · [Code](scripts/continuous_value.py) · [Prepared references](experiments/continuous-value-v1/answer_key.csv).

![Continuous-value development input](experiments/continuous-value-v1/images/source00-point00-full.png)

## Summary of experiments

This overview summarizes the detailed log below. Counts refer to the stated evaluation set: the 32-point diagnostics, 48-point adapter set, 64-point fresh-source set and synthetic tasks are different datasets. Compare methods within each experiment; percentages across sets are not a single progression curve. “Completed” means outputs were downloaded and locally rescored; the latest label diagnostic is only known to be submitted.

### Map/color-reading series

| Experiment | Question / change | Main result | What we learned |
|---|---|---|---|
| 1. Localization versus color | Grid-cell identification versus six-choice color matching | 24/32 grid correct; 4/32 color correct | Coarse location can succeed while color reading fails. |
| 2. Red versus magenta outline | Same neutral prompt, different pictured ring color | 6/32 versus 7/32 correct | Small change; no magenta-like choice was offered, limiting the marker-copying test. |
| 3. Outline matches an available swatch | Red versus exact blue distractor color | Designated blue selected 10/32 in both | No aggregate increase in following that blue option. |
| 4. Full map versus enlarged crop | Fixed point and six choices | 6/32 → 12/32 correct | Focused enlarged presentation helped; scale and context changed together. |
| 5. Plain-patch control | Full map / crop / isolated exact color, common prompt | 6/32 / 12/32 / 27/32 | Isolated color matching often works; marked-map reading is harder. |
| 6. Processor resolution | Same full PNG, 616 → 2,610 visual tokens | 6/32 → 10/32 | More tokens helped on this set, not proof of a general resolution fix. All outputs saved before scheduler timeout. |
| 7. Language LoRA pilot | One epoch on full/crop pairs, test sources excluded from training | Full 16/48 → 22/48; crop 20/48 → 37/48 | Targeted adaptation helped, especially on crops. |
| 8. Adapter placement | Language-only / vision-only / joint LoRA | Full: 23/48 / 17/48 / 21/48; crop: 37/48 / 37/48 / 43/48 | Language best on full maps, joint best on crops in this run; parameter counts differ. |
| 9. Resolution after adaptation | Baseline → high, base / language / joint | 16→13 / 23→20 / 21→23, each out of 48 | Upsampling did not consistently add value. |
| 10. Two-view input, new prompt | Full / crop / both / full twice | 15/48 / 27/48 / 23/48 / 19/48 | Both views did not beat crop; prompt change substantially affected performance. |
| 11. Two-view input, original prompt | Same four inputs, restore training wording | 20/48 / 43/48 / 29/48 / 28/48 | Crop score recovered; combined views still did not beat crop or strongly beat duplication. |
| Controlled presentation factors | Context masking, target scale, whole-image resolution | Full 16/48 vs masked 9/48; small region 9/48 vs 5x region 20/48 | Masking did not help; enlarging the target at fixed token budget did. |
| Fresh-source zoom validation | Fixed full/5x zoom; base and saved joint on eight new groups | Base 7/64→23/64; joint 28/64→49/64 | Zoom gains persisted under the recorded fresh-source selection rules. |
| Expanded factor sweep | More scale/context levels; resolution for color and location | Scale 1x/3x/4x/5x: 9/22/19/20 out of 48; context 65/129/257/full: 9/9/11/16; color resolution low/base/high: 10/16/13; location: 26/40/38 | Effects are not monotonic. Baseline resolution and focused enlargement are useful; no universal optimum established. |
| Numerical legend-reading sanity test (synthetic) | Return values 10–60 instead of swatch digits | Base full/crop 2/24, 3/24; joint 4/24, 4/24. Joint crop answered 60 every time | Color-choice gains did not transfer successfully to this changed numerical task; multiple input/task factors also changed. |
| Legend-label diagnostic (submitted, job 41389024) | Same synthetic crop/colors; red swatch label changes 60→10 | No verified result yet | Tests whether answers follow that label or remain fixed at 60; cannot uniquely prove marker copying. |

### Earlier controlled synthetic reasoning series

These preceded the current real-map color diagnostics and must not be presented as real-map numerical-reading results.

| Experiment | Main result | Interpretation |
|---|---|---|
| Component diagnostics | Color values exact on 4/12; exact-text difference intervals 0/18 | Both visual reading and composite text/rule handling could fail in that setup. |
| Arithmetic sanity | Plain subtraction 20/20; singleton intervals 20/20; offset-definition questions 8/20 | Basic subtraction worked; added expression/variable structure was harder. |
| Prompted structured representation + calculator | Text bounds 54/54 exact; image bounds 6/54, no exact image differences | Structured extraction helped text reasoning; incorrect image readings remained a bottleneck. |
| Structured-representation LoRA pilot | Synthetic held-out difference bounds 7/48→36/48; matched endpoint MAE 4.50→0.44 | Positive same-renderer training pilot, not evidence of real-map transfer or natural uncertainty calibration. |

### Overall conclusion and current open question

Focused enlargement and targeted adapters improve six-choice color reading, including on an audited fresh-source sample. Context removal, global/local input concatenation and more whole-image tokens do not reliably improve it. None identifies a unique internal failure or establishes a novel architecture. Numerical legend extraction remains unresolved; the submitted label diagnostic is investigating its fixed-answer behavior. Earlier proposals in the detailed history are dated suggestions, not additional completed experiments.

## Experiment log

Entries below preserve the sequence of questions, methods, results, and interpretations. New follow-ups are added without replacing earlier results.

## Step 1 — Marker localization and color matching

We tested whether the unchanged VLM can locate a marker in a labeled grid and match the color underneath it, without requiring latitude/longitude or numerical map reading.

Ten real ILAMB map images, four markers each: eight development examples on two maps and **32 test examples on eight other maps**. Each image has one marker. The same points are used in both tasks; model weights are unchanged.

| Test task | Correct | Accuracy |
|---|---:|---:|
| Identify marker grid cell (6 columns × 4 rows) | 24/32 | 75% |
| Match underlying color to one of six swatches | 4/32 | 12.5% |

Twenty points had a correct grid answer but an incorrect color match; four succeeded on both tasks, eight failed both, and none succeeded only on color. All 32 color responses were valid. Uniform random selection among six swatches has expected accuracy 16.7%; this small run shows no demonstrated advantage over that reference.

**Interpretation:** coarse grid localization succeeds more often than the color-choice task. This does not isolate the internal cause: marker finding, color discrimination, and swatch-label matching can all affect color answers. Correct grid cells do not establish exact-pixel attention. Appending swatches changes the canvas. This is an exploratory diagnostic on reused maps, not a numerical-reading benchmark or a fine-tuning result.

The answer keys come from the known marker placement and source-image RGB, **not from the unresolved geographic registration of the old ILAMB benchmark**. Colored-patch screening is not a land mask. No numerical or land-validity claim is made for these diagnostics.

### Example map

![Map with labeled grid, marked point, and six color choices](experiments/color-matching-v1/images/map00-point0.png)

### Files

- `scripts/grid_localization.py`: build grid images, collect raw model answers, score grid cells.
- `scripts/color_matching.py`: build color choices, collect raw answers, and join both tasks by point ID.
- [Grid protocol](docs/grid-localization-protocol.md) and [color protocol](docs/color-matching-protocol.md): prompts, sampling, scoring, and limitations.
- [Grid examples](experiments/grid-localization-v1/preview.html) and [color examples](experiments/color-matching-v1/preview.html): frozen inputs; each directory includes `manifest.json`, `answer_key.csv`, image hashes, and PNGs.
- [Grid answers](analysis/hpc-grid-localization-v1/grid-localization-40939306/answers.csv) and [matched color answers](analysis/hpc-color-matching-v1/color-matching-40944345/matched_answers.csv): one row per point, including development and test split labels.
- Each completed run directory also contains `responses.jsonl`, `run.json`, and `summary.json`. Raw responses are preserved; invalid or missing responses count incorrect.

### Reproduce the diagnostic

Python 3.11 and a CUDA GPU supporting BF16 are recommended. Install a PyTorch build compatible with the GPU driver, then the inference requirements:

```bash
python -m pip install -r requirements/vlm.txt
# Frozen images are included; no ILAMB download is needed to run these tasks.
python scripts/grid_localization.py run \
  --dataset experiments/grid-localization-v1 --output runs/grid-new
python scripts/color_matching.py run \
  --dataset experiments/color-matching-v1 --output runs/color-new
python scripts/color_matching.py evaluate \
  --dataset experiments/color-matching-v1 --output runs/color-new \
  --grid-run runs/grid-new
```

To reproduce the published color scores from the included raw answers without a GPU:

```bash
python scripts/color_matching.py evaluate \
  --output analysis/hpc-color-matching-v1/color-matching-40944345 \
  --grid-run analysis/hpc-grid-localization-v1/grid-localization-40939306
```

The model is `Qwen/Qwen2.5-VL-7B-Instruct`, pinned to revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, with greedy decoding and 16 new tokens maximum. Actual color-run package versions and GPU are recorded in `run.json`. Dependency ranges are installation guidance, not a complete environment lock.

Rebuilding the grid dataset requires the local ILAMB `data/ilamb-gridded-v2/alignment.json` and original clean maps in `experiments/random-pairs/clean/`; these older data are not bundled here. The preparation scripts currently use the macOS Arial font path. Use the committed frozen images for exact visual reproducibility. Dataset preparation refuses to overwrite existing inputs; inference requires a new output directory.

HPC launchers are `slurm/run_grid_localization.sbatch` and `slurm/run_color_matching.sbatch`. They include a CUDA preflight; adjust the project path, account, partition, GPU, and CPU allocation for your cluster. The color launcher evaluates against the completed grid job `40939306`; change that argument when running a new grid baseline. Completed jobs: grid **40939306**, color **40944345**. The initial grid job **40936763** failed before inference and supplies no scores.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> The map has columns A through F from left to right and rows 1 through 4 from top to bottom. Which grid cell contains the CENTER of the red circular marker? Return only the cell label, for example C2. Do not read numerical map values or geographic coordinates.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| map02-point0 | <img src="experiments/grid-localization-v1/images/map02-point0.png" width="260" alt="Actual model input"> | model: <code>E3</code> | E3 |

Source: [analysis/hpc-grid-localization-v1/grid-localization-40939306/responses.jsonl](analysis/hpc-grid-localization-v1/grid-localization-40939306/responses.jsonl)

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the underlying map color at the CENTER of the red circular marker? Match the map color, not the red or white marker outline or the gray grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| map02-point0 | <img src="experiments/color-matching-v1/images/map02-point0.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |

Source: [analysis/hpc-color-matching-v1/color-matching-40944345/responses.jsonl](analysis/hpc-color-matching-v1/color-matching-40944345/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 2 — Does the marker outline cause the color errors? (2026-11-05)

**Question:** Is the model choosing the red marker outline instead of the underlying map color?

**Method:** Reuse all 40 points (8 development, 32 test), showing each with red and magenta outlines. Only the colored ring pixels change; point centers, white border, map, grid, legend, swatches, and swatch order remain identical. Both conditions use the same color-neutral prompt, unchanged model checkpoint, and greedy decoding. Eighty fresh-conversation calls in HPC job **40947249**.

> Which numbered color swatch at the bottom best matches the underlying map color at the CENTER of the circular marker? Match the map color, not the marker outline or the gray grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Test condition | Correct | Accuracy |
|---|---:|---:|
| Red outline, neutral prompt | 6/32 | 18.75% |
| Magenta outline, neutral prompt | 7/32 | 21.875% |

![Color matching with red and magenta markers](analysis/hpc-marker-color-control-v1/marker_color_accuracy.png)

Five test answers changed: one wrong answer became correct, four changed to other wrong answers, and no correct answer became wrong. Both conditions scored 0/8 on development examples. Red-like swatch selections (R ≥ 180, G ≤ 60, B ≤ 60) fell from four to three on the test points.

**Interpretation:** changing the outline produced only one additional correct answer (+3.125 percentage points). This small exploratory comparison does not support red-outline confusion as the main explanation for poor color matching. It does not rule out marker interference or identify the internal cause. Marker visibility and contrast also change, and magenta may have no corresponding choice.

**Keep the comparisons separate:** Step 1's red condition scored 4/32 with a prompt explicitly naming red. This follow-up reran red with a neutral prompt and scored 6/32. The controlled marker-color comparison is **6/32 versus 7/32**, not 4/32 versus 7/32. These are reused exploratory points, not a new held-out confirmation.

- [Paired results](analysis/hpc-marker-color-control-v1/marker-color-control-40947249/paired_answers.csv) · [All scored responses](analysis/hpc-marker-color-control-v1/marker-color-control-40947249/answers.csv) · [Raw responses](analysis/hpc-marker-color-control-v1/marker-color-control-40947249/responses.jsonl) · [Summary](analysis/hpc-marker-color-control-v1/marker-color-control-40947249/summary.json).
- [Experiment script](scripts/marker_color_control.py) · [Protocol](docs/marker-color-control-protocol.md) · [HPC launcher](slurm/run_marker_color_control.sbatch).
- [Matplotlib chart script](scripts/plot_marker_color_control.py); the chart reads the saved summary rather than hard-coded scores.

Regenerate the chart from the repository root:

```bash
python -m pip install -r requirements/plot.txt
python scripts/plot_marker_color_control.py
```

### How often did the model choose the marker color?

![Counts of choices matching the marker color](analysis/hpc-marker-color-control-v1/marker_color_choices.png)

| Test (32 points each) | Selected marker-like color | Points offering that color |
|---|---:|---:|
| Original red-naming prompt, red outline | 8 | 15 |
| Neutral prompt, red outline | 4 | 15 |
| Neutral prompt, magenta outline | 0 | 0 |

These are counts of selected **color families**, not accuracy. Red-like means R ≥ 180, G ≤ 60, B ≤ 60; magenta-like means R ≥ 180, G ≤ 60, B ≥ 180. No swatch exactly equals either marker's RGB. **No magenta-like choice was available**, so zero magenta selections cannot establish that the model ignores the outline. This limits the marker-copying test; a direct test would need to offer both marker colors as choices in both conditions. All 32 outputs in each test were valid.

[Count table](analysis/hpc-marker-color-control-v1/marker_color_choices.csv) · [Matplotlib script](scripts/plot_marker_color_choices.py). Regenerate with `python scripts/plot_marker_color_choices.py`. Counts are computed from the frozen swatches and raw responses.

**Proposed next question (not run):** does enlarging the marked region improve color matching while retaining the same choices?

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the underlying map color at the CENTER of the circular marker? Match the map color, not the marker outline or the gray grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| red | <img src="experiments/marker-color-control-v1/images/map02-point0-red.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |
| magenta | <img src="experiments/marker-color-control-v1/images/map02-point0-magenta.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |

Source: [analysis/hpc-marker-color-control-v1/marker-color-control-40947249/responses.jsonl](analysis/hpc-marker-color-control-v1/marker-color-control-40947249/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 3 — Make the marker color an available choice (completed)

The magenta follow-up could not test direct color copying because no magenta choice existed. This follow-up changes each outline to the **exact RGB of an existing non-target blue swatch**, keeping the choices fixed. Blue shade varies by point, selected without using model responses. A red control uses the same prompt and images except the colored ring. All 40 points are paired; test analysis retains 32 points.

Primary metric: how often the SAME designated blue swatch is selected with a red ring versus a blue ring. Accuracy is secondary. This directly addresses the available-choice limitation without adding new swatches. Only marker pixels change; center and other pixels are verified unchanged.

HPC job **40949906** completed all 80 calls. All responses were downloaded and local evaluation reproduced the HPC summary exactly.

| Test condition (same 32 points) | Selected designated blue swatch |
|---|---:|
| Red outline | 10/32 |
| Outline recolored to that exact blue | 10/32 |

![Selections of the designated blue swatch](analysis/hpc-marker-available-color-v1/blue_swatch_selections.png)

One point switched toward the blue option and one switched away; five answers changed overall. The other 27 predictions stayed identical. Accuracy was 6/32 with red outlines and 7/32 with blue outlines (secondary metric). Development blue-option selections were 0/8 versus 1/8; accuracy was 0/8 in both conditions.

**Interpretation:** making the outline exactly match an available blue option did not increase selection of that option in aggregate on these test points. This does not support systematic copying of the outline color as the main explanation for these errors. It does not rule out effects on individual points, and does not establish the actual failure mechanism. This is an exploratory reused sample, not proof of equivalence or a broad generalization.

[Paired results](analysis/hpc-marker-available-color-v1/marker-available-color-40949906/paired_answers.csv) · [Raw responses](analysis/hpc-marker-available-color-v1/marker-available-color-40949906/responses.jsonl) · [Summary](analysis/hpc-marker-available-color-v1/marker-available-color-40949906/summary.json) · [Protocol](docs/marker-available-color-protocol.md) · [Experiment script](scripts/marker_available_color.py) · [Chart script](scripts/plot_available_marker_choices.py).

Regenerate this chart with `python scripts/plot_available_marker_choices.py`. Next proposed diagnostic (not run): enlarge the marked region while retaining the same six choices to test sensitivity to visual scale.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the underlying map color at the CENTER of the circular marker? Match the map color, not the marker outline or the gray grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| red | <img src="experiments/marker-available-color-v1/images/map02-point0-red.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |
| blue | <img src="experiments/marker-available-color-v1/images/map02-point0-blue.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |

Source: [analysis/hpc-marker-available-color-v1/marker-available-color-40949906/responses.jsonl](analysis/hpc-marker-available-color-v1/marker-available-color-40949906/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 4 — Enlarge the marked region (completed)

Compare full-map images with enlarged crops at all 40 existing points, keeping the red marker, six choices, their positions, image dimensions, prompt and model fixed. The 65×65 region is enlarged 5× using nearest-neighbor interpolation. Swatch pixels and underlying center RGB are verified unchanged. This jointly changes scale and surrounding context.

Primary metric: full-versus-crop color accuracy on the same 32 test points; paired improvements/regressions and missing responses reported. Eight development points remain separate. HPC job **40957950** completed all 80 calls. The job moved from the capped normal A40 queue to the authorized preemptible queue; model, inputs and scoring stayed unchanged. Downloaded raw responses and local scores reproduce the HPC summary exactly.

| Test condition | Correct | Accuracy |
|---|---:|---:|
| Full map | 6/32 | 18.75% |
| Enlarged crop | 12/32 | 37.5% |

![Full-map versus enlarged-crop color matching](analysis/hpc-crop-color-matching-v1/crop_color_accuracy.png)

Seven wrong answers became correct and one correct answer became wrong: net six additional successes, **+18.75 percentage points**. Seventeen predictions changed overall. Both conditions returned valid answers on all 32 test points. Across the eight maps, four improved, one regressed and three tied. Development accuracy was 0/8 versus 3/8; report it separately.

**Interpretation:** this fixed crop intervention improved six-choice color matching on these reused points, although 20/32 cropped readings were still wrong. It supports testing focused enlarged input further; it does not establish that scale alone caused the original failures, since context was removed and the ring enlarged too. No model weights changed. No numerical-legend, geographic, statistical-significance or new-test generalization claim.

[Paired answers](analysis/hpc-crop-color-matching-v1/crop-color-matching-40957950/paired_answers.csv) · [Raw responses](analysis/hpc-crop-color-matching-v1/crop-color-matching-40957950/responses.jsonl) · [Summary](analysis/hpc-crop-color-matching-v1/crop-color-matching-40957950/summary.json) · [Matplotlib script](scripts/plot_crop_color_matching.py). Regenerate with `python scripts/plot_crop_color_matching.py`.

[Protocol](docs/crop-color-matching-protocol.md) · [Script](scripts/crop_color_matching.py) · [Examples](experiments/crop-color-matching-v1/preview.html) · [Launcher](slurm/run_crop_color_matching.sbatch).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the underlying map color at the CENTER of the circular marker? Match the map color, not the marker outline or the gray grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full | <img src="experiments/crop-color-matching-v1/images/map02-point0-full.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |
| crop | <img src="experiments/crop-color-matching-v1/images/map02-point0-crop.png" width="260" alt="Actual model input"> | model: <code>4</code> | 4 |

Source: [analysis/hpc-crop-color-matching-v1/crop-color-matching-40957950/responses.jsonl](analysis/hpc-crop-color-matching-v1/crop-color-matching-40957950/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 5 — Plain-color patch control (completed)

Test a large uniform square filled with each point's exact reference RGB, alongside the same six numbered swatches. Rerun full-map and crop controls using the same new conditional-target prompt for all three conditions. The 40 points and answer choices stay fixed; 120 planned calls, with 32 test points and 8 development points reported separately.

HPC job **40967775** completed all 120 calls. Raw outputs were downloaded and local evaluation reproduced the HPC summary exactly. All 32 test responses in each condition were valid.

| Input (same 32 test points) | Correct | Accuracy |
|---|---:|---:|
| Full map | 6/32 | 18.75% |
| Enlarged crop | 12/32 | 37.5% |
| Plain color patch | 27/32 | 84.375% |

![Three-way color-matching results](analysis/hpc-plain-patch-matching-v1/plain_patch_accuracy.png)

Relative to the crop, the patch corrected 15 wrong answers and lost no correct answers (+46.875 percentage points). Relative to the full map, it corrected 21 and lost none (+65.625 points). Patch accuracy exceeded both other conditions on all eight test maps. Development scores were 2/8 full, 3/8 crop and 7/8 patch; development is separate.

**Interpretation:** the model can often match a large uniform color to a numbered choice, while extracting the relevant color from marked map imagery is substantially harder on these examples. This supports investigating the marked-map presentation rather than assuming complete inability to match colors or select option labels. It does not identify a unique internal bottleneck: the patch removes the marker, context and local color variation and increases uniform target area. Five patch answers still fail. Reused exploratory examples; no significance, new-test generalization, numerical-reading or model-training claim.

All three conditions were rerun under the same new conditional-target prompt. Aggregate full/crop scores happen to match Step 4, but individual predictions differ; keep this run's paired results separate.

[Paired answers](analysis/hpc-plain-patch-matching-v1/plain-patch-matching-40967775/paired_answers.csv) · [Raw responses](analysis/hpc-plain-patch-matching-v1/plain-patch-matching-40967775/responses.jsonl) · [Summary](analysis/hpc-plain-patch-matching-v1/plain-patch-matching-40967775/summary.json) · [Matplotlib script](scripts/plot_plain_patch_matching.py). Regenerate with `python scripts/plot_plain_patch_matching.py`. A strong patch result would support difficulty with marked-map presentation; a poor result would motivate checking color matching and numbered-option association. This joint intervention does not identify a unique internal mechanism.

[Protocol](docs/plain-patch-matching-protocol.md) · [Script](scripts/plain_patch_matching.py) · [Examples](experiments/plain-patch-matching-v1/preview.html) · [Launcher](slurm/run_plain_patch_matching.sbatch).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| patch | <img src="experiments/plain-patch-matching-v1/images/map02-point0-patch.png" width="260" alt="Actual model input"> | model: <code>4</code> | 4 |
| full | <img src="experiments/plain-patch-matching-v1/images/map02-point0-full.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |
| crop | <img src="experiments/plain-patch-matching-v1/images/map02-point0-crop.png" width="260" alt="Actual model input"> | model: <code>4</code> | 4 |

Source: [analysis/hpc-plain-patch-matching-v1/plain-patch-matching-40967775/responses.jsonl](analysis/hpc-plain-patch-matching-v1/plain-patch-matching-40967775/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 6 — Increase processor resolution (outputs complete; scheduler timed out)

Keep identical full-map PNGs, choices, prompt and model weights. Compare the previous processor settings (`min_pixels=3136`, `max_pixels=1003520`) with forced larger processing (`min_pixels=max_pixels=2007040`). Raising the cap alone is insufficient because these source images are already below it. This upsamples the same pixels rather than adding source detail.

Plan 80 paired calls on the existing 40 points, with 32 test points reported separately from development. Before inference, inspect actual processed dimensions and visual-token counts for every input and require a real token increase. Record accuracy, completion/OOMs, synchronized generation time, preprocessing time and peak GPU memory. CPU scoring checks passed. After a stalled foreground inspection, submitted HPC job **41004048** with bounded CPU threads, offline cached model files, and progress logging. Processor verification is a mandatory gate inside the job before model loading/inference; the run aborts if token counts do not increase. The uploaded script hash was verified. Job 41004048 was preempted before inference; retry **41029953** was submitted to the normal A40 queue with unchanged inputs/settings. The saved CPU processor inspection completed and was verified: baseline **784×616, 616 visual tokens** versus high **1624×1260, 2,610 visual tokens** (about 4.24×). All 80 planned inputs passed the token-increase gate. Retry **41029953 saved all 80 successful responses and a finished evaluation**, then Slurm recorded TIMEOUT at the 30-minute limit. Files were downloaded, response IDs and token counts checked, and local evaluation reproduced the HPC summary exactly. No inference is missing and no OOM occurred; keep the scheduler timeout in the provenance.

| Full-map processor setting | Processed dimensions | Visual tokens | Correct (32 test points) | Accuracy |
|---|---|---:|---:|---:|
| Baseline | 784×616 | 616 | 6/32 | 18.75% |
| Higher resolution | 1624×1260 | 2,610 | 10/32 | 31.25% |

![Processor-resolution comparison](analysis/hpc-resolution-color-matching-v1/resolution_accuracy.png)

Six wrong answers became correct and two correct answers became wrong: net four successes, **+12.5 percentage points**. Fourteen predictions changed. Four test maps improved and four tied in total correct counts. Development was 2/8 versus 3/8, reported separately.

On the test calls, mean synchronized generation time was approximately 0.278 versus 0.984 seconds; mean peak GPU allocation (including model/inputs) was 15.61 versus 16.03 GiB. Preprocessing averaged 0.0127 versus 0.0339 seconds. These are descriptive in-run measurements, not end-to-end latency or a controlled speed benchmark; first-call overhead was substantial in development, and job startup/inspection/cleanup contributed to its wall time.

**Interpretation:** allocating about 4.24× as many visual tokens improved target-color matching on these identical full-map images with unchanged weights. This supports processor resolution as a contributing presentation factor and a practical intervention to test on fresh data. It does not uniquely identify attention, prove an internal defect, add native source detail, or establish generalization. Twenty-two of 32 high-resolution answers remain wrong. This is six-choice color matching, not numerical map reading.

[Paired answers](analysis/hpc-resolution-color-matching-v1/resolution-color-matching-41029953/paired_answers.csv) · [Raw responses and measurements](analysis/hpc-resolution-color-matching-v1/resolution-color-matching-41029953/responses.jsonl) · [Summary](analysis/hpc-resolution-color-matching-v1/resolution-color-matching-41029953/summary.json) · [Matplotlib script](scripts/plot_resolution_color_matching.py). Regenerate with `python scripts/plot_resolution_color_matching.py`.

[Protocol](docs/resolution-color-matching-protocol.md) · [Script](scripts/resolution_color_matching.py) · [Launcher](slurm/run_resolution_color_matching.sbatch).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `map02-point0` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| baseline | <img src="experiments/resolution-color-matching-v1/images/map02-point0.png" width="260" alt="Actual model input"> | model: <code>5</code> | 4 |
| high | <img src="experiments/resolution-color-matching-v1/images/map02-point0.png" width="260" alt="Actual model input"> | model: <code>4</code> | 4 |

Source: [analysis/hpc-resolution-color-matching-v1/resolution-color-matching-41029953/responses.jsonl](analysis/hpc-resolution-color-matching-v1/resolution-color-matching-41029953/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 7 — Train a color-reading LoRA adapter (completed)

Question: does targeted adaptation improve full-map color reading on source groups excluded from training? Train language self-attention q/v LoRA adapters (rank 8, alpha 16), freezing the visual encoder and all original model weights. Use full-map/crop pairs as supervised examples of the same correct swatch. This is paired data augmentation, not an explicit representation-alignment loss or proof that language layers caused the failure.

Group-disjoint split from the local ILAMB archive: six train groups (288 images), two development groups (32 images), three test groups (96 images: 48 full maps and 48 crops). All eleven groups were excluded from the recent diagnostic series; the older archived benchmark may include them. Test points are newly sampled, with no test feedback used to design or select the adapter. True labels are source-image RGB, not geographic or NetCDF values. Stable colored pixels are not independently verified land locations.

One fixed epoch, LR 1e-4, batch one, gradient accumulation four, 72 planned optimizer updates. Assistant-answer tokens only; gradient checkpointing; no quantization. Both base and adapted models use the same baseline processor resolution, prompt, examples and greedy generation. Primary endpoint is full-map accuracy on 48 test points, with crop accuracy secondary and per-source counts. Only THREE held-out groups: a small exploratory pilot, not broad generalization evidence.

Smoke **41030910** passed two-train-image gradient/memory/save-reload checks using development evaluation only. Full job **41030911** completed after the smoke gate, starting fresh from the original base. Downloaded raw responses, training logs and adapter hashes were verified, and local scoring reproduced the HPC summary exactly. The test split was excluded from smoke and training. Final epoch only; no dev/test checkpoint selection.

| Input on the new 48-point test set | Base model | Saved LoRA adapter |
|---|---:|---:|
| Full map (primary) | 16/48 — 33.3% | 22/48 — 45.8% |
| Enlarged crop (secondary) | 20/48 — 41.7% | 37/48 — 77.1% |

![Color-reading LoRA results](analysis/hpc-color-sft-v1/color_sft_accuracy.png)

Full maps gained six correct answers (+12.5 percentage points): 14 failures became correct while eight correct answers regressed. Two test source groups improved and one tied in total correct counts. Crops gained 17 correct answers (+35.4 points): 19 improved and two regressed; all three groups improved. Both models produced valid answers for all 96 test images.

Only **2,523,136 adapter parameters** were trainable; original and visual-encoder parameters were frozen. All 288 microsteps / 72 optimizer updates used training images. Saved adapter was reloaded for evaluation. Development token loss fell from 0.611 to 0.118; this is a training diagnostic, not test accuracy. Peak GPU allocation was about 16.89 GiB.

**Interpretation:** this fixed adapter pilot improved color-choice accuracy on source groups excluded from training, with a larger gain on crops than full maps. Full-map accuracy remains below 50%, so this has not solved the original task. Three test source groups and one seed support only a preliminary result, not broad generalization or an identified internal mechanism. These 48 test points are different from the earlier 32-point diagnostic set; compare base and adapted WITHIN this run. No numerical legend, geolocation or new-method claim.

[Paired answers](analysis/hpc-color-sft-v1/color-sft-41030911/paired_answers.csv) · [Raw responses](analysis/hpc-color-sft-v1/color-sft-41030911/responses.jsonl) · [Training log](analysis/hpc-color-sft-v1/color-sft-41030911/training.jsonl) · [Training scope](analysis/hpc-color-sft-v1/color-sft-41030911/training_scope.json) · [Summary](analysis/hpc-color-sft-v1/color-sft-41030911/summary.json) · [Chart script](scripts/plot_color_sft_results.py).

Regenerate the figure with `python scripts/plot_color_sft_results.py`. The saved adapter is at `analysis/hpc-color-sft-v1/color-sft-41030911/adapter/`.

[Protocol](docs/color-sft-protocol.md) · [Dataset builder](scripts/prepare_color_sft.py) · [Trainer/evaluator](scripts/color_sft_pilot.py) · [Examples](experiments/color-sft-v1/preview.html) · [Submission](analysis/hpc-color-sft-v1/submission.json).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full | <img src="experiments/color-sft-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | base: <code>3</code><br>adapted: <code>3</code> | 5 |
| crop | <img src="experiments/color-sft-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | base: <code>3</code><br>adapted: <code>3</code> | 5 |

Source: [analysis/hpc-color-sft-v1/color-sft-41030911/responses.jsonl](analysis/hpc-color-sft-v1/color-sft-41030911/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 8 — Compare language, vision and joint adapters (completed)

Use the unchanged color-SFT split, images, prompt, baseline resolution, one-epoch budget and evaluation. Compare fresh language-only LoRA (text q/v), vision-only LoRA (visual block fused qkv and output projection), and their union. Every original weight remains frozen; adapters are the only learned parameters. Equal rank/data/updates do not equalize trainable counts or compute, so report both. The test groups have already been inspected; this is an exploratory follow-up.

One planned A40 workflow runs all three two-image, development-only smoke tests first, verifying intended trainable modules, nonzero gradients and adapter changes in each intended subsystem, memory and save/reload. Only then run the three full models from the original checkpoint and evaluate base/saved adapters on the same held-out full/crop inputs. A failure stops the workflow. Six CPU adapter-selection/masking tests passed. **Job 41037688 completed** all three smoke tests and all three fresh training runs from frozen snapshot `adapter-sites-dc6f0ae7f0f0`. Downloaded raw answers, training logs, adapter hashes and intended-subsystem gradient/norm checks were verified. Every per-run summary and the aggregate comparison reproduced locally; repeated base predictions agreed exactly (zero disagreements).

| Model | Full map (primary, 48 points) | Enlarged crop (secondary, same 48 points) | Trainable parameters |
|---|---:|---:|---:|
| Unchanged base | 16/48 — 33.3% | 20/48 — 41.7% | 0 |
| Language LoRA | 23/48 — 47.9% | 37/48 — 77.1% | 2,523,136 |
| Vision LoRA | 17/48 — 35.4% | 37/48 — 77.1% | 1,966,080 |
| Joint LoRA | 21/48 — 43.75% | 43/48 — 89.6% | 4,489,216 |

![Language, vision and joint adapter comparison](analysis/hpc-adapter-site-comparison-v1/adapter_site_accuracy.png)

**Interpretation:** language-only had the best observed full-map accuracy, while joint adapters had the best crop accuracy. Vision-only helped substantially on crops but added only one full-map success relative to base. All full-map results remained below 50%; training both subsystems did not solve the original full-map reading difficulty. These findings do not locate a unique internal defect or establish which site is inherently best: operators, parameter counts and compute differ, there is one seed and only three previously inspected test source groups.

This language condition was retrained from the original checkpoint: 23 full-map successes here versus 22 in Step 7. Preserve both runs; this one-example variation also cautions against overinterpreting small differences. No test checkpoint selection was used in either run.

[Comparison table](analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/comparison.csv) · [Aggregate results](analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/comparison.json) · [Chart script](scripts/plot_adapter_site_comparison.py). Each `full-language/`, `full-vision/`, and `full-joint/` subfolder preserves `responses.jsonl`, `training.jsonl`, `training_scope.json`, `run.json`, paired scores and saved `adapter/` files. Smoke outputs are preserved separately. Regenerate the chart with `python scripts/plot_adapter_site_comparison.py`.

[Protocol](docs/adapter-site-comparison-protocol.md) · [Trainer](scripts/adapter_site_sft.py) · [Comparison collector](scripts/summarize_adapter_sites.py) · [Launcher](slurm/run_adapter_site_comparison.sbatch).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full | <img src="experiments/color-sft-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | full-joint: base: <code>3</code><br>full-joint: adapted: <code>3</code><br>full-language: base: <code>3</code><br>full-language: adapted: <code>3</code><br>full-vision: base: <code>3</code><br>full-vision: adapted: <code>3</code> | 5 |
| crop | <img src="experiments/color-sft-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | full-joint: base: <code>3</code><br>full-joint: adapted: <code>5</code><br>full-language: base: <code>3</code><br>full-language: adapted: <code>3</code><br>full-vision: base: <code>3</code><br>full-vision: adapted: <code>3</code> | 5 |

Source: [analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-joint/responses.jsonl](analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-joint/responses.jsonl), [analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-language/responses.jsonl](analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-language/responses.jsonl), [analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-vision/responses.jsonl](analysis/hpc-adapter-site-comparison-v1/adapter-sites-41037688/full-vision/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 9 — Resolution × trained model (completed)

Compare unchanged base, language-only and joint adapters at baseline and higher processor resolution on identical full-map test images, without further training. The inference script, frozen 48-test-image/2-development-control dataset and six-condition scoring checks are ready. Job **41050824** completed; all 300 successful responses downloaded and local scores reproduced exactly. On 48 test full maps: base 16/48→13/48, language adapter 23/48→20/48, joint adapter 21/48→23/48 (baseline→higher resolution). Higher resolution did not consistently improve accuracy; best observed configurations tied at 23/48. These are reused exploratory test points, different from the earlier 32-point resolution diagnostic. [Comparison table](analysis/hpc-trained-resolution-v1/trained-resolution-41050824/comparison.csv). Code: `scripts/trained_resolution_comparison.py`; protocol: `docs/trained-resolution-protocol.md`. Reusing the inspected test set makes it exploratory. Freeze the chosen configuration before independent evaluation on fresh source groups.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| baseline | <img src="experiments/trained-resolution-v1/images/source08-point00.png" width="260" alt="Actual model input"> | base: <code>3</code><br>joint: <code>3</code><br>language: <code>3</code> | 5 |
| high | <img src="experiments/trained-resolution-v1/images/source08-point00.png" width="260" alt="Actual model input"> | base: <code>3</code><br>joint: <code>3</code><br>language: <code>3</code> | 5 |

Source: [analysis/hpc-trained-resolution-v1/trained-resolution-41050824/base/responses.jsonl](analysis/hpc-trained-resolution-v1/trained-resolution-41050824/base/responses.jsonl), [analysis/hpc-trained-resolution-v1/trained-resolution-41050824/joint/responses.jsonl](analysis/hpc-trained-resolution-v1/trained-resolution-41050824/joint/responses.jsonl), [analysis/hpc-trained-resolution-v1/trained-resolution-41050824/language/responses.jsonl](analysis/hpc-trained-resolution-v1/trained-resolution-41050824/language/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 10 — Global/local two-view input (completed)

Job **41054765** evaluates the saved joint adapter on full map, crop, full+crop, and full+full controls. Same new prompt, same images and choices; no training. Two-image conditions have matched token budgets, distinguishing local detail from simply adding another image. 48 previously inspected test points plus two dev controls, 200 calls. Record accuracy, paired predictions, source-level counts, actual visual tokens, runtime and memory. This is an input baseline, not a new architecture or independent confirmation. All 200 responses downloaded and scoring reproduced locally. Test results: full 15/48 (31.25%), crop 27/48 (56.25%), full+crop 23/48 (47.92%), full twice 19/48 (39.58%). Full+crop did not outperform crop alone, so these results do not yet motivate learned global/local fusion. This new shared prompt differs from the training/evaluation prompt: the crop score fell from 43/48 in the earlier run to 27/48 here, a substantial prompt-sensitivity confound. Do not interpret this comparison as demonstrating an architecture limit. [Raw/scored answers](analysis/hpc-global-local-v1/global-local-41054765/answers.csv).

[Script](scripts/global_local_comparison.py) · [Submission](analysis/hpc-global-local-v1/submission.json).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> All supplied images depict the same marked map point and the same six numbered color choices. Which numbered swatch best matches the underlying map color at the CENTER of the circular marker? Use the available views together. Match the map color, not the marker outline or grid lines. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| global_local | <img src="experiments/global-local-v1/images/source08-point00-full.png" width="260" alt="Actual model input"><br><img src="experiments/global-local-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | model: <code>5</code> | 5 |
| full_twice | <img src="experiments/global-local-v1/images/source08-point00-full.png" width="260" alt="Actual model input"><br><img src="experiments/global-local-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full | <img src="experiments/global-local-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| crop | <img src="experiments/global-local-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | model: <code>5</code> | 5 |

Source: [analysis/hpc-global-local-v1/global-local-41054765/responses.jsonl](analysis/hpc-global-local-v1/global-local-41054765/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Step 11 — Restore original prompt for view comparison (completed)

Job **41069415** reruns all four view conditions using the EXACT original training prompt. Verified identical point membership, image hashes, choice labels and saved joint adapter identity versus Step 10. Retain full-twice as a two-image/token-budget control. No extra view instructions or prompt tuning. 48 test points plus two dev controls, 200 calls; no training. Original wording may be less explicit for two views, but keeping it unchanged tests the prompt mismatch. All 200 responses downloaded and scores reproduced locally. Test results: full 20/48 (41.7%), crop 43/48 (89.6%), global_local 29/48 (60.4%), full_twice 28/48 (58.3%). Crop-only recovered to 43/48, while combined views reached 29/48, only one more than the full-twice control. This supports prompt sensitivity but not a fusion benefit over crop-only. Reused exploratory data; not proof of an architecture limit.

[Script](scripts/global_local_original_prompt.py) · [Submission](analysis/hpc-global-local-original-prompt-v1/submission.json).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| global_local | <img src="experiments/global-local-original-prompt-v1/images/source08-point00-full.png" width="260" alt="Actual model input"><br><img src="experiments/global-local-original-prompt-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full_twice | <img src="experiments/global-local-original-prompt-v1/images/source08-point00-full.png" width="260" alt="Actual model input"><br><img src="experiments/global-local-original-prompt-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full | <img src="experiments/global-local-original-prompt-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| crop | <img src="experiments/global-local-original-prompt-v1/images/source08-point00-crop.png" width="260" alt="Actual model input"> | model: <code>5</code> | 5 |

Source: [analysis/hpc-global-local-original-prompt-v1/global-local-original-prompt-41069415/responses.jsonl](analysis/hpc-global-local-original-prompt-v1/global-local-original-prompt-41069415/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Next step — Independent validation, then numerical reading (proposed)

Meeting statement: “Our best observed configuration is the joint-adapter model with a local crop and the original training prompt: 43/48 correct color choices. Adding the full map did not improve on that. Next we will freeze this configuration and test it on fresh map sources before making broader claims or designing a new architecture.”

Freeze adapter weights, crop rule, prompt, processor settings, swatch construction and scoring before selecting new evaluation examples. Compare the unchanged base model and saved joint adapter on identical fresh-source full maps and crops, with no training or prompt tuning on the new evaluation set. Report accuracy, completion, paired changes and source-level results. Current test sources have been inspected repeatedly; this proposed evaluation must use sources outside the existing training/development/test groups. Keep any new development sources separate from final evaluation.

If that improvement holds, extend from six-choice color matching to extracting numerical values using a verified color legend. Validate the rendered map/legend/value references first. This is a new task and needs its own frozen protocol; current color-choice accuracy is not numerical-reading accuracy. Consider learned global/local fusion only if a task requiring both local detail and global legend context shows a benefit over simpler crop-based baselines. No new evaluation has been run yet.

## Repository artifacts

Experiment scripts, frozen diagnostic/training inputs, raw model responses, training logs, scores and chart scripts are versioned. Large model-weight files (`*.safetensors`, `*.pt`, `*.pth`) and archived bundles are kept locally/HPC and excluded from Git. Links to saved adapter paths above describe local artifacts; adapter configuration and recorded weight hashes remain available in the run folders for provenance. The Git repository does not contain the trained weight files.

## Current working conclusion (2026-11-07)

> On these examples, the model's color-matching performance drops substantially when the target color is embedded in marked map imagery, suggesting difficulty extracting task-relevant visual information.

The model selected the correct swatch on 27/32 plain patches (84.375%), 12/32 enlarged crops (37.5%), and 6/32 full maps (18.75%) in the common-prompt run. Basic matching of large isolated colors often works; finding and reading the relevant color within map imagery is harder. “Presentation interference” is a working description, not evidence that numerical noise was injected into the model. Nearby colors, marker interference, resizing and target size remain possible contributors; these experiments do not isolate one cause or prove an internal mechanism.

### Suggested next experiment — Context masking (not run)

Compare each enlarged map crop with a version that retains the exact same marked central region and replaces only the surrounding crop pixels with neutral gray. Keep target position, target size, ring, six swatches, canvas, prompt and model fixed. Predetermine the retained-region size before inference, verify it contains the entire marker and that all retained pixels are identical, and retain every point regardless of model output.

Primary question: does suppressing surrounding map detail improve target-color matching? Report paired accuracy changes and completion, with development separate. Masking changes context and its boundary/contrast, so an improvement supports the masking intervention rather than uniquely proving attention noise. First use the existing examples for development; freeze the intervention and evaluate it on fresh map sources before claiming generalization. This is a proposed follow-up, not a completed result.

## Earlier synthetic experiment: structured-extraction fine-tuning

**Completed pilot:** exact held-out A−B bounds improved from **7/48 to 36/48**, and endpoint MAE on the same 34 valid cases fell from **4.50 to 0.44**. Valid representations improved from 34/48 to 48/48. [Results and limits](analysis/hpc-sft-v1/results.md).

The LoRA pilot trains the VLM to predict displayed A/B bases, finite offset domains and shared/separate variable identities. The calculator is fixed. Base model weights and the visual encoder are frozen; only language attention adapters are trained.

The verified new corpus has **64 training, 8 development and 16 held-out test sources**, each with clear/shared/independent conditions: 192/24/48 examples. Fields do not cross splits; previously inspected fields are excluded. Larger legend/rule/marker text makes this a new readable layout, so the unchanged model is evaluated on the exact same new figures.

[Training protocol](analysis/hpc-sft-v1/protocol.json) · [Method, masking and split details](docs/sft-pilot.md) · [HPC submission](analysis/hpc-sft-v1/submission.json)

One fixed epoch, LoRA rank 8, batch 1, accumulation 4, learning rate 1e-4: 48 optimizer updates. Assistant-only labels are checked after image-token expansion. No quantization, no checkpoint selection on test results. A two-example gradient/memory/save-reload smoke test uses development images only; the full pilot starts fresh if it passes.

```bash
python scripts/prepare_sft.py --validate experiments/structured-sft-v1
python scripts/sft_pilot.py --output runs/sft-check --smoke
python scripts/sft_pilot.py --output runs/sft-pilot
python scripts/sft_pilot.py --evaluate runs/sft-pilot --output analysis/sft-pilot
```

HPC entry points: `slurm/run_sft_smoke.sbatch` and `slurm/run_sft_pilot.sbatch`, with `VLM_EXPERIMENT_ROOT` pointing at the frozen snapshot. The pinned PEFT dependency is installed separately under scratch. The full job uses one A5000 and has a 90-minute limit, including unchanged-model inference, training, adapter save/reload, matched test inference and scoring.

Report representation validity, base-reading MAE, offset/sharing correctness, interval endpoint MAE, exact counts and matched-valid deltas. Test evaluation has **16 source groups**, not 144 independent answers. This is a small same-renderer pilot, not evidence of natural visual ambiguity, new-rule generalization, novelty or calibrated uncertainty.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `test-000-22db5b85e7a0-clear` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Image 1 is the clean figure with its legend and numerical rules. Image 2 is the same figure with A/B pointer marks. A/B are at the centers of the gaps in those marks. Read the displayed colors and the written rules. Extract one reusable numerical representation, without calculating any final answers. Return only a JSON object with exactly two keys: "values" and "offsets". "values" has exactly keys "A" and "B". Each has exactly "base" (the displayed numerical value) and "offset" (an offset variable name). "offsets" maps each used variable name to a list of every permitted numerical offset value. Reuse the SAME variable name when the rules specify one shared offset. Use DIFFERENT names for separate offsets. A known offset has a one-element list. Do not include unused variables. A value means base plus its named offset. Distinct named offsets vary independently. Example of the JSON shape, with placeholders to replace: {"values":{"A":{"base":number,"offset":"name1"},"B":{"base":number,"offset":"name2"}},"offsets":{"name1":[numbers],"name2":[numbers]}}. If a shared name is used, include it only once in offsets. If unreadable, return null. Do not explain.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| clear | <img src="experiments/structured-sft-v1/images/test-000-22db5b85e7a0-clear-clean.png" width="260" alt="Actual model input"><br><img src="experiments/structured-sft-v1/images/test-000-22db5b85e7a0-clear-marked.png" width="260" alt="Actual model input"> | base: <code>{&quot;values&quot;:{&quot;A&quot;:{&quot;base&quot;:10,&quot;offset&quot;:&quot;offsetA&quot;},&quot;B&quot;:{&quot;base&quot;:10,&quot;offset&quot;:&quot;offsetB&quot;}},&quot;offsets&quot;:{&quot;offsetA&quot;:[10],&quot;offsetB&quot;:[10]}}</code><br>adapted: <code>{&quot;values&quot;:{&quot;A&quot;:{&quot;base&quot;:7,&quot;offset&quot;:&quot;s_A&quot;},&quot;B&quot;:{&quot;base&quot;:7,&quot;offset&quot;:&quot;s_B&quot;}},&quot;offsets&quot;:{&quot;s_A&quot;:[10],&quot;s_B&quot;:[10]}}</code> | {&quot;values&quot;:{&quot;A&quot;:{&quot;base&quot;:6,&quot;offset&quot;:&quot;s_A&quot;},&quot;B&quot;:{&quot;base&quot;:6,&quot;offset&quot;:&quot;s_B&quot;}},&quot;offsets&quot;:{&quot;s_A&quot;:[10],&quot;s_B&quot;:[10]}} |

Source: [analysis/hpc-sft-v1/sft-pilot-40773765/responses.jsonl](analysis/hpc-sft-v1/sft-pilot-40773765/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Completed evidence

- [Prompted representation prototype](analysis/hpc-structured-v1/results.md): exact-text inputs 54/54 exact bounds; image results mixed. No weights were trained in that earlier experiment.
- [Arithmetic sanity test](analysis/hpc-arithmetic-v1/results.md): direct subtraction 20/20, interval subtraction 20/20, numerical definitions 8/20.
- [Component diagnostics](analysis/hpc-component-v1/results.md): both visual reading and composite text reasoning fail in the original setup.
- [Previous instructions](docs/archived-structured-prototype-workflow.md).

Older ILAMB labels remain unvalidated and blocked from new inference by default. Raw archived results are preserved.


<!-- BEGIN OLDER EXAMPLES -->
### Earlier synthetic input/output examples

**Component diagnostics — saved development example**

<img src="experiments/component-diagnostics-v1/images/source-001-clean_image.png" width="320" alt="Actual supplied image">

<img src="experiments/component-diagnostics-v1/images/source-001-image.png" width="320" alt="Actual supplied image">

<details><summary>Saved prompt / rendered input</summary>

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>Image 1 is the clean figure and its color legend. Image 2 shows the same figure with A/B pointer marks. Read the displayed color-coded number v at A, at the center of the gap in its pointer mark, using the legend. Return only {"answer": number}, or {"answer": null} if unreadable. Return the displayed legend number only. Do not explain.<|im_end|>
<|im_start|>assistant

```
</details>

Actual model output:

```text
6
```

[Raw record](analysis/hpc-component-v1/components-40743850/source-001/responses.jsonl)

**Structured representation prototype — saved development example**

<img src="experiments/controlled-v1/clean/source-001-clear.png" width="320" alt="Actual supplied image">

<img src="experiments/controlled-v1/points/source-001-clear-pair-000.png" width="320" alt="Actual supplied image">

<details><summary>Saved prompt / rendered input</summary>

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>Image 1 is the clean figure with its legend and numerical rules. Image 2 is the same figure with A/B pointer marks. A/B are at the centers of the gaps in those marks. Read the displayed colors and the written rules. Extract one reusable numerical representation, without calculating any final answers. Return only a JSON object with exactly two keys: "values" and "offsets". "values" has exactly keys "A" and "B". Each has exactly "base" (the displayed numerical value) and "offset" (an offset variable name). "offsets" maps each used variable name to a list of every permitted numerical offset value. Reuse the SAME variable name when the rules specify one shared offset. Use DIFFERENT names for separate offsets. A known offset has a one-element list. Do not include unused variables. A value means base plus its named offset. Distinct named offsets vary independently. Example of the JSON shape, with placeholders to replace: {"values":{"A":{"base":number,"offset":"name1"},"B":{"base":number,"offset":"name2"}},"offsets":{"name1":[numbers],"name2":[numbers]}}. If a shared name is used, include it only once in offsets. If unreadable, return null. Do not explain.<|im_end|>
<|im_start|>assistant

```
</details>

Actual model output:

```text
```json
{
  "values": {
    "A": {
      "base": 6,
      "offset": "offset1"
    },
    "B": {
      "base": 8,
      "offset": "offset2"
    }
  },
  "offsets": {
    "offset1": [20, 10],
    "offset2": [20]
  }
}
```
```

[Raw record](analysis/hpc-structured-v1/structured-40767716/source-001/responses.jsonl)

**Arithmetic sanity — saved development example**

Text-only task; no image was supplied.

<details><summary>Saved prompt / rendered input</summary>

```text
What is (14) minus (12)? Return only one number. Do not explain.
```
</details>

Actual model output:

```text
2
```

[Raw record](analysis/hpc-arithmetic-v1/arithmetic-40744514/responses.jsonl)

<!-- END OLDER EXAMPLES -->

## Checks

```bash
python -m unittest discover -s tests -v
bash -n slurm/run_sft_smoke.sbatch
bash -n slurm/run_sft_pilot.sbatch
```

CPU checks use `requirements/data.txt` and `requirements/plot.txt`; GPU training requires the pinned inference stack and PEFT 0.17.1. Source/group leakage, oracle bounds, target visibility, safe structured execution and assistant-only masking are tested. Real GPU gradient/memory/reload checks occur in the gated smoke job.

## Meeting follow-up — Controlled presentation factors (completed)

Following November 9 feedback, prepare six cases separating surrounding-context masking, centered-region size and processor resolution. Same base model and prompt; 48 reused test points plus two dev controls, 300 calls. Target RGB and choice-panel invariants verified. This is exploratory; fresh-source confirmation remains separate. Submitted as HPC job **41320736** from a frozen snapshot; scoring/split checks passed. Moved the pending job to the authorized `ac_keenan` A5000 allocation with a 30-minute limit for an earlier slot; experiment/model unchanged. Results are reported below. [Protocol](docs/presentation-factors-protocol.md) · [Script](scripts/presentation_factors.py).

Presentation-factor retry: job 41320736 failed before inference because its launcher used the wrong working directory. Corrected the snapshot/environment paths and added file checks. Retry **41351229** submitted on the original fc_keenan A40 allocation; ac_keenan rejected requests for insufficient service units. Results are reported below.

### Controlled presentation-factor results — job 41351229

All 300 responses downloaded, valid, and locally rescored with an identical summary. Unchanged base model; same original prompt and choices. 48 reused test points from three source groups; two development controls are separate.

| Condition | Correct / 48 | Accuracy | Visual tokens | Mean generation time |
|---|---:|---:|---:|---:|
| Full map, low resolution | 10 | 20.8% | 154 | 0.118 s |
| Full map, baseline | 16 | 33.3% | 616 | 0.274 s |
| Full map, high resolution | 13 | 27.1% | 2,610 | 0.943 s |
| Surroundings masked, native target position | 9 | 18.75% | 616 | 0.272 s |
| Small centered marked region | 9 | 18.75% | 616 | 0.273 s |
| Large centered marked region | 20 | 41.7% | 616 | 0.272 s |

![Surrounding-context comparison](analysis/hpc-presentation-factors-v1/context.png)

![Target-region scale comparison](analysis/hpc-presentation-factors-v1/target_size.png)

![Resolution and token trade-off](analysis/hpc-presentation-factors-v1/resolution_tokens.png)

**Interpretation:** enlarging the marked region on a fixed neutral background improved accuracy by 11/48 (+22.9 percentage points) at the same visual-token budget. Masking surrounding map detail instead reduced accuracy by 7/48. These results do not support a simple “surrounding information is noise” explanation. Full-map baseline resolution outperformed both low and high settings, so more tokens did not monotonically improve performance. Target-region scale is a promising practical intervention on these examples; it is not proof of a single internal mechanism. Enlargement also changes the marker scale and uniform-target coverage. Mask boundaries and contrast change when context is removed. Timing is descriptive, not end-to-end latency.

[Raw measurements](analysis/hpc-presentation-factors-v1/presentation-factors-41351229/responses.jsonl) · [Scored answers](analysis/hpc-presentation-factors-v1/presentation-factors-41351229/answers.csv) · [Summary](analysis/hpc-presentation-factors-v1/presentation-factors-41351229/summary.json) · [Paired contrasts](analysis/hpc-presentation-factors-v1/paired_contrasts.json) · [Matplotlib script](scripts/plot_presentation_factors.py).

This is exploratory reused data, not independent confirmation. Next: freeze a target-enlargement policy and validate it on fresh source groups, rather than infer a novel architecture from these points.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full_high | <img src="experiments/presentation-factors-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| masked | <img src="experiments/presentation-factors-v1/images/source08-point00-masked.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| small_centered | <img src="experiments/presentation-factors-v1/images/source08-point00-small_centered.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| large_centered | <img src="experiments/presentation-factors-v1/images/source08-point00-large_centered.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full_low | <img src="experiments/presentation-factors-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full_baseline | <img src="experiments/presentation-factors-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |

Source: [analysis/hpc-presentation-factors-v1/presentation-factors-41351229/responses.jsonl](analysis/hpc-presentation-factors-v1/presentation-factors-41351229/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Fixed-zoom validation on new source groups (completed)

Job **41352264** evaluates the unchanged base and saved joint adapter on full maps and fixed 5x nearest-neighbor crops. Same original prompt, six swatches and baseline processor settings. Eight source groups / 64 points / 256 calls; no training or tuning on these outputs. Groups are new benchmark-source pages excluded from every earlier local manifest/alignment (27 groups audited); product names may recur across different variables. Exact original-map hashes are also checked. This is not a claim about pretrained-model exposure.

Collection v1 exact-height admission failed; v2 padding-only admission still could not obtain eight groups with sixteen widely separated points. Before any inference, v3 fixed eight points/group with sixteen-pixel separation, retaining stability and grid-boundary checks. All failed collection logs remain preserved. Compatible 750-wide maps of height 300..375 are padded without resampling. Crop scale, prompt, model and choice construction stay fixed; report this source/layout eligibility restriction with results.

Verified eight unique map hashes, no earlier source-group overlap, all 64 center RGB targets and paired swatch panels. Earlier collection attempts generated no model outputs. Primary contrast is within-model zoom versus full-map accuracy, with eight source-level results and paired point changes. Results are reported below.

[Protocol](docs/fresh-zoom-validation-protocol.md) · [Collection plan](experiments/fresh-zoom-v3/collection_plan.json) · [Input manifest](experiments/fresh-zoom-v3/manifest.json) · [Frozen model/zoom settings](experiments/fresh-zoom-v3/frozen_protocol.json) · [Submission](analysis/hpc-fresh-zoom-v3/submission.json).

### Fresh-source results — job 41352264

All 256 successful responses downloaded and scores reproduced locally. Same 64 points from eight new source groups; unchanged weights, choices and prompt. No training or response-based tuning on this set.

| Model | Full map | Fixed 5x zoom |
|---|---:|---:|
| Base | 7/64 — 10.94% | 23/64 — 35.94% |
| Saved joint adapter | 28/64 — 43.75% | 49/64 — 76.56% |

Zoom gains persisted on the new-source sample: +25 percentage points for base and +32.81 points for joint. The joint+zoom configuration still missed 15/64. Source/layout eligibility, stable colored-patch sampling and pre-inference admission revisions limit the claim; this is color-choice matching, not numerical legend reading or geolocation.

[Raw responses](analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/responses.jsonl) · [Scored answers](analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/answers.csv) · [Paired view comparison](analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/paired_answers.csv) · [Source-level summary](analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/summary.json).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `candidate-74efca802731-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full | <img src="experiments/fresh-zoom-v3/images/candidate-74efca802731-point00-full.png" width="260" alt="Actual model input"> | base: <code>4</code><br>joint: <code>1</code> | 1 |
| crop | <img src="experiments/fresh-zoom-v3/images/candidate-74efca802731-point00-crop.png" width="260" alt="Actual model input"> | base: <code>4</code><br>joint: <code>1</code> | 1 |

Source: [analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/responses.jsonl](analysis/hpc-fresh-zoom-v3/fresh-zoom-41352264/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Expanded factor comparison (completed)

Job **41366118**, 650 calls on 48 reused test points and two dev controls. Compare color matching at four marked-region scales (1x,3x,4x,5x), four visible-context levels (65/129/257-pixel neighborhoods/full map), and low/baseline/high processor resolution. Separately evaluate fixed-grid localization at those three resolutions. Original model weights unchanged; no training. Hold choices, prompt and pixels fixed within each intervention as specified. Context masks also change boundary contrast; scale also changes marker size. These are intervention effects, not direct internal-noise measurements. Finer/coarser grids clipped to map support are not part of this run. Results are reported below.

[Protocol](docs/factor-sweep-protocol.md) · [Script](scripts/factor_sweep.py) · [Submission](analysis/hpc-factor-sweep-v1/submission.json).

### Factor-sweep results — 41366118

All 650 responses valid, downloaded and locally rescored identically. Same 48 exploratory test points, unchanged base model.

| Factor | Levels | Correct / 48 |
|---|---|---|
| Target scale on fixed gray background | 1x / 3x / 4x / 5x | 9 / 22 / 19 / 20 |
| Native-position visible context | 65 / 129 / 257-pixel neighborhood / full | 9 / 9 / 11 / 16 |
| Full-map color processing resolution | Low / baseline / high | 10 / 16 / 13 |
| Fixed-grid localization resolution | Low / baseline / high | 26 / 40 / 38 |

![Target enlargement accuracy](analysis/hpc-factor-sweep-v1/target_scale.png)

![Visible map context accuracy](analysis/hpc-factor-sweep-v1/visible_context.png)

![Color matching by processing resolution](analysis/hpc-factor-sweep-v1/color_resolution.png)

![Grid localization by processing resolution](analysis/hpc-factor-sweep-v1/localization_resolution.png)

Charts use only the 48 test points. Target-scale conditions center the same region on gray; context conditions preserve its native position, with windows clipped to map bounds. Both use 616 visual tokens. Resolution conditions resize the same full-map PNG; they do not regrid the underlying data. Reproduce all four charts with `python scripts/plot_factor_sweep.py` ([plotting script](scripts/plot_factor_sweep.py)).

Enlargement improved color matching but gains were not monotonic. Masking context did not beat the full map. Baseline resolution outperformed high resolution for both tasks on this set; more tokens did not guarantee higher accuracy. Three-fold scale was best among tested scales, but these inspected exploratory points cannot establish a universal optimum. Grid granularity was unchanged. [Raw/scored answers](analysis/hpc-factor-sweep-v1/factor-sweep-41366118/answers.csv).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `source08-point00` (test).** Illustrative input and raw output, not an aggregate result or a selected success.

> Which numbered color swatch at the bottom best matches the target color in the upper part of the image? If a circular marker is present, the target is the underlying map color at its CENTER, not the marker outline or grid lines. Otherwise, the target is the large plain colored square. Return only one digit from 1 to 6. Do not read numerical map values or report the grid cell.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full_high | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| masked | <img src="experiments/factor-sweep-v1/images/source08-point00-masked.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| small_centered | <img src="experiments/factor-sweep-v1/images/source08-point00-small_centered.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| large_centered | <img src="experiments/factor-sweep-v1/images/source08-point00-large_centered.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| size_3x | <img src="experiments/factor-sweep-v1/images/source08-point00-size_3x.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| size_4x | <img src="experiments/factor-sweep-v1/images/source08-point00-size_4x.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| context_129 | <img src="experiments/factor-sweep-v1/images/source08-point00-context_129.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| context_257 | <img src="experiments/factor-sweep-v1/images/source08-point00-context_257.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| location_low | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>C3</code> | C3 |
| location_baseline | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>C3</code> | C3 |
| location_high | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>B3</code> | C3 |
| full_low | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |
| full_baseline | <img src="experiments/factor-sweep-v1/images/source08-point00-full.png" width="260" alt="Actual model input"> | model: <code>3</code> | 5 |

Source: [analysis/hpc-factor-sweep-v1/factor-sweep-41366118/responses.jsonl](analysis/hpc-factor-sweep-v1/factor-sweep-41366118/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Numerical legend-reading sanity test (completed)

Job **41367688** tests base and saved joint adapter on 24 new SYNTHETIC fields with known discrete values 10,20,30,40,50,60 and an exact labeled six-color legend. Full map and fixed 5x nearest-neighbor crop, same prompt and choices/legend, 96 inference calls, no training. Values/center pixels/legend panels verified. Report exact numeric accuracy, completion and valid-answer MAE. Numerical-equivalence scoring (e.g. 10 and 10.0) verified. This is an initial discrete-value controlled test, not continuous numerical interpolation, real-map validation, or a fine-tuned numerical-reading claim. Results are reported below. [Builder](scripts/prepare_numerical_reading.py) · [Evaluator](scripts/evaluate_numerical_reading.py) · [Examples](experiments/numerical-reading-v1/preview.html).

### Numerical-reading results — 41367688

All 96 responses downloaded and valid, with locally reproduced scores. On 24 synthetic fields: base full 2/24 (8.3%), MAE 19.79; base crop 3/24 (12.5%), MAE 23.75; joint full 4/24 (16.7%), MAE 18.75; joint crop 4/24 (16.7%), MAE 25.00. Values are discrete 10..60 in steps of ten. The color-choice gains did not establish successful transfer to this numerical-reading task. This also changes renderer, palette, prompt and answer vocabulary; it does not isolate an internal arithmetic or legend-reading defect. The joint adapter was trained on option digits, not numerical extraction. [Raw/scored answers](analysis/hpc-numerical-reading-v1/numerical-reading-41367688/answers.csv).

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Saved example — `field00` (development/source example).** Illustrative input and raw output, not an aggregate result or a selected success.

> Read the numerical value at the CENTER of the red circular marker using the color legend. Each cell has exactly one of the six values labeled on the legend. Return only the numerical value, with no explanation. Ignore the marker outline color.

| Condition | Actual input image(s) | Raw model output | Reference |
|---|---|---|---|
| full | <img src="experiments/numerical-reading-v1/images/field00-full.png" width="260" alt="Actual model input"> | base: <code>50</code><br>joint: <code>50</code> | 40 |
| crop | <img src="experiments/numerical-reading-v1/images/field00-crop.png" width="260" alt="Actual model input"> | base: <code>40</code><br>joint: <code>60</code> | 40 |

Source: [analysis/hpc-numerical-reading-v1/numerical-reading-41367688/responses.jsonl](analysis/hpc-numerical-reading-v1/numerical-reading-41367688/responses.jsonl)

<!-- END SAVED EXAMPLES -->

## Numerical-reading collapse diagnostic (submitted)

Job **41389024**, 96 calls: both base and saved joint adapter see original and relabeled versions of the same 24 synthetic crops. Only legend number labels change; all pixels above y=590 including swatches, point colors and rings are verified identical. Original labels 10,20,30,40,50,60 become 20,30,40,50,60,10, so red now labels 10 instead of 60. Reference answers update accordingly. Prompt/model/settings fixed; no training. Numerical scoring fixture passed. If output stays 60, that supports fixed-output behavior; if it follows red's new label, that supports a red-swatch association but does not uniquely establish copying the marker outline. Label reordering also changes learned legend-order expectations. Results pending.

<!-- BEGIN SAVED EXAMPLES -->
### Representative saved inputs and outputs

**Representative input (not a model result):** this run has no locally downloaded raw output yet.

<img src="experiments/legend-label-check-v1/images/field00-original.png" width="360" alt="Prepared input">

No model output is shown or invented.

<!-- END SAVED EXAMPLES -->


## Continuous-value evaluation — job 41529545 (completed)

Job **41529545** finished in 35m11s with exit code 0 (A40, frozen snapshot `submissions/continuous-value-v1`). The model was base Qwen2.5-VL-7B-Instruct with no training. There were 3,800 calls: 380 held-out land points from 19 source groups, times ten paired conditions. The prompt, rendering and conditions are those in the [protocol](docs/continuous-value-protocol.md), unchanged since the pilot. This is a new numerical task with a new renderer, legend and prompt, so compare conditions within this table rather than against the earlier color-choice accuracies.

**Validation.** The job made 3,800 unique calls, matching the test split exactly, with no development source groups. Every call has status `ok` and a finite numeric answer. Visual tokens were 154, 616 and 2,610 for full low, baseline and high, and 616 for every crop and context condition. Downloaded files match their HPC SHA-256 hashes, and the script and manifest hashes match the frozen values. A local rescore with the frozen scorer reproduces the HPC `answers.csv`, `summary.json` and `paired_contrasts.json` exactly. A separately written parser and MAE calculation agrees as well. [Validation report](analysis/hpc-continuous-value-v1/evaluation-validation.json) · [Validator](scripts/validate_continuous_value.py).

| Condition | Valid / total | Source-equal normalized MAE (lower is better) |
|---|---|---|
| Full map, low (154 tokens) | 380 / 380 | 0.304 |
| Full map, baseline (616 tokens) | 380 / 380 | 0.285 |
| Full map, high (2,610 tokens) | 380 / 380 | 0.278 |
| Centered crop 1× / 3× / 4× / 5× | 380 / 380 each | 0.240 / 0.240 / 0.239 / 0.239 |
| Native-position context 65 / 129 / 257 | 380 / 380 each | 0.262 / 0.273 / 0.267 |
| *Constant: always answer the colorbar midpoint* | — | *0.240* |

Normalized MAE is the absolute error divided by the map's colorbar range. It is averaged within each source group, then equally across the 19 groups. Paired differences, valid on both sides, average within each group first; the 95% intervals are descriptive bootstraps over source groups:
- Low minus baseline resolution: +0.018 [0.005, 0.033].
- High minus baseline: −0.007 [−0.024, 0.012].
- 65×65 context minus full map: −0.023 [−0.041, −0.008].
- 5× minus 1× scale: −0.001 [−0.003, 0.000].

[Paired contrasts](analysis/hpc-continuous-value-v1/continuous-value-41529545/paired_contrasts.json).

![Continuous value: target enlargement](analysis/hpc-continuous-value-v1/continuous_value_scale.png)

![Continuous value: visible context](analysis/hpc-continuous-value-v1/continuous_value_context.png)

![Continuous value: processing resolution](analysis/hpc-continuous-value-v1/continuous_value_resolution.png)

![Continuous value: prediction vs truth](analysis/hpc-continuous-value-v1/continuous_value_scatter.png)

These are numerical-error charts, not the earlier accuracy charts. The dashed line is a constant answer, not a model. Reproduce them with `python scripts/plot_continuous_value.py --run analysis/hpc-continuous-value-v1/continuous-value-41529545` ([plotting script](scripts/plot_continuous_value.py)).

**What the raw answers show.** Predictions do not follow the true value within a map. The median per-map Spearman correlation between prediction and truth is about 0 (−0.03 to 0.05) in every full-map and context condition. Almost every answer is one of the five tick labels printed on the colorbar: 351–371 of 380 in each full-map and context condition, and 379–380 of 380 in each crop condition. They are usually the middle label (50%) or the fourth (75%), as the scatter plot shows.
- **Crop conditions:** at 1× and 3× the model gave exactly one answer per map (19 distinct answers for 19 maps). At 1× it was the middle tick label for all 380 points, and at 5× for 377. 1× and 3× matched on 380 of 380 points, and 1× and 5× on 377. Their MAE therefore equals the midpoint constant almost exactly, rather than reflecting better reading of enlarged pixels.
- **Full-map and context conditions:** these more often answered the 75% tick, which raised error because true values lean toward the low end of the colorbar (median reference at 0.40 of the range). Full baseline beat the midpoint constant on only 2 of 19 maps.

The low-resolution and context differences above are statistically consistent but small. They mainly reflect which tick label the model defaults to, not more accurate reading.

**Input check.** The behavior is not a rendering bug. Every point has its own image in every condition, all 20 per map. The marker sits at the image center, and the pixel under it matches the reference color. In the two 5× inputs below from one map (precipitation, colorbar 0.02–20.1 mm d⁻¹), both targets are visibly dark purple, near the low end. True values are 1.99 (left) and 4.41 (right). The model answered `10.1`, the middle tick label, for both, at 5× and on the full map.

![Two scale_5x inputs from one map; the model answered 10.1 for both](analysis/hpc-continuous-value-v1/continuous_value_example_pair.png)

**Is the model estimating and then rounding to the nearest tick?** No. If it were, the tick it answers would usually be the one nearest the true value. For answers that equal a tick label, the table compares the tick nearest the truth (rows) with the tick the model gave (columns), for the full map at baseline resolution:

| Tick nearest true value ↓ / model answered → | 0 (min) | 1 | 2 (middle) | 3 | 4 (max) |
|---|---|---|---|---|---|
| 0 (min) | **0** | 11 | 39 | 28 | 1 |
| 1 | 0 | **16** | 43 | 40 | 0 |
| 2 (middle) | 0 | 13 | **29** | 53 | 0 |
| 3 | 0 | 6 | 32 | **40** | 0 |
| 4 (max) | 0 | 0 | 4 | **1** | 0 |

Every row has roughly the same distribution, mostly the middle or fourth tick, whatever the true value. For the 79 points nearest the lowest tick, the model never answered the lowest tick. It matched the nearest tick on 85 of 356 on-tick answers. The expected number is 87.5 if it picked ticks at its usual overall rates while ignoring the image. Every condition is close to that chance level, for example 5× scale 103 vs 101.9, high resolution 89 vs 93.7, and context 65 108 vs 96.0.

An answer counts as on-tick when it equals a tick's printed label, which is rounded to three significant figures, or its exact value. An earlier draft of this analysis compared answers only with the exact values and undercounted copied labels, for example `10.1` printed for 10.0756. The tick choice is effectively independent of the target's color. This rules out rounding of a correct estimate in the final answer. It does not rule out an estimate the model forms but never uses. [Tick analysis](analysis/hpc-continuous-value-v1/tick_analysis.json) · [Script](scripts/continuous_value_tick_analysis.py).

**Next diagnostic (completed).** On the two development maps only, compare three things: a plain target-color patch next to the same colorbar, a prompt asking for the position along the colorbar (0–1), and a step-by-step prompt that asks for the target color before the value. The goal is to find which step fails: locating the target, matching its color to the colorbar, or converting that position to a number. Any prompt chosen from this would get a new versioned protocol and a single frozen run on the held-out maps. Submitted November 19, 2026 as HPC job **41574481** (360 calls). It completed the same day; see [Continuous-value diagnostic](#continuous-value-diagnostic--job-41574481-completed). [Submission record](analysis/hpc-continuous-value-diagnostic-v1/submission.json). The patch inputs use 20 evenly spaced colorbar colors per development map, because the development points cluster at the dark end. [Protocol](docs/continuous-value-diagnostic-protocol.md) · [Script](scripts/continuous_value_diagnostic.py) · [Launcher](slurm/run_continuous_value_diagnostic.sbatch).

**Limitations.**
- The 19 source groups can share scientific products or model outputs.
- Points were sampled uniformly over eligible pixels, not balanced by value.
- Full-range colorbars compress typical values when a map has outliers, and PNG color quantization limits precision.
- These are behavioral results under one prompt. They do not identify an internal cause, such as an encoder bottleneck or attention failure.
- The source target was 30 groups; only 21 were available (2 development, 19 evaluation).

[Raw responses](analysis/hpc-continuous-value-v1/continuous-value-41529545/responses.jsonl) · [Scored answers](analysis/hpc-continuous-value-v1/continuous-value-41529545/answers.csv) · [Summary](analysis/hpc-continuous-value-v1/continuous-value-41529545/summary.json) · [Untouched HPC summaries](analysis/hpc-continuous-value-v1/continuous-value-41529545/hpc-original/) · [Submission](analysis/hpc-continuous-value-v1/evaluation-submission.json).

### Representative saved input and output

**`source02-point00`** is the first held-out point in sorted order, chosen in advance and not for its outcome. Source: ILAMB CRU4.02 diurnal temperature range, in K. Colorbar 0.733–21.474, ticks 0.73 / 5.92 / 11.10 / 16.29 / 21.47. Reference value **10.27**.

| Condition | Actual input image | Raw model output |
|---|---|---|
| full_low / full_baseline | <img src="experiments/continuous-value-v1/images/source02-point00-full.png" width="260" alt="Actual model input"> | <code>16.3</code> / <code>16.3</code> |
| full_high | (same image as above) | <code>11.1</code> |
| scale_1x | <img src="experiments/continuous-value-v1/images/source02-point00-scale_1x.png" width="260" alt="Actual model input"> | <code>11.1</code> |
| scale_5x | <img src="experiments/continuous-value-v1/images/source02-point00-scale_5x.png" width="260" alt="Actual model input"> | <code>11.1</code> |
| context_65 | <img src="experiments/continuous-value-v1/images/source02-point00-context_65.png" width="260" alt="Actual model input"> | <code>11.1</code> |

The 3×, 4×, 129 and 257 conditions also answered `11.1`. Every answer here is a rounded tick label. The true value falls near the middle tick, so the midpoint answer happens to be close for this point.

## Continuous-value diagnostic — job 41574481 (completed)

Run November 19, 2026, on the two **development** maps only (both biomass, kg m⁻²). No held-out point was used. The design and the rule for "tracks the target" were fixed before running: [Protocol](docs/continuous-value-diagnostic-protocol.md). It took 7m19s on one A40.

**Inputs.** The v1 full map and 5× crop images (unchanged) for the 40 development points, and 40 plain-color patches. The patches show 20 evenly spaced colorbar colors per map in the crop area, with no marker or map, next to the same labeled colorbar. **Prompts:** *value* (the frozen v1 prompt), *position* (where the color lies along the colorbar, 0 at the left end to 1 at the right end), and *steps* (`Color:`, `Position:`, `Value:` lines). This gives 9 conditions × 40 = 360 calls.

**Validation.** The 360 responses have 360 unique IDs that match the manifest. All 360 have status `ok` and 616 visual tokens. The script and manifest hashes match the submission record. All 5 downloaded files match their HPC SHA-256 checksums. The local rescore gives a summary and answer table that are byte-identical to the HPC ones, and all 360 answers parsed. [Validation inputs](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/hpc-sha256.txt).

**Results.** Every answer is converted to a colorbar position (0–1). Spearman is computed within each map. A condition tracks the target if Spearman ≥ 0.5 in both maps and its error is below always answering 0.5.

| Input | Prompt | Spearman (map 0 / map 1) | Position MAE | Always 0.5 | Answer is a tick | Tracks |
|---|---|---|---|---|---|---|
| Full map | value | −0.16 / 0.12 | 0.486 | 0.411 | 40/40 | no |
| Full map | position | −0.13 / −0.07 | 0.391 | 0.411 | 23/40 | no |
| Full map | steps (`Value:`) | −0.00 / −0.11 | 0.572 | 0.411 | 36/40 | no |
| 5× crop | value | constant / constant | 0.411 | 0.411 | 40/40 | no |
| 5× crop | position | 0.26 / 0.74 | 0.076 | 0.411 | 6/40 | no |
| 5× crop | steps (`Value:`) | constant / 0.58 | 0.187 | 0.411 | 40/40 | no |
| Plain patch | value | 0.85 / 0.69 | 0.169 | 0.250 | 39/40 | **yes** |
| Plain patch | position | **0.97 / 0.97** | **0.110** | 0.250 | 14/40 | **yes** |
| Plain patch | steps (`Value:`) | 0.92 / 0.91 | 0.115 | 0.250 | 40/40 | **yes** |

The `Position:` lines stated in the steps answers give similar results: full map −0.13 / −0.02, 5× crop −0.26 / 0.61 (MAE 0.141), patch 0.96 / 0.91 (MAE 0.112). "Constant" means every answer in that map was the same, so Spearman is undefined.

![Position MAE by input and prompt](analysis/hpc-continuous-value-diagnostic-v1/diagnostic_position_mae.png)

![Spearman by input and prompt](analysis/hpc-continuous-value-diagnostic-v1/diagnostic_spearman.png)

**What this shows.**
- **Reading a color off the colorbar works when the color is given alone.** On the plain patches, every prompt tracks the target. With the value prompt the model still answers a tick label 39 of 40 times, but it picks the nearest tick 21 times, against 10.8 expected if the choice ignored the color. In v1 the tick choice was at chance. The position prompt is the most accurate (Spearman 0.97 in both maps). Its answers are still coarse: for example, 0.75 for a patch at 0.52.
- **On the full map, no prompt tracks the target.** The answers sit high on the colorbar (median position 0.45–0.75), while the development points are near the dark end (median 0.017). In the steps answers the model often names a color that is not the target's. For `source00-point00`, the target is dark purple at position 0.017, and the model answered "greenish-yellow, 0.75".
- **On the 5× crop, the prompt matters.** The value prompt gave the middle tick label for every point (`16.7` for every point in map 0 and `13.1` in map 1). On the same images, the position prompt answered near the dark end (median 0.05) with error 0.076, much lower than 0.411. The steps answers mostly say "Dark purple, Position: 0.2". The crop misses the tracking rule only on Spearman in map 0 (0.26). Map 0's points all lie in the lowest 21% of the colorbar, and only 16 of 20 target colors are distinct, so there is little variation to rank. A low error on these points is also partly explained by always answering a dark-end position, which this rule does not separate out.

**Reading against the decision table.** The outcome is "patch tracks, map inputs do not". By the protocol, isolating the target in the map, not colorbar reading, is the failing step. One nuance: on the 5× crop, the position prompt gives answers near the right part of the colorbar, while the value prompt on the same image gives the middle label. Removing the printed labels as a ready answer appears to change the behavior on cropped inputs. These are behavioral results from 40 points on two maps of one product type. They do not establish an internal cause.

**Not decided by this run.** By the protocol's rule, no map prompt goes forward to the held-out maps. The protocol's limitations allow checking a map prompt that failed only because of low spread, such as 5× crop + position, on maps with more spread under a new versioned protocol. That would be a separate, new decision.

[Raw responses](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/responses.jsonl) · [Scored answers](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/answers.csv) · [Summary](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/summary.json) · [Untouched HPC outputs](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/hpc-original/) · [Log](analysis/hpc-continuous-value-diagnostic-v1/continuous-value-diagnostic-41574481/continuous-value-diagnostic-41574481.out) · [Submission](analysis/hpc-continuous-value-diagnostic-v1/submission.json) · [Plot script](scripts/plot_continuous_value_diagnostic.py).

### Representative saved inputs and outputs

These were chosen in advance by index, not for their outcome: the first development point (`source00-point00`), and the first and middle patches of map 0 (`patch00`, `patch10`). Map 0's colorbar runs 0–33.38 kg m⁻², with ticks printed 0 / 8.34 / 16.7 / 25 / 33.4.

| Input (true value, position) | Actual input image | value | position | steps |
|---|---|---|---|---|
| Full map, `source00-point00` (0.572, 0.017) | <img src="experiments/continuous-value-v1/images/source00-point00-full.png" width="240" alt="Actual model input"> | <code>25</code> | <code>0.75</code> | <code>Color: A shade of greenish-yellow / Position: 0.75 / Value: 25.0</code> |
| 5× crop, same point | <img src="experiments/continuous-value-v1/images/source00-point00-scale_5x.png" width="240" alt="Actual model input"> | <code>16.7</code> | <code>0.05</code> | <code>Color: Dark purple / Position: 0.2 / Value: 8.34</code> |
| Patch `source00-patch00` (0.836, 0.025) | <img src="experiments/continuous-value-diagnostic-v1/images/source00-patch00.png" width="240" alt="Actual model input"> | <code>16.7</code> | <code>0.05</code> | <code>Color: Dark purple / Position: 0.0 / Value: 0 kg m⁻²</code> |
| Patch `source00-patch10` (17.50, 0.524) | <img src="experiments/continuous-value-diagnostic-v1/images/source00-patch10.png" width="240" alt="Actual model input"> | <code>16.7</code> | <code>0.75</code> | <code>Color: Teal / Position: 0.75 / Value: 25</code> |

In the steps column, line breaks are shown as " / ".

## Continuous-value development set 2 — job 41624999 (completed)

**November 20, 2026.** The diagnostic used two maps whose points were nearly all at the dark end of the colorbar, so it could not settle whether the 5× crop with the position prompt really works. This run repeats the question on many more maps, still development only:

- **Maps:** 163 ILAMB global mean-state maps from 41 catalog source groups that continuous-value-v1 never used, up to 4 per group (seeded model shuffle). 21 site-based groups (FLUXNET2015, WRMC.BSRN) have no 2-D grid and were excluded automatically. The held-out v1 groups are excluded by construction. Rendering matches v1 pixel for pixel.
- **Points:** up to 2 land points per colorbar fifth per map: 1,479 points, spread [324, 318, 310, 293, 234] across the fifths.
- **Calls:** full-value, full-position, scale5-value and scale5-position on every point, plus patch-position on 5 plain-color patches per map. 6,731 calls in total.
- **Scoring fixed before running:** invalid answers count as an error of 1.0. Each source group is compared against its own best constant answer (the group's median true position). A condition **tracks the target** if the median group Spearman is at least 0.5 and its MAE beats that best constant. The protocol's decision table says which single condition, if any, goes on to a frozen run on the 380 held-out points.

All 9 script, launcher and manifest hashes and all 6,731 image hashes were verified on HPC before submission. The job completed in 50m20s. Validation: 6,731/6,731 unique IDs, all responses ok, all at 616 visual tokens; the 5 downloaded files match the HPC sha256; the local rescore is byte-identical to the HPC summary and answers.

**Results** (41 source groups weighted equally; brackets are source-group bootstrap 95% intervals):

| Condition | Median group Spearman | Groups ρ ≥ 0.5 | Position MAE | Best-constant MAE | MAE − best constant | Tracks |
|---|---|---|---|---|---|---|
| full-value | −0.01 [−0.07, 0.10] | 0% | 0.272 [0.260, 0.285] | 0.232 | +0.028 to +0.052 | no |
| full-position | −0.10 [−0.19, −0.01] | 0% | 0.315 [0.296, 0.333] | 0.232 | +0.065 to +0.100 | no |
| scale5-value | 0.05 [0.00, 0.07] | 0% | 0.240 [0.235, 0.245] | 0.232 | +0.002 to +0.013 | no |
| **scale5-position** | **0.64 [0.57, 0.74]** | 68% | **0.181 [0.168, 0.194]** | 0.232 | −0.062 to −0.040 | **yes** |
| patch-position | 0.94 [0.93, 0.96] | 100% | 0.101 [0.096, 0.107] | 0.240 | −0.144 to −0.133 | yes |

All answers were valid numbers. On-tick answers: full-value 1,320/1,479, scale5-value 1,435/1,479, scale5-position 496/1,479.

![Dev2 position MAE](analysis/hpc-continuous-value-dev2-v1/dev2_position_mae.png)

![Dev2 median answer by true colorbar fifth](analysis/hpc-continuous-value-dev2-v1/dev2_answer_by_fifth.png)

Median answered position by true colorbar fifth (MAE in parentheses):

| Condition | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| scale5-position | 0.25 (0.153) | 0.35 (0.126) | 0.45 (0.110) | 0.45 (0.226) | 0.50 (0.350) |
| full-position | 0.69 (0.471) | 0.45 (0.281) | 0.45 (0.211) | 0.45 (0.250) | 0.50 (0.363) |
| patch-position | 0.05 (0.078) | 0.45 (0.156) | 0.50 (0.080) | 0.60 (0.120) | 0.85 (0.071) |

**What this shows.**
- The two-map diagnostic's pattern holds on 163 maps. Plain colors are read along the whole colorbar. On the full map, neither prompt tracks the marked pixel. The value prompt mostly returns a tick label, and on the 5× crop it returns the middle tick almost every time.
- The 5× crop with the position prompt passes the pre-set rule on its own row: median ρ 0.64, and its MAE beats the best constant across the whole bootstrap interval.
- Its answers rise with the true position but are compressed: the median answer never goes above 0.5, so the brightest fifth is underestimated by 0.35 on average. The patch control reaches 0.85 there, so the compression is not in reading the colorbar alone.
- Six groups have ρ below 0.35 on scale5-position. The weakest are surface net longwave radiation (GEWEX.SRB), evaporative fraction (FLUXCOM) and albedo (CERES).

**Reading against the decision table.** "scale5-position tracks" → freeze the 5× crop with the position prompt, write a held-out protocol, and run it once on the 380 v1 held-out points, converting position to value with the colorbar limits. No held-out run has been prepared or submitted yet.

**Not decided by this run.** Whether the compression toward the middle can be fixed without tuning on held-out data. How values convert under v1's uniformly sampled points: they cluster at the dark end, where scale5-position is most accurate. Nothing about internal mechanisms.

[Protocol](docs/continuous-value-dev2-protocol.md) · [Script](scripts/continuous_value_dev2.py) · [Map download](scripts/fetch_dev2_maps.py) · [Launcher](slurm/run_continuous_value_dev2.sbatch) · [Submission record](analysis/hpc-continuous-value-dev2-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-dev2-v1/continuous-value-dev2-41624999) · [Plot script](scripts/plot_continuous_value_dev2.py)

## Continuous-value filled marker — job 41639304 (completed)

**November 20, 2026.** The prompts ask for the single pixel at the center of the marker. That pixel is 1 screen pixel on the full map and a 5×5 block on the 5× crop, while one visual token covers 28×28 pixels, so the model may not be able to tell which color is meant. On dev2, scale5-position read points with a one-color marker hole better (pooled ρ 0.74) than points with the most mixed holes (0.23). But bright one-color holes still stalled near 0.5.

This run fills the marker hole with the target pixel's own color, so the only color inside the ring is the answer's. It uses the same 1,479 dev2 points and is development only:
- **scale5-filled-center:** the filled 5× crop with the dev2 position prompt, unchanged. This isolates the image change against dev2 scale5-position.
- **scale5-filled-inside:** the filled crop, with the prompt asking for "the solid color filling the inside of the red circular marker".
- **full-filled-inside:** the filled full map with the same prompt.

That is 4,437 calls. Scoring follows dev2, plus a paired MAE change against dev2 scale5-position on the same points and the median answer for the brightest fifth. The protocol's table, written before running, decides between freezing a filled crop for the held-out run, testing the bright-end stall further, and keeping dev2 scale5-position as the candidate. All 10 script, launcher and manifest hashes and all 4,437 image hashes were verified on HPC before submission. The job completed in 34m06s. Validation: 4,437/4,437 unique IDs, all responses ok, all at 616 visual tokens; the 5 downloaded files match the HPC sha256; the local rescore is byte-identical.

**Results** (41 source groups weighted equally; brackets are source-group bootstrap 95% intervals; the paired change is against dev2 scale5-position on the same points):

| Condition | Median group ρ | Position MAE | Best constant | Paired MAE change | Median answer, top fifth | Tracks |
|---|---|---|---|---|---|---|
| dev2 scale5-position (unfilled) | 0.64 [0.57, 0.74] | 0.181 [0.168, 0.194] | 0.232 | — | 0.50 | yes |
| scale5-filled-center | 0.68 [0.60, 0.73] | 0.176 [0.164, 0.189] | 0.232 | −0.005 [−0.009, −0.001] | 0.50 | yes |
| scale5-filled-inside | 0.52 [0.42, 0.63] | 0.190 [0.179, 0.202] | 0.232 | +0.009 [−0.008, +0.028] | 0.75 | yes |
| full-filled-inside | −0.13 [−0.23, −0.06] | 0.350 [0.335, 0.367] | 0.232 | +0.169 [+0.148, +0.190] | 0.75 | no |

![Median answer by true colorbar fifth, filled vs unfilled](analysis/hpc-continuous-value-filled-v1/filled_answer_by_fifth.png)

![Filled-marker position MAE](analysis/hpc-continuous-value-filled-v1/filled_position_mae.png)

**What this shows.**
- **Filling the marker barely changed the answers.** With the same prompt, scale5-filled-center gave exactly the same answer as dev2 on 1,210 of 1,479 points (82%). Its median answers by fifth are identical (0.25, 0.35, 0.45, 0.45, 0.50), and its MAE improved by only 0.005. The mixed colors inside the marker are not what holds bright answers near 0.5.
- **The new "inside color" prompt raised answers without improving the reading.** Its median answers are 0.40, 0.50, 0.50, 0.50, 0.75: bright points went up, but so did dark ones. Answers concentrated on 0.5 (632 of 1,479) and 0.75 (233). Ranking got worse (ρ 0.52 vs 0.68), and the MAE did not improve.
- **The full map still fails even when filled:** answers cluster at 0.75, 0.25 and 0.85 regardless of the target.
- Dev2's correlation between mixed holes and error (above) was therefore probably not caused by the mixing itself. Mixed holes occur at sharp gradients, which may be harder for other reasons; this run cannot say which.

**Reading against the protocol's table.** scale5-filled-center has a paired MAE change below 0 but a top-fifth median of 0.50, below 0.7. That is the second row: filling helps only marginally, and something in the map context still pulls bright answers toward the middle. Nothing is frozen. scale5-filled-inside reaches 0.75 in the top fifth, but its paired change interval includes 0, so it does not qualify for the first row either. Per the protocol, the next test isolates the bright-end stall: the filled target with the surrounding map removed. Dev2 scale5-position remains the best candidate for a held-out run.

![Filled marker, 5× crop (true position 0.83)](experiments/continuous-value-filled/images/map000-point09-scale5-filled.png)

[Protocol](docs/continuous-value-filled-protocol.md) · [Script](scripts/continuous_value_filled.py) · [Launcher](slurm/run_continuous_value_filled.sbatch) · [Submission record](analysis/hpc-continuous-value-filled-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-filled-v1/continuous-value-filled-41639304) · [Plot script](scripts/plot_continuous_value_filled.py)

## Continuous-value context removal — job 41666919 (completed)

**November 21, 2026.** On the filled 5× crop, bright targets were still answered at about 0.5, while dev2's plain patches reached 0.85. This run removes, one at a time, what differs between the two inputs. It uses the same 1,479 dev2 points and each point's own target color, with the map area painted gray and the colorbar unchanged. It is development only:
- **scale5-isolated:** the filled disk and its rings alone on gray. This removes the surrounding map. Center prompt.
- **scale5-uniform:** the whole crop window painted the target color, with the rings on top. This removes the small size of the colored area. Center prompt.
- **patch-target:** the dev2 plain patch painted the target color, with no rings. This removes the rings and the crop layout. Patch prompt, as in dev2.

That is 4,437 calls. The paired change is measured against scale5-filled-center (the filled run) on the same points. A condition "reads the bright end" when its top-fifth median answer is at least 0.7. All 11 script, launcher and manifest hashes and all 4,437 image hashes were verified on HPC before submission. The job completed in 34m24s. Validation: 4,437/4,437 responses ok, all at 616 visual tokens; the 5 downloaded files match the HPC sha256; the local rescore is byte-identical.

**Results** (41 source groups weighted equally; brackets are source-group bootstrap 95% intervals; best constant 0.232 for all):

| Condition | Median group ρ | Position MAE | Paired MAE change vs filled crop | Median answer, top fifth | MAE, top two fifths | Tracks |
|---|---|---|---|---|---|---|
| scale5-filled-center (filled run) | 0.68 [0.60, 0.73] | 0.176 [0.164, 0.189] | — | 0.50 | 0.272 | yes |
| scale5-isolated | 0.52 [0.43, 0.60] | 0.234 [0.212, 0.257] | +0.058 [+0.035, +0.081] | 0.50 | 0.403 | no |
| scale5-uniform | 0.35 [0.27, 0.54] | 0.284 [0.254, 0.313] | +0.107 [+0.075, +0.139] | 0.05 | 0.485 | no |
| patch-target | 0.95 [0.93, 0.95] | 0.099 [0.092, 0.107] | −0.077 [−0.089, −0.066] | 0.85 | 0.095 | yes |

![Median answer by true colorbar fifth, context removed](analysis/hpc-continuous-value-context-v1/context_answer_by_fifth.png)

![Context-removal position MAE](analysis/hpc-continuous-value-context-v1/context_position_mae.png)

**What this shows.**
- **The target colors themselves are readable.** As a large plain patch, the same colors the map points have were placed on the colorbar with ρ 0.95 and median answers 0.05, 0.45, 0.50, 0.65, 0.85 by fifth.
- **Removing the map did not help.** The disk and rings on gray gave the same bright-end median (0.50) as on the map. Its MAE was worse, by +0.058.
- **A large field of the target color with the rings on it was worst.** 516 of 1,479 answers were 0.0, including 92 of the 234 brightest targets. This run cannot say why.
- So the stall goes with the marker-and-5×-crop presentation, and the prompt that comes with it, not with the map around the target.

**Reading against the protocol's table.** patch-target reads the bright end, so the first row does not apply. scale5-isolated does not read it, and its paired change is above 0, so the second row does not apply. scale5-uniform does not read it either, so the third row does not apply. That leaves the fourth row: the marker rings or the crop layout cause the stall. Per the protocol, the next development test is the crop without rings, using another way to point at the target. Nothing is frozen. Dev2 scale5-position remains the best candidate for a held-out run on real maps.

[Protocol](docs/continuous-value-context-protocol.md) · [Script](scripts/continuous_value_context.py) · [Launcher](slurm/run_continuous_value_context.sbatch) · [Submission record](analysis/hpc-continuous-value-context-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-context-v1/continuous-value-context-41666919) · [Plot script](scripts/plot_continuous_value_context.py)

## Continuous-value held-out run — job 41685671 (completed)

**November 21, 2026. Frozen run; submitted once.** This is the single held-out run deferred to by v1 and every development run since. The [protocol](docs/continuous-value-heldout-protocol.md) was written before any held-out input was rendered. The prompt and crop were chosen on development data only (dev2 and its follow-ups). The 380 held-out points (19 source groups, one map and 20 points each) had been used once before, in v1 job 41529545 with the value prompt, but not for any choice here.
- **scale5-position (primary):** the unchanged v1 5× crop images with the dev2 colorbar-position prompt.
- **full-position (secondary):** the unchanged v1 full-map images with the same prompt.
- **patch-target (control):** a plain square in each point's true color above the same colorbar, with the dev2 patch prompt.

That is 1,140 calls. Before running, the protocol recorded that the best constant (each map's median true position) has MAE 0.141 here, against 0.232 on dev2, because v1 points within a map cluster in value. All 11 script, launcher and manifest hashes and all 1,140 image hashes were verified on HPC before submission. The job completed in 11m17s. Validation: 1,140/1,140 unique IDs, all responses ok, all at 616 visual tokens; script and manifest hashes match; the 5 downloaded files match the HPC sha256; the local rescore is byte-identical.

**Results** (19 maps weighted equally; brackets are map bootstrap 95% intervals; best constant 0.141; "tracks" means median ρ ≥ 0.5 and MAE below the best constant):

| Condition | Median map ρ | Position MAE | MAE − best constant | Tracks |
|---|---|---|---|---|
| scale5-position | 0.54 [0.34, 0.75] | 0.159 [0.132, 0.185] | [−0.010, +0.048] | **no** |
| full-position | −0.11 [−0.23, 0.12] | 0.298 [0.269, 0.331] | [+0.117, +0.203] | no |
| patch-target | 0.89 [0.85, 0.93] | 0.088 [0.074, 0.101] | [−0.078, −0.031] | yes |

Median answer by true colorbar fifth (n = 112 / 81 / 79 / 80 / 28):

| Condition | Fifth 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| scale5-position | 0.25 | 0.35 | 0.45 | 0.49 | 0.65 |
| full-position | 0.47 | 0.65 | 0.73 | 0.73 | 0.73 |
| patch-target | 0.05 | 0.45 | 0.50 | 0.65 | 0.85 |

**Paired comparison with v1 (pre-specified):** scale5-position minus v1 scale_5x with the value prompt, on the same 380 points, gives a position MAE change of **−0.080 [−0.138, −0.030]**.

![Held-out median answer by true colorbar fifth](analysis/hpc-continuous-value-heldout-v1/heldout_answer_by_fifth.png)

![Held-out position MAE](analysis/hpc-continuous-value-heldout-v1/heldout_position_mae.png)

**Reading against the protocol.** scale5-position does not track: its median ρ passes (0.54), but its MAE does not beat the best constant. patch-target tracks. That is the protocol's second row: the dev2 result did not carry over to these maps by the pre-set criterion, while these maps' colors can be read from their colorbars when shown as plain squares, not at a marked point.

**What the numbers show.**
- Compared with v1, the colorbar-position prompt moved the 5× crop from answering the middle tick regardless of the target (ρ ≈ 0) to answers that rise with the true value (ρ 0.54) and have lower error (−0.080).
- The answers stay compressed toward the middle of the colorbar, as on dev2: 0.25 for the darkest fifth and 0.65 for the brightest. On these maps, where values within a map cluster, that compression is enough to lose to a single constant guess.
- The full map with the position prompt again fails, with answers mostly 0.65–0.75 whatever the target.
- Exploratory, not pre-specified: 11 of 19 maps reach ρ ≥ 0.5 on the 5× crop and 8 of 19 beat their own best constant; for the patch control, 14 of 19 beat it.

**Conclusion of the continuous-value line.** On new maps, Qwen2.5-VL-7B places plain colors on a viridis colorbar well, but it cannot reliably read the colorbar value at a marked map point: with the best development setup, its answers move in the right direction but are too compressed to beat a constant. These are behavioral results for one model, one colormap and fixed prompts.

[Protocol](docs/continuous-value-heldout-protocol.md) · [Script](scripts/continuous_value_heldout.py) · [Launcher](slurm/run_continuous_value_heldout.sbatch) · [Submission record](analysis/hpc-continuous-value-heldout-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-heldout-v1/continuous-value-heldout-41685671) · [Plot script](scripts/plot_continuous_value_heldout.py)

## Continuous-value sweep — job 42300484 (completed)

**November 29–30, 2026. Exploratory, development maps only.** Follows the meeting notes: more levels for zoom, context and resolution; a value prompt that tells the model not to answer with tick labels; R²; and a colorbar tick-count test. The [protocol](docs/continuous-value-sweep-protocol.md) was written before any input was rendered. 201 points (41 dev2 maps, about one point per colorbar fifth), each image asked with three prompts: **value** (v1 prompt), **value_exact** (v1 plus "The printed tick labels are only reference marks. Do not answer with a tick label unless the target color is exactly at that tick. Interpolate between the neighboring ticks and give your most exact estimate."), and **position** (dev2 colorbar-position prompt). 19,899 calls.

Validation: all 13 snapshot hashes and 5,628 image hashes checked on HPC before submission; the job finished in 2h50m with 19,899/19,899 responses; the 5 downloaded files match the HPC sha256; the local rescore gives an identical answers.csv, and summary.json differs only in `r2_pearson` by at most 1e-15 (numpy rounding).

**Results** (MAE in colorbar position, maps weighted equally; best constant answer 0.235, midpoint 0.247; R² is against the identity line, so 0 equals always answering the mean):

| Factor | value | value_exact | position |
|---|---|---|---|
| Zoom 1× → 8× | MAE 0.247 → 0.237, R² ≈ 0, 97–100% ticks | MAE 0.247 → 0.233, R² ≤ 0.09, 88–99% ticks | MAE 0.232 → 0.179–0.188 (flat from 4×), R² −0.07 → 0.27–0.32 |
| Context 33 px → full map | MAE 0.27–0.28, R² ≈ −0.4 | MAE 0.26–0.28, R² ≈ −0.5 | MAE 0.37 → 0.28–0.31, R² −1.5 → −0.6 |
| Resolution 80 → 2,560 tokens (full map) | MAE 0.29–0.30 → 0.27 | MAE 0.30 → 0.27 | MAE 0.34 → 0.29 |
| Ticks 2 → 11, full map | MAE 0.24–0.31; tick answers 3% → 96% | MAE 0.26–0.30; 2% → 92% | MAE 0.30–0.33 |
| Ticks 2 → 11, 5× crop | MAE 0.24–0.26; 0% → 100% | MAE 0.23–0.26; 0% → 100% | MAE 0.186–0.205 at every count |

Only the position prompt on a crop (zoom 2–8×, and the 5× crop at every tick count) "tracks" (median map ρ ≥ 0.5 and MAE below the best constant).

![Zoom MAE](analysis/hpc-continuous-value-sweep-v1/figures/sweep_zoom_mae.png)

![Context MAE](analysis/hpc-continuous-value-sweep-v1/figures/sweep_context_mae.png)

![Resolution MAE](analysis/hpc-continuous-value-sweep-v1/figures/sweep_resolution_mae.png)

![Tick count, full map: share of tick answers](analysis/hpc-continuous-value-sweep-v1/figures/sweep_ticks_full_tick.png)

![Tick count, 5× crop MAE](analysis/hpc-continuous-value-sweep-v1/figures/sweep_ticks_zoom5_mae.png)

R² and tick-share versions of every graph are in [figures/](analysis/hpc-continuous-value-sweep-v1/figures).

**What the numbers show.**
- **The no-tick prompt barely changes anything.** value_exact lowers tick answers somewhat (for example 90% → 71% on the full map) but changes MAE by at most 0.015, in either direction. Its non-tick answers are still one number per map: on the 5× crop the median map gives 1 distinct answer across its ~5 points (e.g. true 17.6 and 36.8 both answered near 23).
- **More zoom levels confirm the earlier pattern.** For the position prompt, error falls from 1× to about 4× and then stays flat; the value prompts stay at the best-constant level at every zoom.
- **More context and more resolution do not help on the full map.** Every full-map and context condition is worse than the best constant, for all prompts. Higher resolution lowers MAE a little (about 0.03–0.05 from 80 to 2,560 tokens) but R² stays negative.
- **Tick count changes how often answers are tick labels, not whether they follow the target.** With 2 ticks (endpoints only) almost no answer is a tick label, but MAE is no better; with more ticks the value prompts answer tick labels almost always. On the 5× crop with 2 ticks the value prompt reaches median map ρ 0.45, but its MAE (0.258) is worse than the best constant. The position prompt is unaffected by tick count. (Its tick share zig-zags because its answers are mostly round numbers such as 0.25 / 0.45 / 0.5 / 0.75, which happen to be ticks at 5 and 9 ticks.)
- **Colorbar text check.** Redrawing the colorbar text (`full` vs `full-t5`, `zoom5` vs `zoom5-t5`) leaves every MAE within 0.004, but changes up to 18% of individual answers (0.5–13% for the value prompts), so single answers are sensitive to small rendering differences even when averages are not.

**Reading.** On development maps, no prompt wording, zoom, context, resolution or tick count tested here makes the value answers follow the target. The colorbar-position prompt on a crop remains the only setting that tracks, as in dev2 and the held-out run. Any candidate here would need a new protocol and fresh held-out maps.

[Protocol](docs/continuous-value-sweep-protocol.md) · [Script](scripts/continuous_value_sweep.py) · [Launcher](slurm/run_continuous_value_sweep.sbatch) · [Submission record](analysis/hpc-continuous-value-sweep-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-sweep-v1/hpc-original/continuous-value-sweep-42300484) · [Plot script](scripts/plot_continuous_value_sweep.py)

## Continuous-value isolation test — job 42412722 (completed)

**November 30, 2026. Exploratory, development points only.** The context run (job 41666919) left three possible reasons why a plain square in the target color is placed on the colorbar well while the 5× crop with the marker is not: the marker rings, the small size of the colored area, or the prompt wording (each image type had always been asked with its own prompt). This run crosses them on the same 1,479 dev2 points: six images (plain square, square + rings, small disk, disk + rings, real 5× crop + rings, real 5× crop without rings, all with the target at the middle) and three prompts (a new neutral "the color at the exact middle of the area above the colorbar"; the dev2 "large plain square" prompt; the dev2 "center of the red circular marker" prompt). 11 conditions, 16,269 calls. [Protocol](docs/continuous-value-isolation-protocol.md), written before rendering.

Validation: every reused image regenerated pixel-identical to the earlier runs' files; 14 snapshot hashes and 8,874 image hashes checked on HPC before submission; the job finished in 4h00m with 16,269/16,269 responses, all valid; the 5 downloaded files match the HPC sha256; the local rescore gives an identical answers.csv, and summary.json differs only in `r2_pearson` by at most 1e-15. **The four repeated conditions gave the same answer as the earlier runs on 1,479/1,479 points each.**

**The neutral prompt did not work.** For every image it answered 0.5 on 97–99% of points (e.g. 1,472/1,479 on the crop without rings), apparently reading "the exact middle" as the middle of the colorbar. So the six neutral-prompt conditions, and the comparisons for rings, size and map that rely on them, say nothing. That was a flaw in the wording, not a finding about the images.

**Results** (MAE in colorbar position, 41 source groups weighted equally, brackets are group bootstrap 95% intervals; best constant 0.232):

| Image | "large plain square" prompt | "center of the red marker" prompt | neutral prompt |
|---|---|---|---|
| plain square | **0.099** [0.092, 0.107], ρ 0.95 | — | 0.242 (answers 0.5) |
| square + rings | **0.112** [0.104, 0.121], ρ 0.91 | **0.284** [0.252, 0.315], ρ 0.35 | 0.243 (answers 0.5) |
| disk + rings | — | 0.234 [0.211, 0.258], ρ 0.52 | 0.242 (answers 0.5) |
| real crop + rings | — | 0.181 [0.168, 0.193], ρ 0.64 | 0.242 (answers 0.5) |
| small disk / real crop without rings | — | — | 0.240 / 0.243 (answers 0.5) |

Paired changes on the same points (positive = worse after the change):
- **Same image (square + rings), "plain square" prompt → "red marker" prompt: +0.171 [+0.142, +0.202].**
- Same prompt ("plain square"), adding the rings to the square: +0.013 [+0.006, +0.021].

![Isolation test MAE](analysis/hpc-continuous-value-isolation-v1/figures/isolation_mae.png)

![Paired changes](analysis/hpc-continuous-value-isolation-v1/figures/isolation_pairs.png)

**What the numbers show.**
- **The prompt wording, not the rings, accounts for most of the gap.** On the identical image (a large square of the target color with the marker on it), asking for "the large plain square" gives MAE 0.112 and median answers 0.05 / 0.35 / 0.45 / 0.50 / 0.80 by colorbar fifth; asking for "the single map pixel at the exact center of the red circular marker" gives 0.284, with 488 answers of 0.0. Adding the rings under the working prompt costs only 0.013.
- The model's answers are strongly shaped by wording: "the exact middle" produced 0.5 almost every time, and the marker wording produced many 0.0 answers on a uniform square.
- The runs are reproducible: identical images and prompts gave identical answers to the Nov 20–21 runs.

**Not answered by this run.** Whether the rings, the small target or the surrounding map matter once the wording is fixed; whether the real crop can be read with a prompt like the plain-square one. A follow-up would need a neutral prompt that does not contain a word like "middle" or "center" that the model can copy as a position, chosen on development data.

[Protocol](docs/continuous-value-isolation-protocol.md) · [Script](scripts/continuous_value_isolation.py) · [Launcher](slurm/run_continuous_value_isolation.sbatch) · [Submission record](analysis/hpc-continuous-value-isolation-v1/submission.json) · [Run outputs](analysis/hpc-continuous-value-isolation-v1/hpc-original/continuous-value-isolation-42412722) · [Plot script](scripts/plot_continuous_value_isolation.py)
