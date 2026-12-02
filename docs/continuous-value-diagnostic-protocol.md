# Continuous-value diagnostic v1: which step fails? (completed: job 41574481)

Drafted November 19, 2026. Development maps only. Run unchanged as HPC job 41574481 the same day; results are in the README section "Continuous-value diagnostic — job 41574481".

## Why

In the frozen v1 evaluation (job 41529545, 380 held-out points × 10 conditions), nearly every answer was a printed colorbar tick label. Which label the model chose was independent of the target's color: it matched the tick nearest the true value at chance rates in every condition. Zoom, context and resolution therefore barely changed the answers.

This diagnostic tries to locate the failing step:

1. **Isolating the target:** finding the marked pixel and its color in the map.
2. **Colorbar matching:** finding where that color lies along the colorbar.
3. **Conversion:** turning that position into a number in the colorbar's units.

## Data

- **Points:** the 40 development points (source groups `source00` and `source01`, 20 points each) from `experiments/continuous-value-v1`. No held-out point is used. Four of these points were already in the v1 pilot.
- **Map inputs:** the existing v1 images, `full` and `scale_5x`, unchanged and checked against their recorded SHA-256 hashes.
- **New patch input:** for each development map, 20 plain-color patches at evenly spaced colorbar positions, columns round(599·(k+0.5)/20), from 0.025 to 0.975. Each patch color is copied from that column of the rendered colorbar gradient. Gradient column i is colormap position i/599 exactly, so the reference value is exact. The patch fills the 325×325 crop area (x 235–559, y 90–414) of that map's `scale_5x` canvas: no marker, no map, and the gray background and labeled colorbar unchanged. Saved to `experiments/continuous-value-diagnostic-v1/images/`.
  - The patches are not at the development points. Those points are heavily skewed toward the dark end: map 0's points all lie in the lowest 21% of the colorbar, and map 1's median is at 1.2%. Only 16 and 11 of the 20 target colors per map are distinct. On these points, even an accurate reader could have little color variation to track. Evenly spaced patches test colorbar reading across the full range.
- **Processing:** baseline resolution throughout (616 visual tokens). Same model and revision, BF16, greedy decoding.

## Prompts

- **value:** the frozen v1 prompt for map inputs. For the patch, the same wording with "the color of the large square" in place of the marker description.
- **position:** asks where the target color lies along the colorbar, from 0 at the left end to 1 at the right end. The answer is one number. This removes the printed labels as a ready answer.
- **steps:** asks for three lines, `Color:`, `Position:` and `Value:`, so the stated color and position can be compared with the final value. `max_new_tokens` is 96 here and 24 for the others.

Exact wording is in `scripts/continuous_value_diagnostic.py` (`PROMPTS`) and is frozen when the manifest is prepared.

## Conditions

Inputs (full map, 5× crop, patch) × prompts (value, position, steps) give **9 conditions × 40 points = 360 calls**. `full-value` and `scale5-value` repeat v1 on the development points as the reference.

## Scoring (fixed before running)

Every answer is converted to a **colorbar position**, 0 to 1:
- value answers: (prediction − vmin) / (vmax − vmin)
- position answers: used directly
- steps answers: the `Value:` line, converted the same way

The stated `Position:` line is scored separately.

Parsing is strict. A single-answer response must be exactly one finite number. A steps response needs lines starting `Value:` and `Position:`, each followed by one number, with optional unit text after the value. Anything else is invalid and kept in the denominator.

Reported per condition and per source group:

- valid / total
- Spearman correlation between predicted and true position within each source group (the main measure)
- position MAE, compared with always answering 0.5 on the same points
- on-tick rate: value equals a printed label (3 significant figures) or exact tick; position equals 0, 0.25, 0.5, 0.75 or 1
- nearest-tick matches vs the number expected if tick choice ignored the image

There are no significance tests: two source groups and 40 points are descriptive only.

**Tracks the target:** a condition counts as tracking the target if its Spearman correlation is at least 0.5 in **both** development groups **and** its position MAE is below the 0.5-constant on the same points.

## How results will be read

| Outcome | Reading | Next step |
|---|---|---|
| Patch fails under all three prompts | The colorbar matching or conversion step fails even with no map | Prompting the map is unlikely to help; consider colorbar-reading training or architecture work |
| Patch tracks, map inputs do not | Isolating the target in the map is the problem | Target-isolation interventions |
| Position tracks, value does not | Conversion to a number is the problem | Use the position prompt and compute the value from the colorbar limits |
| Steps: stated position tracks, final `Value:` does not | An estimate is formed and then not used | Use a structured output |
| A map prompt tracks the target | Prompting fixes it | Freeze that one prompt and run it once on the held-out set |

At most one prompt goes forward, chosen using only development results. It gets its own versioned protocol and a single frozen run on the 380 held-out points. The v1 outputs stay untouched.

## Limitations

- Two source groups and 40 points cannot establish general behavior.
- On the map conditions, the skewed development points weaken the tracking test. A map prompt that fails it here may still be worth checking on maps with more spread, using a new versioned protocol. A pass is still meaningful.
- Both development maps are biomass products with the same units (kg m⁻²).
- The patch removes the marker, the map context and spatial search all at once. It shows whether colorbar reading is possible, not which of those three matters.
- Step-by-step answers show what the model says, which may not reflect its internal process.
- The prompt wording was chosen after looking at the held-out v1 results. That is why prompt selection is restricted to development data.
