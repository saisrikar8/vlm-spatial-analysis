# Expanded factor comparison

13 cases on the same 48 exploratory test points + 2 development controls, 650 calls. Unchanged base Qwen2.5-VL, pinned revision, no training. Same choices and original prompt for all color tasks. Localization uses the existing fixed grid-cell prompt; do not compare its accuracy directly with six-choice accuracy as if the tasks had the same chance level.

- Localization: fixed 6x4 grid at low/baseline/high processor resolution. This tests resolution effects, not grid granularity. Targets are known stable colored pixels. Grids themselves are not clipped to geographic support; finer/coarser clipped-grid testing remains separate.
- Color/resolution: exact full image at low/baseline/high processing, actual image grids and tokens recorded.
- Color/context: preserve native-position neighborhoods with nominal side 65,129,257, or full map; mask elsewhere gray. Larger neighborhoods clipped to map panel, so record actual preserved-area fraction. Fixed target size. Changed boundary/contrast means this is a masking intervention, not a direct measure of internal noise.
- Color/scale: same 65x65 neighborhood centered on gray, displayed at 1x,3x,4x,5x nearest-neighbor scaling. Same canvas and choices; marker enlarges too. Not extra native detail.

Use actual token counts, accuracy, validity, synchronized generation time, peak allocation and source-level/paired effects. Color answers are digits; localization answers grid labels. Missing/invalid/OOM count failures. No tuning or adaptive fallback. Keep development separate and sources as the grouping unit. These are reused points for factor analysis, not independent confirmation. Prior fresh-source validation remains a separate result.

Generate separate accuracy-versus-resolution curves for location and color, and color accuracy versus preserved context and target-region scale, plus accuracy/token costs. Example inputs and exact prompts retained in manifest. Cases rotate by point. Six-choice labels/order and original pixels retained wherever the intervention specifies.
