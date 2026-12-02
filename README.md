# Retail Planogram Compliance

**Is the right product in the right slot? A fixed camera learns the
shelf layout, then scores every slot live.**

A fixed camera watches a supermarket shelf wall. The system learns
the intended layout (the "planogram") from the first 1.5 s of video:
for every slot in a 3-row × 5-column grid over the shelf wall it
records a colour signature (an HSV hue × saturation histogram) and
a fill baseline (saturated-pixel coverage + Canny edge density).
After learning, every slot is scored live:

- **COMPLIANT** — the signature matches the reference (histogram
  correlation ≥ 0.80) and the slot is as full as the reference
  (fill ≥ 0.70×);
- **MISPLACED** — the slot is still full but the signature changed
  (correlation < 0.80): the wrong product sits in the slot;
- **LOW** — the slot is partly empty (fill 0.45×–0.70×);
- **EMPTY** — the slot is bare (fill < 0.45×).

A status only counts after it holds for 1.0 s, so a passing shopper
or a flicker never flips a slot. The live compliance score is
compliant slots / all slots; a **COMPLIANCE ALERT** fires when the
score stays below 80% for 2 s. Every status change is written to a
timestamped event log (`output_events.log`); the counters
(`output_summary.txt`) summarise the run.

This is a **signature match, not SKU recognition**: two products
with near-identical packaging colours can read as the same slot,
and a slot's signature is whatever the shelf looked like when the
camera started — if the shelf was already wrong at 0 s, the system
learns the wrong layout as "correct". The grid itself is a
documented set of image regions for the scene (measured on the
demo clip: the stocked wall runs x 0.03–0.78, y 0.10–0.74), not a
surveyed shelf map — re-lay the `ROWS` / `COLS` constants for a
different camera angle.

## Demo (real footage — this is the delivered demo)

Free-license Pexels footage of a supermarket beer aisle (video
40793137, "Vibrant grocery store aisle with domestic products",
15.5 s looped to 30 s — the loop point is logged in the event
log), processed by this code in real mode. A fixed camera on a
stocked domestic-beer wall: Stella Artois, Bud Light and other
cases in neat rows, no shoppers in frame.

- 30 s, 900 frames, 300 evaluations (every 3rd frame)
- 15 slots, **15/15 COMPLIANT the whole clip**, final compliance
  **100.0%**, min compliance 100.0%
- **0 MISPLACED, 0 LOW, 0 EMPTY**, 0 status changes, 0.0 s of alert

Honest limits: the demo shows a fully compliant, fully stocked
shelf — the honest result on this clip, with no false alarms
(the lowest measured slot correlation over the clip was 0.87,
above the 0.80 gate). The MISPLACED / LOW / EMPTY paths are
verified in simulation (below), not on this footage. A shopper
standing in front of a slot would change that slot's signature
while they block it; the 1.0 s sustain keeps a brief pass from
flipping a slot, but a shopper standing still in front of a slot
for over a second would read as a change.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a shelf wall with the same 3×5 grid: slot B3
empties over 8–12 s, slot A4 is stocked with the wrong (red)
product from 14 s, slot C2 is half-emptied from 18 s, and slot C5
empties from 22 s. The analyser reads only the rendered pixels —
it never sees the script.

- 30 s, 900 frames, 300 evaluations
- Slot B3: COMPLIANT → LOW at 9.7 s → EMPTY at 11.1 s
- Slot A4: COMPLIANT → **MISPLACED** at 15.0 s (corr 0.28, fill 0.92×)
- Slot C2: COMPLIANT → **LOW** at 19.0 s (fill 0.51×)
- Slot C5: COMPLIANT → **EMPTY** at 24.6 s
- **COMPLIANCE ALERT** at 26.6 s, final compliance **73.3%**
  (11/15 slots), 5 status changes, 3.4 s of alert

Two real bugs were found and fixed during verification: (1) the
first "wrong product" was drawn near-black, so its low saturation
collapsed the fill metric and the slot read EMPTY instead of
MISPLACED — the wrong product is now a saturated red, so fill
stays high and only the signature changes; (2) the bottom
per-slot board ran off the right edge of the video in the first
render — it is now split over two lines.

## How it works

1. The first 1.5 s (45 frames) are the learning window: the
   median HSV histogram and median fill per slot become the
   reference planogram.
2. Every 3rd frame after that, each slot's current histogram is
   correlated with its reference (OpenCV `HISTCMP_CORREL`) and
   its fill is divided by the reference fill.
3. The four-way classifier (EMPTY / LOW / MISPLACED /
   COMPLIANT) feeds a 1.0 s sustain: a status only counts once
   it has held for a full second.
4. Compliance is the share of COMPLIANT slots; below 80%
   sustained 2 s raises the COMPLIANCE ALERT, which clears
   when compliance recovers.

## Run it

```bash
pip install -r requirements.txt
python retail_planogram_compliance.py                 # opens a file picker
python retail_planogram_compliance.py --source shelf.mp4
python retail_planogram_compliance.py --source 0      # webcam
python retail_planogram_compliance.py --simulate --max-seconds 30 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the event
log to `output_events.log` and the counters to
`output_summary.txt`.

Re-lay the grid for your own camera in the `ROWS` / `COLS`
constants at the top of the script — they are fractions of the
1280×720 frame. The thresholds (`CORR_OK` 0.80, `FILL_OK`
0.70, `FILL_EMPTY` 0.45, `SUSTAIN_S` 1.0 s) are tuned on the demo
clip; a dimmer or busier shelf may need them re-measured.

## Files

- `retail_planogram_compliance.py` — the whole project
- `requirements.txt`, `.gitignore`

No learned model is needed: the whole detector is classical
OpenCV (HSV histograms + Canny edges), so the package has no
weights to download.

Author: Abdul Hanan — Computer Vision & AI Developer
