#!/usr/bin/env python3
"""
Retail Planogram Compliance -- is the right product in the right slot?
======================================================================

A fixed camera watches a supermarket shelf wall. The system learns
the intended layout (the "planogram") from the first 1.5 s of video:
for every slot in a 3-row x 5-column grid over the shelf wall it
records a colour signature (an HSV hue x saturation histogram) and
a fill baseline (saturated-pixel coverage + Canny edge density).
After learning, every slot is scored live:

* COMPLIANT -- signature matches the reference (correlation >= 0.80)
  and the slot is as full as the reference (fill >= 0.70x);
* MISPLACED  -- the slot is still full but the signature changed
  (correlation < 0.80): the wrong product sits in the slot;
* LOW        -- the slot is partly empty (fill 0.45x-0.70x);
* EMPTY      -- the slot is bare (fill < 0.45x).

A status only counts after it holds for 1.0 s, so a passing shopper
or a flicker never flips a slot. The live compliance score is
compliant slots / all slots; a COMPLIANCE ALERT fires when the
score stays below 80% for 2 s. Every status change is written to a
timestamped event log.

This is a SIGNATURE match, not SKU recognition: two products with
near-identical packaging colours can read as the same slot, and a
slot's signature is whatever the shelf looked like when the camera
started -- if the shelf was already wrong at 0 s, the system learns
the wrong layout as "correct". Both limits are stated in the README.

Simulation mode (``--simulate``) renders a shelf wall with the
same grid: one slot empties, one is stocked with the wrong product
and one is half-emptied on a script, and the exact same analyser
reads the rendered pixels. Simulation is an internal logic check;
the delivered demo is real footage (see README).

Examples
--------
    python retail_planogram_compliance.py               (opens a file picker)
    python retail_planogram_compliance.py --source shelf.mp4
    python retail_planogram_compliance.py --source 0    (webcam)
    python retail_planogram_compliance.py --simulate --max-seconds 30 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final
counters to ``output_summary.txt``.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# ------------------------------------------------------------------
# Tunables (documented in the README).
# ------------------------------------------------------------------
DET_W, DET_H = 1280, 720
# Slot grid over the shelf wall (fractions of the frame). Measured
# on the demo clip: the stocked wall runs x 0.03-0.78, y 0.10-0.74.
ROWS = [(0.10, 0.32), (0.32, 0.53), (0.53, 0.74)]
COLS = [0.03, 0.18, 0.33, 0.48, 0.63, 0.78]
N_ROWS, N_COLS = len(ROWS), len(COLS) - 1
LEARN_S = 1.5                     # s of video used to learn the planogram
EVAL_EVERY = 3                    # evaluate every 3rd frame (10 fps)
CORR_OK = 0.80                    # hist correlation >= this = same product
FILL_OK = 0.70                    # fill >= this x reference = full
FILL_EMPTY = 0.45                 # fill < this x reference = empty
SUSTAIN_S = 1.0                   # s a status must hold before it counts
ALERT_BELOW = 0.80                # compliance below this = alert
ALERT_SUSTAIN_S = 2.0             # s below the line before the alert fires
# Canvas: 1280x720 video area + title strip + bottom panel.
TITLE_H, VIDEO_H, PANEL_H = 36, 720, 200
W, H = 1280, TITLE_H + VIDEO_H + PANEL_H
TITLE_BG = (24, 26, 32)
PANEL_BG = (24, 26, 32)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
GREEN = (60, 200, 80)
AMBER = (0, 165, 255)
RED = (40, 40, 220)
BLUE = (200, 130, 40)
YELLOW = (0, 220, 220)


def _mx(x):
    return int(round(x * W / DET_W))


def _my(y):
    return int(round(y * VIDEO_H / DET_H)) + TITLE_H


def slot_rect(ri, ci):
    r0, r1 = ROWS[ri]
    c0, c1 = COLS[ci], COLS[ci + 1]
    return (int(c0 * DET_W), int(r0 * DET_H),
            int(c1 * DET_W), int(r1 * DET_H))


def slot_hist(hsv, ri, ci):
    x0, y0, x1, y1 = slot_rect(ri, ci)
    roi = hsv[y0:y1, x0:x1]
    hist = cv2.calcHist([roi], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def slot_fill(bgr, ri, ci):
    x0, y0, x1, y1 = slot_rect(ri, ci)
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = float(((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)).mean())
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 150)
    return sat + float((edges > 0).mean())


STATUS_COLOUR = {"COMPLIANT": GREEN, "MISPLACED": RED,
                 "LOW": AMBER, "EMPTY": RED, "LEARNING": GREY}


# ------------------------------------------------------------------
# Analyser: learns the planogram, then scores every slot. The same
# object reads real video frames and rendered simulation frames.
# ------------------------------------------------------------------
class PlanogramAnalyser:
    def __init__(self):
        self.learning = True
        self.learn_hists = {}
        self.learn_fills = {}
        self.ref_hist = {}
        self.ref_fill = {}
        self.status = {}
        self.pending = {}
        self.events = []
        self.alert = False
        self.alert_since = None
        self.alert_seconds = 0.0
        self.compliance = 1.0
        self.min_compliance = 1.0
        self.compliant_slots = N_ROWS * N_COLS
        self.changes = 0
        self.empty_events = 0
        self.misplaced_events = 0
        self.low_events = 0
        self._below_since = None
        self._last_t = 0.0
        for ri in range(N_ROWS):
            for ci in range(N_COLS):
                self.status[(ri, ci)] = "LEARNING"
                self.learn_hists[(ri, ci)] = []
                self.learn_fills[(ri, ci)] = []

    def _log(self, t, text):
        self.events.append((t, text))

    def _classify(self, corr, fill_ratio):
        if fill_ratio < FILL_EMPTY:
            return "EMPTY"
        if fill_ratio < FILL_OK:
            return "LOW"
        if corr < CORR_OK:
            return "MISPLACED"
        return "COMPLIANT"

    def update(self, frame, t):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self.learning:
            for ri in range(N_ROWS):
                for ci in range(N_COLS):
                    self.learn_hists[(ri, ci)].append(
                        slot_hist(hsv, ri, ci))
                    self.learn_fills[(ri, ci)].append(
                        slot_fill(frame, ri, ci))
            if t >= LEARN_S:
                self.learning = False
                for ri in range(N_ROWS):
                    for ci in range(N_COLS):
                        self.ref_hist[(ri, ci)] = np.median(
                            np.array(self.learn_hists[(ri, ci)]), axis=0)
                        self.ref_fill[(ri, ci)] = float(np.median(
                            np.array(self.learn_fills[(ri, ci)])))
                        self.status[(ri, ci)] = "COMPLIANT"
                self._log(t, f"planogram learned: {N_ROWS}x{N_COLS} = "
                             f"{N_ROWS * N_COLS} slots, reference set")
            return
        # Score every slot.
        compliant = 0
        for ri in range(N_ROWS):
            for ci in range(N_COLS):
                key = (ri, ci)
                corr = float(cv2.compareHist(
                    self.ref_hist[key].astype(np.float32),
                    slot_hist(hsv, ri, ci).astype(np.float32),
                    cv2.HISTCMP_CORREL))
                fill = slot_fill(frame, ri, ci)
                ratio = fill / max(self.ref_fill[key], 1e-6)
                want = self._classify(corr, ratio)
                cur = self.status[key]
                if want == cur:
                    self.pending.pop(key, None)
                else:
                    if key not in self.pending:
                        self.pending[key] = (want, t)
                    elif self.pending[key][0] == want and \
                            t - self.pending[key][1] >= SUSTAIN_S:
                        self.status[key] = want
                        self.changes += 1
                        label = f"{chr(65 + ri)}{ci + 1}"
                        if want == "EMPTY":
                            self.empty_events += 1
                        elif want == "MISPLACED":
                            self.misplaced_events += 1
                        elif want == "LOW":
                            self.low_events += 1
                        self._log(t, f"slot {label}: {cur} -> {want} "
                                     f"(corr {corr:.2f}, "
                                     f"fill {ratio:.2f}x)")
                        self.pending.pop(key, None)
                    elif self.pending[key][0] != want:
                        self.pending[key] = (want, t)
                if self.status[key] == "COMPLIANT":
                    compliant += 1
        self.compliant_slots = compliant
        self.compliance = compliant / (N_ROWS * N_COLS)
        self.min_compliance = min(self.min_compliance, self.compliance)
        # Compliance alert: below 80% sustained 2 s.
        if self.compliance < ALERT_BELOW:
            if self._below_since is None:
                self._below_since = t
            elif not self.alert and \
                    t - self._below_since >= ALERT_SUSTAIN_S:
                self.alert = True
                self.alert_since = t
                self._log(t, f"COMPLIANCE ALERT -- compliance "
                             f"{self.compliance * 100:.0f}% "
                             f"(< {ALERT_BELOW * 100:.0f}%)")
        else:
            if self.alert:
                self.alert = False
                self._log(t, f"compliance recovered to "
                             f"{self.compliance * 100:.0f}% -- alert cleared")
            self._below_since = None
        if self.alert and self.alert_since is not None:
            self.alert_seconds += t - self._last_t
        self._last_t = t

    def summary(self):
        counts = {}
        for st in self.status.values():
            counts[st] = counts.get(st, 0) + 1
        return {
            "slots": N_ROWS * N_COLS,
            "final_compliance_pct": round(self.compliance * 100, 1),
            "min_compliance_pct": round(self.min_compliance * 100, 1),
            "compliant_slots": counts.get("COMPLIANT", 0),
            "misplaced_slots": counts.get("MISPLACED", 0),
            "low_slots": counts.get("LOW", 0),
            "empty_slots": counts.get("EMPTY", 0),
            "slot_status_changes": self.changes,
            "empty_events": self.empty_events,
            "misplaced_events": self.misplaced_events,
            "low_events": self.low_events,
            "alert_seconds": round(self.alert_seconds, 1),
            "final_alert": "COMPLIANCE ALERT" if self.alert else "OK",
            "events_logged": len(self.events),
        }


# ------------------------------------------------------------------
# Simulation: a rendered shelf wall. Slot (1,2) empties 8-12 s,
# slot (0,3) is stocked with the wrong product from 14 s, slot
# (2,1) is half-emptied from 18 s and slot (2,4) empties from
# 22 s (pushing compliance below 80% so the alert fires). The
# analyser reads only the rendered pixels -- it never sees the
# script.
# ------------------------------------------------------------------
# Distinct product colours per slot (BGR), so a swap changes the
# slot's signature for real.
SLOT_COLOURS = [
    [(200, 60, 40), (40, 60, 200), (40, 180, 40), (200, 200, 40), (40, 200, 200)],
    [(200, 40, 180), (60, 200, 120), (220, 140, 40), (40, 40, 160), (140, 220, 60)],
    [(60, 60, 220), (220, 60, 120), (120, 200, 40), (200, 120, 200), (80, 180, 220)],
]
WRONG_COLOUR = (40, 40, 220)    # saturated red wrong product for slot
                                # (0,3) -- still colourful (fill stays
                                # high) but a different hue, so the slot
                                # reads MISPLACED, not EMPTY
SHELF_BG = (196, 188, 172)       # bare shelf backing (low saturation)


class SimShelf:
    def __init__(self):
        self.rng = np.random.default_rng(7)
        # Speckle texture per slot so the fill metric sees edges.
        self.speckle = {}
        for ri in range(N_ROWS):
            for ci in range(N_COLS):
                self.speckle[(ri, ci)] = self.rng.integers(
                    0, 30, size=(40, 24, 3)).astype(np.int16)

    def _draw_products(self, img, ri, ci, colour, frac):
        x0, y0, x1, y1 = slot_rect(ri, ci)
        # Products: a row of packs filling `frac` of the slot width.
        pw = (x1 - x0) // 6
        n = max(1, int(6 * frac))
        for k in range(n):
            px0 = x0 + 4 + k * pw
            px1 = min(px0 + pw - 6, x1 - 4)
            py0 = y0 + 10
            py1 = y1 - 22
            cv2.rectangle(img, (px0, py0), (px1, py1), colour, -1)
            cv2.rectangle(img, (px0, py0), (px1, py1), (255, 255, 255), 1)
            sp = self.speckle[(ri, ci)]
            h = min(py1 - py0 - 4, sp.shape[0])
            w = min(px1 - px0 - 4, sp.shape[1])
            patch = img[py0 + 2:py0 + 2 + h, px0 + 2:px0 + 2 + w].astype(np.int16)
            img[py0 + 2:py0 + 2 + h, px0 + 2:px0 + 2 + w] = np.clip(
                patch + sp[:h, :w], 0, 255).astype(np.uint8)
        # Shelf strip at the bottom of the slot.
        cv2.rectangle(img, (x0, y1 - 14), (x1, y1 - 4), (150, 150, 150), -1)

    def frame(self, t):
        img = np.zeros((DET_H, DET_W, 3), dtype=np.uint8)
        img[:] = (120, 120, 118)     # wall
        for ri in range(N_ROWS):
            for ci in range(N_COLS):
                x0, y0, x1, y1 = slot_rect(ri, ci)
                cv2.rectangle(img, (x0, y0), (x1, y1), SHELF_BG, -1)
                frac, colour = 1.0, SLOT_COLOURS[ri][ci]
                if (ri, ci) == (1, 2) and t >= 8.0:
                    # Empties 8-12 s: packs shrink away, bare shelf left.
                    frac = max(0.0, 1.0 - (t - 8.0) / 4.0)
                if (ri, ci) == (0, 3) and t >= 14.0:
                    colour = WRONG_COLOUR
                if (ri, ci) == (2, 1) and t >= 18.0:
                    frac = 0.5
                if (ri, ci) == (2, 4) and t >= 22.0:
                    # Second empty slot: pushes compliance below 80%
                    # so the COMPLIANCE ALERT path is exercised too.
                    frac = max(0.0, 1.0 - (t - 22.0) / 3.0)
                if frac > 0.0:
                    self._draw_products(img, ri, ci, colour, frac)
                else:
                    cv2.rectangle(img, (x0, y1 - 14), (x1, y1 - 4),
                                  (150, 150, 150), -1)
        return img


# ------------------------------------------------------------------
# Canvas
# ------------------------------------------------------------------
def draw(canvas, frame, analyser, elapsed, simulate):
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), TITLE_BG, -1)
    cv2.putText(canvas, "RETAIL PLANOGRAM COMPLIANCE",
                (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    mode = "SIMULATION -- INTERNAL LOGIC CHECK" if simulate else "REAL MODE"
    cv2.putText(canvas, mode, (W - 430, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                YELLOW if simulate else GREY, 2)
    small = cv2.resize(frame, (W, VIDEO_H))
    canvas[TITLE_H:TITLE_H + VIDEO_H, 0:W] = small
    # Slot overlays.
    for ri in range(N_ROWS):
        for ci in range(N_COLS):
            x0, y0, x1, y1 = slot_rect(ri, ci)
            st = analyser.status[(ri, ci)]
            colour = STATUS_COLOUR[st]
            cv2.rectangle(canvas, (_mx(x0), _my(y0)),
                          (_mx(x1), _my(y1)), colour, 3)
            label = f"{chr(65 + ri)}{ci + 1} {st}"
            cv2.putText(canvas, label, (_mx(x0) + 6, _my(y0) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    # Bottom panel.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    if analyser.learning:
        banner = "LEARNING PLANOGRAM..."
        acol = GREY
    elif analyser.alert:
        banner = "COMPLIANCE ALERT -- SHELF BELOW 80% COMPLIANT"
        acol = RED
    else:
        banner = f"COMPLIANCE: {analyser.compliance * 100:.0f}% " \
                 f"({analyser.compliant_slots}/{N_ROWS * N_COLS} slots)"
        acol = GREEN if analyser.compliance >= ALERT_BELOW else AMBER
    cv2.rectangle(canvas, (0, py), (W, py + 6), acol, -1)
    cv2.putText(canvas, banner, (16, py + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, acol, 2)
    cv2.putText(canvas, f"t = {elapsed:.1f} s", (16, py + 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    s = analyser.summary()
    cv2.putText(canvas,
                f"compliant: {s['compliant_slots']}   misplaced: "
                f"{s['misplaced_slots']}   low: {s['low_slots']}   "
                f"empty: {s['empty_slots']}",
                (300, py + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas,
                f"status changes: {s['slot_status_changes']}   "
                f"min compliance: {s['min_compliance_pct']:.0f}%   "
                f"alert: {s['alert_seconds']:.1f} s",
                (16, py + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    # Per-slot board, two lines so nothing runs off the right edge
    # (a single 15-slot line was cut off in the first render).
    board1 = "  |  ".join(
        f"{chr(65 + ri)}{ci + 1}:{analyser.status[(ri, ci)][:4]}"
        for ri in range(2) for ci in range(N_COLS))
    board2 = "  |  ".join(
        f"C{ci + 1}:{analyser.status[(2, ci)][:4]}"
        for ci in range(N_COLS))
    cv2.putText(canvas, board1, (16, py + 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.putText(canvas, board2, (16, py + 172),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.putText(canvas,
                "signature = HSV hue x saturation histogram vs the "
                "first 1.5 s; fill = saturation + edge density",
                (16, py + 192), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, 'pick', or 'loop'")
    ap.add_argument("--loop", action="store_true",
                    help="loop the source until --max-seconds")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    analyser = PlanogramAnalyser()
    sim = SimShelf() if args.simulate else None

    cap = None
    if not args.simulate:
        src = args.source
        if src == "pick":
            src = pick_file()
            if not src:
                print("no file chosen")
                return 1
        try:
            src = int(src)
        except ValueError:
            pass
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"cannot open source: {src}")
            return 1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, 30.0, (W, H))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    n = 0
    evals = 0
    t0 = time.time()
    while True:
        t = n / 30.0
        if t >= args.max_seconds:
            break
        if args.simulate:
            frame = sim.frame(t)
            if n % EVAL_EVERY == 0:
                analyser.update(frame, t)
                evals += 1
        else:
            ok, fr = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    analyser._log(t, "source looped -- same shelf, "
                                     "reference kept")
                    ok, fr = cap.read()
                if not ok:
                    break
            frame = cv2.resize(fr, (DET_W, DET_H))
            if n % EVAL_EVERY == 0:
                analyser.update(frame, t)
                evals += 1
        draw(canvas, frame, analyser, t, args.simulate)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Retail Planogram Compliance", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()   # no-op under headless OpenCV
    except cv2.error:
        pass

    s = analyser.summary()
    print(f"frames processed: {n}")
    print(f"evaluations: {evals}")
    print(f"final compliance: {s['final_compliance_pct']}%")
    print(f"min compliance: {s['min_compliance_pct']}%")
    print(f"compliant slots: {s['compliant_slots']}/{s['slots']}")
    print(f"misplaced: {s['misplaced_slots']}  low: {s['low_slots']}  "
          f"empty: {s['empty_slots']}")
    print(f"slot status changes: {s['slot_status_changes']}")
    print(f"alert seconds: {s['alert_seconds']}")
    print(f"final state: {s['final_alert']}")
    print(f"events logged: {s['events_logged']}")
    print(f"\nvideo:   {os.path.abspath(args.out)}")
    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for et, text in analyser.events:
            f.write(f"{et:7.1f}s  {text}\n")
    with open(base + "_summary.txt", "w") as f:
        f.write(f"frames processed: {n}\n")
        f.write(f"evaluations: {evals}\n")
        for k, v in s.items():
            f.write(f"{k}: {v}\n")
    print(f"events:  {os.path.abspath(base + '_events.log')}")
    print(f"summary: {os.path.abspath(base + '_summary.txt')}")
    print(f"wall time: {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
