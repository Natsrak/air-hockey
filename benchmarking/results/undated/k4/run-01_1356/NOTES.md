# K4 run-01_1356 (undated)

Found by Jack on Dec 7 in the Jetson's `~/benchmarking/` as
`movement_square_20230302T135650_422763Z*` (CSV, two summary CSVs, two PNGs) and renamed
to `movement_square*` here. The CSV's md5 matches the Jetson copy.

* **Date unknown.** The 2023-03-02 13:56:50Z stamp is the Jetson's reset clock, not the
  run date. The file times are also 2023-03-02. The run predates the Dec 7 sweep: no K4
  run exists under `~/benchmark-results/2026-12-07`.
* **Old script.** Columns `dispatch_to_accepted_ms`, `dispatch_to_done_ms`,
  `completion_minus_prediction_ms` come from a `movement_benchmark.py` older than both
  c45d2a5 (Dec 6) and its parent. Targets are relative to a `SET_POS` origin at A = (0, 0),
  not switch-homed table coordinates: square side 254 mm, route ABCDADCBACABDBA,
  1 repetition (14 moves). Offsets were entered as `dx dy` by hand against tape marks.

## Results

Pass rule (README): every stop within 20 mm radial.

| | value |
|---|---|
| Stops | 14 |
| Radial mean / median / max | 3.09 / 2.57 / 5.61 mm (max at A→C) |
| X offset | mean −0.02, |max| 0.8 mm |
| Y offset | mean +3.06, max 5.6 mm, always positive |
| Y at y = 0 corners (A, B) | mean 1.68 mm (0.8–2.8), 8 stops |
| Y at y = 254 corners (C, D) | mean 4.92 mm (3.9–5.6), 6 stops |
| Verdict | **pass** (max 5.61 ≤ 20 mm) |

* The Y offset is about 3.2 mm larger on the far row than the near one: either Y travels
  ~1.3% long over 254 mm, or the far tape line sits ~3 mm off. This data can't tell the
  two apart. X shows neither effect.
* There's no clear lost-step drift: returns to A read +1.2, +0.9, +2.8, +1.8 mm in order.
  That spread is about the size of the hand measurements.
* Timing columns: the DONE reply arrived 5.9–14.6 ms (mean 11.8) after the predicted
  duration, every move late. This is host-side (dispatch → DONE over USB serial) and
  includes the 4–10 ms dispatch → ACCEPTED round trip, so it isn't a motion-timing
  result. K5 measures arrival timing on the Pico clock.
* Human measurement error from the tape marks and gaps applies here, as with K1.
