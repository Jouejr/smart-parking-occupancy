# Capstone Proposal: Smart Parking Occupancy Counter

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #7 (Tier 2)** · **Student:** Youssef (solo; the brief suggests 2 people)

## 1. Problem
From one fixed overhead or angled camera, report which marked parking bays are occupied. This is the classic smart-city vision task, and a natural extension of the mid-term's design question.

## 2. Pipeline
1. One-time camera calibration (a homography from 4 ground points to metres) and bay ROI definition (rows of bays split into equal bays on the ground plane)
2. Per-bay measurements: edge density per bay, plus a background model (an empty-bay picture with selective update), with MOG2 for motion
3. Per-bay occupancy classification (logistic regression)
4. Temporal smoothing (moving average, hysteresis and dwell time, set in seconds)

## 3. Data
- My own fixed-camera clip of a campus car park, taken from a window: a few minutes of video plus a time-lapse over a day.
- Public: PKLot (CC BY 4.0), if its host can be reached.
- Synthetic: car-park days and busy half-hours with the true state of every bay, for measurement and ablations (`make_clips.py`).

## 4. Difficulty
Tier 2, about 5 weeks. The brief suggests 2 people; I am doing it alone, so the plan front-loads the parts that can be measured without real footage.
- **Done already:** the full pipeline, the bay setup tool, the synthetic test bench, evaluation with ablations, 12 tests, and the occupancy log and chart.
- **Weeks 1–2:** record the campus car park (video and time-lapse), label about 50 frames by hand, measure, and retrain if needed.
- **Week 3:** real-world problems: occlusion by tall vehicles, headlights at dusk, rain.
- **Week 4:** PKLot (if reachable), and a comparison of the synthetic-trained and real-trained models.
- **Week 5:** report and live demo.

## 5. Best as
Both: a solid course project, and a portfolio piece that maps directly onto smart-city and IoT work.

## 6. Stretch goal
Log occupancy over a day and visualise a simple occupancy-rate chart. **Done:** `run.py` writes a per-frame CSV log and a chart of the occupancy rate over time, plus how busy each bay was. On a synthetic test day the counted curve follows the true one to within about one bay.

## Evaluation
- Per-bay accuracy and F1, plus accuracy when nothing is changing (steady state).
- Count error (bays per frame), flicker (reported vs true changes), and delay to report a change.
- Ablations: without smoothing, without the motion hold, edges only, background only.
- Generalisation: lots and camera angles not seen in training, a new day, overcast light, and stress conditions.
