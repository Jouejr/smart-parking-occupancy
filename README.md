# Smart Parking Occupancy Counter

From one fixed camera looking over a car park, this tool reports which marked bays are occupied, frame by frame, and logs how full the car park is over the day. The setup is done once: mark the rows of bays on one frame, and the camera is calibrated from them. After that it runs on a live video, a recorded clip or a folder of time-lapse photos. It needs no training data from your camera to start, because a ready model is included.

![demo](docs/demo.webp)
*Left: a test day at 13:08, bays red = occupied, green = free (the one free bay is right). Right: the occupancy log for the whole day (blue) against the truth (grey), and how busy each bay was.*

## Key results

Measured on 9 test clips made after the last code change and run once: two lots and camera angles not seen in training, plus the two training lots on a new day. They include full days in time-lapse (one frame every 2 minutes, 07:00–19:00), busy half-hours as real-time video (one frame every 2 s), an overcast day, and "stress" clips with people standing in bays, camera shake, sensor noise and heavy compression. That is 116,640 bay-frames in total.

| Test | Result |
|------|--------|
| Bays right, all frames | **96.4 %** (F1 0.971) |
| Bays right when nothing is moving | **99.90 %** (leaving out ±24 s around each car arriving or leaving, when "half parked" is a matter of definition) |
| Count of occupied bays | off by **0.67 bays** on average |
| Flicker (reported changes / real changes) | **0.99** (1.14 without temporal smoothing) |
| Time to report a change | **12–16 s** in real-time video; on the next photo in time-lapse |
| Speed | about **14 ms per frame** for 28 bays at 960 × 540 on 2 CPU cores |

Full tables and ablations: [`docs/results.md`](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python define_bays.py first_frame.jpg -o bays.json         # one-time setup: click the rows of bays
python run.py carpark.mp4 --bays bays.json --start 08:00   # video, analysed at 1 frame per second
python run.py photos/ --bays bays.json --step-s 300 --start 07:00   # time-lapse photos, 5 min apart
python make_clips.py -o synthetic                          # synthetic days with known answers
python evaluate.py synthetic_train/ synthetic_test/        # score it, with ablations
python -m pytest -q                                        # 12 tests
```

`run.py` writes `output/annotated.mp4`, `output/occupancy.csv` (time, occupied, free, rate and one column per bay) and `output/occupancy_chart.png`.

**Marking the bays:** in `define_bays.py`, click the 4 corners of a whole row of bays (entrance-left, entrance-right, back-right, back-left, where the entrance is the aisle side), then type how many bays the row has. The row is split into equal bays on the ground, not in the image, so bays far from the camera come out right. The first row also calibrates the camera (standard bays are 2.5 × 5 m; change with `--bay-size`).

**Filming:** put the phone on something solid (a window sill, a tripod) so it does not move, and point it so each bay is seen as clearly as possible, from as high as you can. A time-lapse app (one photo every 1–5 minutes) is ideal for a full day.

## Pipeline

| # | Stage | Technique | File |
|---|-------|-----------|------|
| 1 | Calibration + bay ROIs | **Homography** from the first row's corners to its real size in metres. Rows are split into bays on the ground plane, and every bay is **warped to an upright patch** at 12 px per metre, so near and far bays look alike | `park/geometry.py`, `define_bays.py` |
| 2 | Measurements per bay | Only the inner part of the bay, so the painted lines never count. **Edge density** (Canny, with thresholds that follow the frame's brightness), gradient strength, texture and colour, all divided by the bay's brightness so daylight changes cancel out | `park/features.py` |
| 3 | Background model | Each bay learns its own **empty picture**, updated only while the bay is reported empty, confident, and still (**selective update**), so parked cars never become "background". It is compared after matching brightness and contrast, together with "new edges that the empty bay did not have" | `park/features.py` |
| 4 | Motion | **MOG2** with a memory of about 15 s marks moving pixels. While something moves in a bay, the bay's state is held (at most 45 s) | `park/features.py`, `park/occupancy.py` |
| 5 | Classification | **Logistic regression** on the measurements, with a second model without the background ones for bays whose empty picture is not learned yet | `park/classify.py`, `train.py` |
| 6 | Temporal smoothing | Moving average with a 6 s time constant, **hysteresis** (occupied above 0.6, free again only below 0.4) and a **dwell time** of 8 s. All set in seconds, so the same settings work for 30 fps video and for photos minutes apart | `park/occupancy.py` |
| 7 | Log + chart (stretch goal) | CSV log per frame and a chart of the occupancy rate over the day plus how busy each bay was | `run.py`, `park/chart.py` |

## Project layout

```
park/geometry.py    calibration, bays, row splitting, bay patches
park/features.py    per-bay measurements, empty-bay background, MOG2 motion
park/classify.py    logistic regression (numpy), two-model setup
park/occupancy.py   per-frame occupancy + temporal smoothing
park/chart.py       occupancy chart
define_bays.py      one-time bay setup (click, or scripted)
run.py              command-line tool       make_clips.py   synthetic clips with ground truth
train.py            train the classifier    evaluate.py     metrics + ablations
models/default.json the included model      tests/
```

## Known limits

- **Only synthetic footage is measured so far.** The public parking datasets (PKLot, CNRPark, ACPDS) are hosted on sites I could not reach while building this. The real test will be my own clip from a campus window.
- **The synthetic car park is drawn from straight above and then tilted**, so cars have no height. In a real, low camera angle a tall car or van hides part of the bay behind it. The fix is a higher camera, or marking only the bays it sees clearly.
- **The included model was trained on synthetic data.** On a real camera it should be checked, and retrained if needed with `train.py` on a few dozen hand-labelled frames.
- **Night:** no headlights or street lights were modelled; the test days run 07:00–19:00.
- **The motion hold made no measurable difference** on these clips (see the results). It is kept because real footage has slow movement that the synthetic clips do not.

## Real data to try

Public datasets that fit this tool: PKLot (UFPR, CC BY 4.0; about 12,400 images from 3 fixed views of 2 car parks, in sun, cloud and rain) and the Action-Camera Parking Dataset ([martin-marek/parking-space-occupancy](https://github.com/martin-marek/parking-space-occupancy), MIT). Neither is included here.

## License

MIT
