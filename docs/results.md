# Results

## Test data

`make_clips.py` renders a car park seen by a fixed, angled camera, with the true state of every bay in every frame.

- **Lots:** 4 layouts (8–14 bays per row, two rows facing an aisle), each with its own camera angle, asphalt, oil stains and partly faded paint.
- **Full days (time-lapse):** 07:00–19:00, one frame every 2 minutes (360 frames). Cars arrive and leave following a daily curve: nearly empty early, full around noon, emptying in the evening.
- **Busy half-hours (real-time video):** one frame every 2 s (900 frames), with 8× the usual traffic. Cars take about 20 s to pull in or back out. Cars drive along the aisle, and people walk across the bays.
- **Light:** the sun's brightness, colour and shadow direction change through the day. A tree's shadow and drifting cloud shadows cross the bays, with overcast spells, plus one fully overcast day.
- **Stress clips:** people stop in bays for 15–60 s, stronger camera shake (±2 px), more sensor noise, and heavy JPEG compression.
- **Hard on purpose:** grey and black cars close to the asphalt colour, oil stains in empty bays, and shadows from cars falling into the neighbouring bays.

**Ground truth:** a bay is occupied when a car is parked in it. A car that is still pulling in, or has started backing out, does not count.

**Data sets:**

| Use | Clips |
|---|---|
| Training | lots A and B, one full day each; lot A busy half-hour (seeds 0 and 5) |
| Development (used for tuning, then retired) | lots C and D, a second day of A and B, an overcast day, busy and stress half-hours |
| **Final test** (made after the last code change, run once) | lots C and D (full day); lots A and B on a new day; overcast day on D; busy and stress half-hours on C and D. 9 clips, 116,640 bay-frames |

```bash
python make_clips.py -o train --scenes lot_a lot_b
python make_clips.py -o train --scenes lot_a --step 2 --hours 8 8.5 --seed 5 --activity 8 --prefix rush_
python make_clips.py -o test  --scenes lot_c lot_d --seed 10
python make_clips.py -o test  --scenes lot_a lot_b --seed 11 --prefix day2_
python make_clips.py -o test  --scenes lot_d --seed 12 --overcast --prefix overcast_
python make_clips.py -o test  --scenes lot_c lot_d --step 2 --hours 9.5 10 --seed 13 --activity 8 --prefix busy_
python make_clips.py -o test  --scenes lot_c lot_d --step 2 --hours 9.5 10 --seed 14 --activity 8 --stress --prefix stress_
python evaluate.py train/ test/
```

## Metrics

- **Accuracy:** the share of bay-frames right.
- **Steady accuracy:** the same, but leaving out ±24 s (at least one frame) around each true change. While a car is half in, "occupied" is a matter of definition, and a counter that waits a few seconds to be sure is doing its job. So this number shows how often the counter is wrong when nothing is happening.
- **Count error:** the mean |reported − true| number of occupied bays per frame.
- **Flicker:** the number of reported state changes divided by the number of true ones. 1.0 is ideal; above 1 means the counter flickers, and below 1 means it misses short visits.
- **Delay:** the mean time from a true change to the reported change.

## Final test set

| Clip | Accuracy | Steady accuracy | F1 (occupied) | Count error (bays) | Flicker | Delay (s) |
|---|---|---|---|---|---|---|
| busy_lot_c | 95.8% | 99.85% | 0.968 | 1.04 | 1.00 | 12 |
| busy_lot_d | 95.9% | 99.80% | 0.970 | 0.61 | 0.98 | 16 |
| day2_lot_a | 97.7% | 99.95% | 0.977 | 0.56 | 0.99 | 57 |
| day2_lot_b | 97.5% | 100.00% | 0.975 | 0.51 | 0.99 | 63 |
| lot_c | 97.3% | 100.00% | 0.973 | 0.76 | 1.00 | 54 |
| lot_d | 97.0% | 100.00% | 0.970 | 0.48 | 1.00 | 57 |
| overcast_lot_d | 97.9% | 100.00% | 0.980 | 0.34 | 1.00 | 40 |
| stress_lot_c | 95.8% | 99.74% | 0.970 | 1.12 | 0.97 | 15 |
| stress_lot_d | 96.2% | 99.80% | 0.972 | 0.58 | 0.96 | 12 |
| **All test clips** | **96.4%** | **99.90%** | **0.971** | **0.67** | **0.99** | |

**Where the errors are:** almost all of them are in the seconds around a car pulling in or out. Outside those windows the counter is wrong in 1 bay-frame in 1,000. On the full days the counter reports a change on the same 2-minute photo or the next one (40–63 s on average, about half a frame). In real-time video it takes 12–16 s, mostly the 8 s dwell time plus the moving average.

The lots C and D numbers are as good as the new days of the training lots A and B, so the model is not tied to the lots or camera angles it was trained on.

## Ablations (all final test clips together)

| Setting | Accuracy | Steady accuracy | F1 | Count error | Flicker |
|---|---|---|---|---|---|
| Full pipeline | 96.4% | 99.90% | 0.971 | 0.67 | 0.99 |
| No temporal smoothing | 96.2% | 99.90% | 0.970 | 0.73 | **1.14** |
| No motion hold | 96.4% | 99.90% | 0.971 | 0.67 | 0.99 |
| Edge/texture only (no background model) | 96.5% | **99.61%** | 0.972 | 0.59 | 0.98 |
| Background model only (empty picture taken from the first frame) | **75.8%** | 83.26% | 0.811 | 2.56 | 0.81 |

What each part is worth:

- **Temporal smoothing** removes the flicker: without it the counter reports 14 % more changes than really happen (people walking through, shake, compression). It also lowers the count error. Overall accuracy barely moves, because flicker costs only a frame or two each time; for a "free spaces" sign, though, flicker is exactly what users notice.
- **Background model (selective update)** cuts the errors when nothing is happening about 4×, from 0.39 % to 0.10 % of bay-frames. Around changes it does slightly worse than edges alone, so the all-frame accuracy and count error come out a little behind (96.4 % vs 96.5 %, 0.67 vs 0.59). The trade is worth it for a sign that shows free spaces: a wrong reading that lasts all afternoon matters more than one that lasts a few seconds.
- **Background alone fails.** Taking the first frame as "empty", MOG2-style, makes every car present at the start part of the background. That bay then reads as free while the car stays and as occupied after it leaves. Selective update avoids this: a bay's empty picture is only learned while the edge/texture model is confident the bay is empty.
- **Motion hold (MOG2)** made **no measurable difference** here. The dwell time already absorbs the short manoeuvres in these clips. It is kept for real footage, where a car can sit half in a bay while the driver adjusts. That needs testing on real video.

## The stretch goal: occupancy over a day

`run.py` logs every frame to `occupancy.csv` and draws `occupancy_chart.png`. On the lot C test day (chart in the README), the counted occupancy follows the true curve: the morning arrivals, full from about 11:00 to 13:30, then emptying by 17:30. It runs slightly above the truth, by about one bay, because cars that are pulling in are counted a frame early.

## Limits of these numbers

- **Synthetic footage only.** The cars are drawn from straight above and then tilted, so they have no height and hide nothing behind them. Real angled footage has occlusion, reflections, headlights and rain, none of which are modelled.
- **The included model was trained on synthetic clips.** On a real camera, check it first, and if needed retrain with `train.py` on a few dozen frames labelled by hand.
- **Real test still to come:** my own campus clip, and PKLot if its host becomes reachable.
