# Junction Vehicle Counter

Counts the vehicles that cross a line in the view of one fixed camera and says how many
were cars, vans, buses and trucks. Traffic counts decide signal timing and road plans,
and in many cities they are still done by hand. This runs on a laptop CPU: background
subtraction finds what moves, a small CNN decides what it is.

![demo](docs/demo.gif)

## Result

**Count accuracy of 87.6% on six cameras that were not used for tuning or training**
(90.2% of the counts match a real vehicle, 83.1% of real vehicles are counted, 266 vehicles
in day, rain and night video), against 68.0% for background subtraction alone.
64 frames per second on a laptop CPU.

## How to run

```bash
git clone https://github.com/Andrew20X/Computer-Vision.git
cd Computer-Vision/junction-vehicle-counter
pip install -r requirements.txt
python main.py --input samples/junction.mp4 --config samples/junction.json --out results
```

It writes `results/counted.mp4` (the annotated video), `vehicles.csv` (time, line and type
of every counted vehicle) and `summary.csv`.

For your own camera, copy `samples/junction.json` and set the counting lines. Coordinates
are fractions of the frame: `[0.5, 0.5]` is the centre. `ignore` lists polygons to leave
out, such as a pavement or a distant queue.

| Command | What it does |
|---|---|
| `python get_data.py` | Download the needed parts of UA-DETRAC (about 2 GB) |
| `python evaluate.py` | Reproduce the tables below (`--motion-only` for the baseline) |
| `python train_classifier.py` | Retrain the CNN (`pip install -r requirements-train.txt`) |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

1. **MOG2 background subtraction** marks the moving pixels. Its shadow label is dropped,
   so a car and its shadow do not become one wide vehicle.
2. **Morphology:** opening removes specks, closing joins windscreen, bonnet and roof.
3. **Size filter with perspective:** the smallest accepted blob shrinks towards the horizon.
4. **Tracking:** a constant-velocity Kalman filter per vehicle, matched to the new blobs
   with the Hungarian method. A track survives 12 frames without a blob.
5. **Classification:** every third frame the crop of each track goes through a MobileNetV3
   pretrained on ImageNet and fine-tuned on 30,000 crops, 9,400 of them plain road. The last eight votes are
   averaged. A fifth class, *road*, catches headlight glare and shadows, and tracks
   with that label are not counted. The network runs in OpenCV, so PyTorch is only
   needed for training.
6. **Line crossing:** a vehicle counts once when the path of its centre crosses the line.
   A second blob on a vehicle that was just counted is skipped.

## Evaluation

Data: UA-DETRAC, video of roads and junctions filmed from bridges, with every vehicle
annotated. The annotated boxes go through the same line-crossing rule, and a count is
correct when a real vehicle crosses that line within one second.

| Camera | Scene | Line | Real | Counted | Correct | Missed | Extra |
|---|---|---|---|---|---|---|---|
| 41073 | fast road, day | far | 65 | 49 | 49 | 16 | 0 |
| 41073 | fast road, day | near | 38 | 34 | 33 | 5 | 1 |
| 63544 | road, rain, pole in view | all lanes | 14 | 13 | 13 | 1 | 0 |
| 40712 | junction approach, day | main road | 22 | 23 | 20 | 2 | 3 |
| 40712 | junction approach, day | side road | 7 | 8 | 7 | 0 | 1 |
| 40854 | junction, day | left | 34 | 36 | 31 | 3 | 5 |
| 40854 | junction, day | right | 40 | 40 | 36 | 4 | 4 |
| 39771 | road, dusk, headlights | towards | 17 | 14 | 13 | 4 | 1 |
| 39771 | road, dusk, headlights | away | 1 | 2 | 1 | 0 | 1 |
| 39851 | road, night, headlights | towards | 24 | 21 | 15 | 9 | 6 |
| 39851 | road, night, headlights | away | 4 | 5 | 3 | 1 | 2 |

| Version | Precision | Recall | Count accuracy |
|---|---|---|---|
| MOG2 + tracking, every blob counts | 75.2% | 90.2% | 68.0% |
| + CNN and double-count check | **90.2%** | 83.1% | **87.6%** |

Count accuracy is one minus the sum of the per-line count errors divided by the real count.

**Vehicle type** was right for 92.3% of the 221 correct counts. Read that next to the fact
that 88.7% of them are cars:

| Real \ Predicted | car | van | bus | truck |
|---|---|---|---|---|
| car | 188 | 5 | 1 | 2 |
| van | 6 | 12 | 0 | 0 |
| bus | 2 | 0 | 4 | 0 |
| truck | 0 | 0 | 1 | 0 |

**How the test set came about.** The first test run counted 106 vehicles instead of 54
on a dusk camera (40962): every pair of headlights threw a moving patch of light on the
road. I moved that camera to the development set, added the *road* class and brought in
two new headlight cameras (39771, 39851) for the test. The four daytime test cameras were
also part of that first run, but no setting was chosen on them. Other sequences from the
test cameras were left out of the CNN training.

**Limits**

- Vehicles side by side or bumper to bumper merge into one blob. That is most of the
  missed vehicles on the far lanes of camera 41073.
- Night is still the weakest case: 9 of 24 approaching vehicles were missed on camera 39851.
- A vehicle that stops for a long time fades into the background model.
- Motorcycles are not a class, because UA-DETRAC does not annotate them. At a busy junction
  a cyclist is sometimes counted as a car. In the 20 s sample clip the program counts 48
  vehicles, the annotation has 40, and 39 of those match.
- The footage is from Beijing and Tianjin. It has not been tested on a Cairo junction, where
  microbuses, tuk-tuks and weaker lane discipline would need new crops.

## Project structure

```
traffic/
  detector.py    MOG2, morphology, size filter
  tracker.py     Kalman filter + Hungarian matching
  classifier.py  ONNX network, votes per track
  counter.py     line crossing
  monitor.py     frame in, counted vehicles out
  draw.py        overlay and table
main.py  evaluate.py  dataset.py  get_data.py  train_classifier.py  make_demo.py
configs/               counting lines of the evaluated cameras
models/vehicle_type.onnx   3.7 MB
samples/               20 s of a test camera with its configuration
```

## What I learned

Background subtraction detects change, not vehicles, and at dusk a beam of light on the
road changes more pixels than a dark car does. Giving the classifier a "this is just road"
answer fixed more than any threshold I tried in the detector.

## Data credits

UA-DETRAC: L. Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object
Detection and Tracking*, Computer Vision and Image Understanding, 2020. Licensed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The clip in `samples/`
(sequence MVI_40854, re-encoded) and `docs/demo.gif` (annotated) are derived from it, stay
under that licence and are not covered by the MIT licence.

## Built with

Python · OpenCV · NumPy · SciPy · PyTorch (training) — CSE381 Computer Vision, MSA University
(Capstone catalog project #16: Cairo Junction Vehicle Counter & Classifier)
