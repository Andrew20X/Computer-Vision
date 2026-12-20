# Crowd Density Estimator

Estimates how many people are in a photo or video, where they stand and how tightly, and
warns when a crowd fills up quickly. At gatherings such as the Hajj the danger is local:
one corridor can be overcrowded while the whole site looks normal. So the output is a
map with safe, caution and overcrowded zones, and the trend over time, next to the total.

![demo](docs/demo.gif)

## Result

**Average error of 9.5 people on street photos (124 people per photo) and 60.3 on dense crowds
(433 per photo)**, on 498 test photos of ShanghaiTech. Counting from edges and texture alone
is off by 57.1 and 207.8.

## How to run

```bash
git clone https://github.com/Andrew20X/Computer-Vision.git
cd Computer-Vision/crowd-density-estimator
pip install -r requirements.txt
python main.py --input samples/crowd_2.jpg --people 118:265,303:572 --out results
```

It prints the count, the highest density and the level, and saves the coloured picture.

`--people` gives the scale of the ground: the head and feet rows, in pixels, of two standing
people, one far and one near. Without it you still get the count and the heat map, but no
people per square metre.

| Command | What it does |
|---|---|
| `python main.py --input samples/mall.mp4 --window 30` | Video: count over time, chart and growth alarm |
| `python get_data.py` | Download ShanghaiTech and the Mall video (0.5 GB) |
| `pip install -r requirements-train.txt` | scikit-learn, for the next two commands |
| `python train.py` | Train (about 40 minutes on an RTX 4070 laptop GPU) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

1. **Baseline:** edge density, gradients and texture in 64 x 64 blocks, with a boosted-tree
   regression to people per block.
2. **Density network:** the first ten convolutions of VGG-16, pretrained on ImageNet, then five
   dilated convolutions. The output is people per 8 x 8 pixel cell, and its sum is the count.
   This is the idea of CSRNet with a narrower second half (9 million weights).
3. **Training target:** every marked head becomes a small blob of mass one. The loss compares
   cells and also the counts in larger blocks, so a head that is a few pixels off costs
   little and a missing head costs a lot.
4. **People per square metre:** on flat ground, body height in pixels grows linearly below the
   horizon. Two people are enough to solve for the horizon and the camera height, and from
   those comes the ground area behind each cell.
5. **Levels:** caution from 2 people per square metre and overcrowded from 4. Change them with
   `--limits`. The photo gets the worst level that at least 10% of the people stand in.
6. **Growth alarm:** a line is fitted to the counts of the last window. More than 25% growth
   raises the alarm, also when the density is still safe.

## Evaluation

MAE is the average error in people, RMSE weights large errors more.

| Test set | Photos | People per photo | Method | MAE | RMSE | Error as share of people |
|---|---|---|---|---|---|---|
| Part A, dense crowds | 182 | 433 | edges and texture | 207.8 | 305.3 | 48.0% |
| Part A, dense crowds | 182 | 433 | **network** | **60.3** | 95.0 | 13.9% |
| Part B, streets | 316 | 124 | edges and texture | 57.1 | 73.7 | 46.1% |
| Part B, streets | 316 | 124 | **network** | **9.5** | 15.2 | 7.7% |

The relative error in part A hardly depends on the size of the crowd: 14.0% below 250 people,
14.4% up to 600 and 13.5% above. Ten percent of the training photos were held back to
choose the best training step, and the test photos were scored once.

**A camera it was not trained for.** The Mall video shows a shopping centre, 500 frames, 31
people on average:

| Method | MAE | Correlation with the real count |
|---|---|---|
| edges and texture | 5.4 | 0.59 |
| network | 8.2 | 0.86 |

The network misses about eight people per frame almost all the time, so its total is worse
than the baseline's here, but it follows the ups and downs much better. That is what the growth
alarm needs: run on the estimated counts it finds 94 of the 102 alarm frames that the real
counts give, with 14 false ones.
The baseline finds 13. Its answers all lie between 23 and 35, close to the average.

![mall](docs/mall.png)

**Limits**

- The count on a new camera can be off by a constant share. Compare a few frames with a manual
  count before trusting the total.
- People per square metre is not validated, because no public photo comes with a measured ground
  area. The geometry is tested on a synthetic crowd with a known density. It assumes flat ground,
  a body height of 1.7 m and a lens of about 53 degrees.
- In `crowd_2.jpg` the network finds 389 of 470 people. Most of the missing ones are in the far
  rows, where heads overlap.
- Mannequins in a shop window are counted as people.
- The limits of 2 and 4 people per square metre are common rules of thumb. A safety plan for a
  real event needs a specialist, and this is a student project.
- No photo of the Hajj was used for training or testing.

## Project structure

```
crowd/
  model.py      density network
  classical.py  edge and texture baseline
  ground.py     people per square metre from two reference people
  levels.py     safety levels and growth alarm
  data.py       ShanghaiTech and Mall loaders
  draw.py       heat map, levels, chart
main.py  get_data.py  train.py  evaluate.py  make_samples.py  make_demo.py
models/density.pt   19 MB, half precision
samples/            three test photos and 80 frames of the Mall video
```

## What I learned

A model can be worse at the total and still more useful. On the unseen mall camera the simple
baseline had the smaller error, only because it always answered something near the average, and
it missed most of the moments when the place filled up.

## Data credits

- ShanghaiTech: Y. Zhang et al., *Single-Image Crowd Counting via Multi-Column Convolutional Neural
  Network*, CVPR 2016. `samples/crowd_*.jpg` are three of its test photos.
- Mall: K. Chen et al., *Feature Mining for Localised Crowd Counting*, BMVC 2012.
  `samples/mall.mp4` contains 80 of its frames.
- CSRNet, the model this one follows: Y. Li et al., CVPR 2018.
- Both datasets were published for research. The samples and the GIF are not covered by the MIT
  licence.

## Built with

Python · PyTorch · OpenCV · SciPy · scikit-learn — CSE381 Computer Vision, MSA University
(Capstone catalog project #17: Hajj/Umrah Crowd Density Estimator)
