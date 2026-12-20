# Arabic Handwriting Reader

Reads handwritten Arabic letters and short words written with separate letters, as on
forms and exam sheets. Most OCR tools are built for Latin script and leave Arabic
handwriting out, although many archives and paper forms in Egypt depend on it. The
project goes from classical segmentation through a fine-tuned CNN to whole words.

![demo](docs/demo.gif)

## Result

**97.8% of letters right** for adult writers the model never saw (3,360 letters, 92.4% for a
classical baseline), and **98.2% of words right** with a 401-word list (87.0% without it).

## How to run

```bash
git clone https://github.com/Andrew20X/Computer-Vision.git
cd Computer-Vision/arabic-handwriting-ocr
pip install -r requirements.txt
python read.py samples/*.png --out results
```

It prints the letters and the word for each image and saves an annotated copy. Letters the
network is unsure of are boxed in orange. To read your own photo, write the letters apart
with a dark pen and pass the image. `--words mylist.txt` uses another word list and
`--words none` switches the correction off.

| Command | What it does |
|---|---|
| `python get_data.py` | Download AHCD and Hijja (14 MB) |
| `pip install -r requirements-train.txt pytest` | Extra packages for training, evaluation and the tests |
| `python train.py` | Train (10 minutes on an RTX 4070 laptop GPU) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests |

## Pipeline

1. **Binarise:** divide by the estimated paper brightness, so shadows vanish, then Otsu.
2. **Segment:** connected components. Dots and hamzas are separate components in Arabic, so
   every small one joins the letter body above or below it. Letters are sorted right to left.
3. **Normalise:** each letter is scaled to 24 pixels and centred in 32 x 32.
4. **Classify:** MobileNetV2 pretrained on ImageNet, fine-tuned on 28 letters. The augmentation
   rotates, shears and changes the pen thickness. It never mirrors.
5. **Word list:** an alignment finds the word that best fits all letter probabilities. Mistaking
   beh for teh costs little, beh for lam costs a lot. If no word fits well, the
   letters stay as they were read, so names and rare words are not replaced.

## Evaluation

| Model | AHCD test, adults (3,360 letters) | Hijja test, children (9,145 letters) |
|---|---|---|
| HOG + kNN, trained on AHCD | 92.4% | 32.7% |
| MobileNetV2, trained on AHCD | 97.5% | 48.3% |
| MobileNetV2, trained on both | **97.8%** | **90.2%** |

The authors of AHCD report 94.9% with their own CNN. Hijja contains children's writing in all
the connected forms of each letter, which AHCD lacks, so a model trained on AHCD fails there.

| Words composed from AHCD test letters (2,000) | As read | With the word list | Word missing from the list |
|---|---|---|---|
| MobileNetV2, trained on AHCD | 85.5% | 98.0% | 78.5% |
| MobileNetV2, trained on both | 87.0% | **98.2%** | 80.6% |

The last column removes the true word from the list, to see how often the list spoils a correct
reading. Segmentation finds the right number of letters in 98.9% of the words.

![letters](docs/letters.png)

The most frequent confusions are letters that differ only by a dot: zah/tah, dad/sad, thal/zain.

**Limits**

- The words are composed by the program: single letters of different writers are placed on a line
  with paper texture, uneven light and a slight tilt. They are not photos of real words, which
  would be harder.
- Normal, joined Arabic handwriting is not supported. It needs a sequence model (CRNN with CTC)
  instead of connected components.
- Spelling variants are merged: أ إ آ become ا, ة becomes ه, ى becomes ي, as in the training data.
- AHCD keeps test writers separate. The public Hijja file has no writer ids, so its test letters were
  drawn at random and some children probably appear on both sides. 90.2% is therefore
  optimistic.

## Project structure

```
ocr/
  segment.py    binarisation, dots to letters, normalisation
  model.py      MobileNetV2
  reader.py     image to word, word-list correction
  words.py      composes word images
  data.py       AHCD and Hijja loaders
  alphabet.py   label orders and spelling variants
  draw.py       Arabic text on images
  words_ar.txt  the word list
read.py  get_data.py  train.py  evaluate.py  make_samples.py  make_demo.py
models/         joint.pt (final), ahcd.pt (comparison), 4.6 MB each
samples/        seven composed words
```

## What I learned

My first run on the children's letters scored 4%, no better than guessing. Drawing a few letters
from both datasets side by side showed why: one is white on black, the other black on white.
Since then I look at the pictures before I look at the accuracy.

## Data credits

- AHCD: A. El-Sawy, M. Loey, H. El-Bakry, *Arabic Handwritten Characters Recognition using
  Convolutional Neural Network*, WSEAS, 2017. [Repository](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset).
  The images in `samples/` are composed from a few of its test letters.
- Hijja: N. Altwaijry, I. Al-Turaiki, *Arabic handwriting recognition system using convolutional
  neural network*, Neural Computing and Applications, 2021. [Repository](https://github.com/israksu/Hijja2).
- Neither repository states a licence, so the data itself is not included here and the MIT licence
  does not cover it.
- The font in `ocr/font/` is DejaVu Sans, under its own free licence.

## Built with

Python · PyTorch · OpenCV · scikit-learn · Pillow — CSE381 Computer Vision, MSA University
(Capstone catalog project #14: Arabic OCR Character/Word Classifier)
