# Computer Vision Projects

Ten projects from the CSE381 Computer Vision capstone catalog, MSA University. They go from
classical image processing (homography, background subtraction, demosaicing) to
fine-tuned networks. Each folder is a complete project with its own README, demo, tests
and evaluation on data that was kept away from tuning and training.

| Project | Tier | What it does | Measured result |
|---|---|---|---|
| [bubble-sheet-grader](bubble-sheet-grader) | 1 | Grades bubble sheets from phone photos | 99.8% of questions read correctly (synthetic photos), doubtful marks go to a human |
| [ring-road-lane-detector](ring-road-lane-detector) | 1 | Finds the driving lane in dashcam video, warns on drift | 87.6% of lane points within 20 px on 72 unseen clips |
| [landmark-panorama-stitcher](landmark-panorama-stitcher) | 1 | Stitches unordered photos, homography and RANSAC written by hand | 0.07 px median alignment error, 60 of 60 sets ordered correctly |
| [smart-parking-counter](smart-parking-counter) | 2 | Reports free parking bays from one camera | 95.3% of readings correct on 5 unseen cameras |
| [build-your-own-isp](build-your-own-isp) | 2 | Web app that develops a phone RAW file step by step | 35.8 dB demosaicing, 5.5 dB above bilinear |
| [leaf-disease-classifier](leaf-disease-classifier) | 3 | Names tomato leaf diseases, with a heat map | 97.9% on lab photos, 75% on field photos |
| [arabic-handwriting-ocr](arabic-handwriting-ocr) | 3 | Reads handwritten Arabic letters and words | 97.8% of letters, 98.2% of composed words with a word list |
| [junction-vehicle-counter](junction-vehicle-counter) | 3 | Counts and classifies vehicles at a junction | 87.6% count accuracy on 6 unseen cameras |
| [crowd-density-estimator](crowd-density-estimator) | 3 | Counts a crowd, maps its density and warns when it fills up fast | Off by 9.5 of 124 people on street photos, 60.3 of 433 in dense crowds |
| [chest-xray-screening](chest-xray-screening) | 3 | Flags chest X-rays with signs of pneumonia (study project) | ROC AUC 0.971 on 624 test images |

<table>
<tr>
<td width="50%"><img src="junction-vehicle-counter/docs/demo.gif" alt="Vehicle counter"></td>
<td width="50%"><img src="ring-road-lane-detector/docs/demo.gif" alt="Lane detector"></td>
</tr>
<tr>
<td><img src="leaf-disease-classifier/docs/demo.gif" alt="Leaf disease classifier"></td>
<td><img src="arabic-handwriting-ocr/docs/demo.gif" alt="Arabic handwriting reader"></td>
</tr>
<tr>
<td><img src="crowd-density-estimator/docs/demo.gif" alt="Crowd density estimator"></td>
<td><img src="chest-xray-screening/docs/demo.gif" alt="Chest X-ray screening"></td>
</tr>
</table>

## How to run a project

```bash
git clone https://github.com/Andrew20X/Computer-Vision.git
cd Computer-Vision/junction-vehicle-counter
pip install -r requirements.txt
```

Then follow the README in the folder. The projects pin different package versions, so a
virtual environment per project is the safe choice. Every project runs on its bundled
samples without downloading a dataset. Tested with Python 3.12 on Windows 11.

## Licence

The code is under the [MIT licence](LICENSE). Some sample images, videos and trained
weights come from public datasets with their own terms, which each project README lists
under "Data credits".

## Built with

Python · OpenCV · NumPy · SciPy · PyTorch · scikit-learn · Gradio — CSE381 Computer Vision, MSA University
