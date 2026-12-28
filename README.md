# Geolocation Predictor

Upload a street-level photo, and this app predicts where in the world it was taken.

It uses a neural network (ResNet-50) trained on about 81,000 street photos from 50 countries. The model does not predict coordinates directly. It chooses one of 407 areas of the map, called geocells, and answers with the average location of the training photos in that area.

## Run the demo

You need Python 3.12 or newer. The trained model is included, and no GPU is required.

```
git clone https://github.com/ojnguyen/geolocation-predictor.git
cd geolocation-predictor
python -m venv .venv
```

Activate the environment:

• Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
• Windows (Command Prompt): `.\.venv\Scripts\activate.bat`
• Windows (Git Bash): `source .venv/Scripts/activate`
• Mac or Linux: `source .venv/bin/activate`

Then install the packages and start the app:

```
pip install -r requirements.txt
python demo/app.py
```

Open http://127.0.0.1:5000 and upload a photo. Then, you can enter the true location to see how far off each guess was.

To predict one photo without the browser, you can use the command line version:

```
python demo/predict_cli.py path/to/photo.jpg
```

## How it works

```
DATA                         TRAINING                     DEMO
download.sh                  train.py                     app.py
  -> prepare_data.py           -> best.pt, cells.json       -> predictor.py
  -> build_geocells.py                                      -> top 5 guesses
```

1. **Data:** keep the 50 countries with the most photos, shrink each photo, and split the photos into training and validation sets. Photos from the same drive stay together.
2. **Geocells:** divide the map into areas using only training photos. Places with many photos get smaller areas.
3. **Training:** start from a ResNet-50 pretrained on ImageNet. Train using mini-batch gradient descent. Make a new final layer that matches geocell output and train only on it first, then the whole model. The loss combines picking the right cell with the distance from the true location.
4. **Demo:** a Flask server checks each upload, runs the model, and returns the five most likely locations.

| Folder | Contents |
|---|---|
| `demo/` | The web app and command-line tool |
| `src/geo/` | Core code: data loading, geocells, model, loss, training and metrics |
| `scripts/` | Data preparation, experiments, evaluation and charts |
| `checkpoints/q500_main/` | The trained model and its cell centers |
| `results/` | Scores and charts from every experiment |
| `configs/` | Training settings |

## Results

Measured on 137,157 test photos the model never trained on, from the same 50 countries:

| | This model | Always guess the US |
|---|---|---|
| Correct country | 52.5% | 17.4% |
| Median error | 984 km | 7,978 km |
| Within 750 km | 44.5% | 3.9% |
| GeoScore (out of 5,000) | 2,356 | 544 |

The median error on validation photos was lower, at 363 km. Those photos come from the same areas as the training photos, so the test result is the fairer measure.

## Limits
- It learned from about 81,000 photos, less than 2% of the roughly 4.9 million training photos in OpenStreetView-5M. More data would probably help, as the validation GeoScore rose from 2,379 with 10,000 photos to 2,937 with 40,000 and 3,247 with all 81,000.
- It only knows 50 countries. A photo from anywhere else still gets a guess, sometimes a confident one.
- It is weakest in South America, where the median error is about 3,200 km.
- It sees only the middle square of each photo.

## Training and evaluation

The dataset is not included because of its size. To train the model yourself, run these
in order. The first one downloads the photos (about 17.5 GB), and the rest use them:
```
bash scripts/download.sh
python scripts/prepare_data.py
python scripts/build_geocells.py
python -m src.geo.train
```

To recalculate the test scores from the saved predictions, download `test.csv` from
[OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), save it as
`data/processed/test.csv` (create the folder if needed), and run:
```
python scripts/evaluate.py --preds results/q500_main/preds_test.csv
```

## Credits

This started as a five-person team project for CS 4343 (Deep Learning) at Worcester Polytechnic Institute, by Owen Nguyen (me), Raghavan Rajkumar, Madison Shaw, Jack Trask and Bryce Kassiotis.

**My part in the team project**

- Individually built the demo web app and command-line tool (`/demo`)
- Worked on the two-stage model architecture, setup, loss function, and training *(My computer didn't train it, as Bryce had a better GPU)*
- Worked on the data preparation
- Helped design geocells
- Helped plan and review hyperparameter and geocell granularity tests

**What I changed afterward, on my own**

- Cleaned up and documented the code
- Fixed bugs in the evaluation script
- Updated the default training settings to match the final model
- Improved the demo's input checks and error messages
- Redesigned the demo website

Photos and coordinates come from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), licensed CC-BY-SA 4.0.