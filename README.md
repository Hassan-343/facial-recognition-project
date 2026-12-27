# Facial recognition project
A Siamese network with triplet loss, trained on LFW, served by FastAPI with a web frontend.

## Structure
explore.py, split.py (data) | data.py, dataset.py (triplets) | model.py, mining.py, train.py (training)
common.py, test.py (evaluation) | app.py, static/ (web app) | runs/, results/ (outputs)

## Install
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Train
    python train.py

## Test (also saves the thresholds the app needs)
    python test.py
    python plot_history.py

## Run
    uvicorn app:app
Open http://127.0.0.1:8000 (internet is needed for the CDN libraries).

## Design choices
- 128-d embedding: small and fast to compare, a common size for face embeddings (used by FaceNet).
- Margin: TODO state the value from train.py and why. L2-normalised distances lie between 0 and 2.
- Mining (5 epochs, validation triplet accuracy): easy 83.2%, semi-hard 91.5%, hard 91.9%.
  Semi-hard was chosen for the final run: close to hard here, and less prone to collapse.

## Results
TODO copy from results/metrics.json and add the plots from results/.
