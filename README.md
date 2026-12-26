# MessageLens: Message Triage and What-If Lab

MessageLens is a Python application that learns to distinguish spam from legitimate English SMS messages. Enter a message and receive an immediate prediction, a spam score, and the strongest learned word cues. Copy the text into the editing lab, change its wording, and compare both predictions side by side.

The creative feature is the **what-if editing lab**: it makes the classifier inspectable instead of showing only a label. The app runs locally and does not store or upload the user's messages. It also includes an interactive CLI for terminals without a graphical display.

![Desktop application](artifacts/app_preview.png)

## Quick start

Use Python **3.12** for the tested dependency versions. Clone this repository (or extract its ZIP), then open a terminal inside the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`. Tkinter is included with standard Windows Python installations; some Linux distributions require a separate `python3-tk` package. If a desktop display is unavailable, use the CLI:

```bash
python app.py --cli
```

Enter a message and press Enter. `/examples` displays sample inputs and `/quit` exits. No API key, GPU, or network connection is required after installing dependencies. A trained model is already included.

## Training and evaluation

```bash
python train.py
python -m unittest -v
```

Training uses TF-IDF word unigrams/bigrams and logistic regression with balanced class weights. Text is lowercased, rare features are filtered, and the vocabulary is capped at 25,000 features. Training parameters are fixed rather than selected using the test set. The saved model is the model evaluated on the held-out set; it is not subsequently refitted on test messages.

Before splitting, messages are normalized for duplicate detection using case folding and whitespace normalization. Duplicate copies are removed; conflicting-label groups would be excluded. The remaining data is split 80/20 with stratification and random seed 42. The TF-IDF vocabulary and inverse document frequencies are fitted only on training data. Similar but nonidentical templates may still occur across the split, so this random-split evaluation is not a guarantee of future performance.

| Result | Actual measured value |
|---|---:|
| Original messages | 5,574 |
| Usable distinct messages | 5,159 |
| Duplicate rows removed | 415 |
| Training messages | 4,127 |
| Held-out messages | 1,032 |
| Accuracy | **98.55%** |
| Majority-class baseline accuracy | 87.60% |
| Spam precision | 93.80% |
| Spam recall | 94.53% |
| Spam F1 | **0.942** |
| Median single-message model prediction | 0.43 ms |

The timing measures `predict_proba` after the model is loaded, using 100 held-out messages on the development computer. GUI processing, explanation generation, first-call overhead, and other computers can take longer. This is an interactive application, not a hard real-time system.

Confusion matrix: rows are actual labels; columns are predicted labels.

| Actual / predicted | Legitimate | Spam |
|---|---:|---:|
| Legitimate | 896 | 8 |
| Spam | 7 | 121 |

Full metrics are in `artifacts/metrics.json`; individual held-out predictions are in `artifacts/test_predictions.csv`. The included tests cover example predictions, invalid input, unknown vocabulary, determinism, and explanation signs. The desktop controls and both output panels were also exercised, and a real application screenshot is included.

## How explanations work

For a linear logistic-regression classifier, each active feature contributes its TF-IDF value multiplied by its learned coefficient to the spam log-odds. Positive contributions push toward spam; negative contributions push toward legitimate. The interface lists up to five cues in each direction. These are local model contributions, not causal proof, and correlated words or overlapping bigrams can appear together.

The spam score is the classifier's estimated probability, not an independently calibrated guarantee. The decision threshold is 0.5. Scores from 0.35 to 0.65 receive a manual-review note; this is a presentation heuristic, not a tuned safety threshold. Messages with no recognized vocabulary receive no classification. Reducing a message's spam score by editing it does not make its content trustworthy.

## Dataset and attribution

The project uses the **SMS Spam Collection**, credited to Tiago A. Almeida and Jose Maria Gomez Hidalgo. It was downloaded from the original [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), which lists CC BY 4.0 licensing. The same collection is available on [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). The unmodified data and original accompanying readme are included under `data/`; preprocessing changes only the training view.

Reference: Almeida, T. A., Gomez Hidalgo, J. M., and Yamakami, A. (2011), *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Consult the included `data/readme` for the original collection description and attribution.

This is historical English SMS data, not current email, multilingual messaging, or a verified fraud dataset. A legitimate-looking message may still be harmful; unusual legitimate messages can be flagged as spam. The app does not inspect links, verify senders, block messages, or make automatic decisions. Retrain and evaluate on representative, consented contemporary data before deployment.

## Project files

```text
messagelens_project/
  app.py                     Desktop GUI and interactive CLI
  predictor.py               Shared inference and explanation logic
  train.py                   Reproducible training and held-out evaluation
  test_app.py                Application checks
  requirements.txt          Tested dependencies
  README.md                 Setup, results, and limitations
  data/SMSSpamCollection     Original labeled dataset
  data/readme                Original dataset documentation
  artifacts/model.joblib    Trained pipeline
  artifacts/metrics.json    Actual evaluation results
  artifacts/test_predictions.csv
  artifacts/app_preview.png
  artifacts/cli_demo.txt
```

Only load the trusted model included here or one you trained yourself: joblib artifacts can execute code when loaded. If dependencies change, retrain instead of assuming serialized-model compatibility. The only internet-dependent setup step is installing Python packages; the bundled data supports offline retraining.

## Short presentation idea

Show the prize-message prediction, explain its learned cues, then copy it into the editing lab and test a change. Compare the score, show the legitimate example, and finish with the held-out confusion matrix to demonstrate both the strengths and the remaining mistakes. Submit the complete project ZIP so the reviewer can run the interface or reproduce training.
