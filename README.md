# Audio Emotion Classification

**AudioVoice AI** is a local Flask app that estimates vocal expression from speech. Record a voice or upload a clip, compare seven emotion scores, and replay individual segments to hear where the prediction changes.

**Supported labels** — 😠 Angry · 🤢 Disgust · 😨 Fear · 😊 Happy · 😐 Neutral · 😢 Sad · 😮 Surprise

![Waveform and mel spectrogram of a speech sample from the project](static/speech-spectrum.png)

## Quick start on Windows

Open PowerShell in the project root. With the existing virtual environment and trained model, run

```powershell
.\venv\Scripts\python.exe app.py
```

For a fresh setup, install 64-bit Python and run the following instead. The local environment uses Python 3.14.5 and scikit-learn 1.8.0.

```powershell
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe app.py
```

Open [AudioVoice AI](http://127.0.0.1:5000/) in your browser. Press **Ctrl+C** in the terminal to stop the server.

Flask loads `best_model.pkl` at startup. If it is missing, follow [Training](#training) first. Only load trusted model files. The app runs without the raw dataset. The dashboard reads training counts from `Y_data.npy` when available.

## Try the detector

1. Open the [Live Detector](http://127.0.0.1:5000/detector). Optionally enable **Reduce background noise** or **Transcribe English speech offline**.
2. Choose **Start recording** and grant microphone access. Speak for several seconds, then choose **Stop & analyze**. Live estimates refresh about every three seconds. Alternatively, select **Upload audio**, choose a WAV file from `data/` and click **Analyze audio**.
3. Compare the seven probability bars. Select a timeline segment to play the original recording from that point.
4. Download a PDF or visit the [Dashboard](http://127.0.0.1:5000/dashboard) to review previous results and emotion counts. The [About page](http://127.0.0.1:5000/about) explains the analysis.

**Audio limits** — 0.25 to 120 seconds, 8–192 kHz, up to eight channels and a 25 MiB limit for the entire upload request. WAV is the simplest choice. Other formats depend on browser playback and SoundFile decoding support.

## How predictions work

The server mixes channels to mono and resamples to 22,050 Hz. Optional noise reduction estimates the background level in each frequency band to reduce steady sounds such as a fan. Playback and transcription use the original signal.

The app splits the clip into roughly three-second windows. Very quiet windows appear on the timeline and are excluded from scoring. After trimming silence, Librosa averages each feature over time to produce **180 values per active window**.

| Feature | Values | What it describes |
| --- | ---: | --- |
| Mel-frequency cepstral coefficients (MFCCs) | 40 | Vocal timbre and spectral shape |
| Chroma | 12 | Energy across pitch classes |
| Mel spectrogram | 128 | Energy across frequency bands |

The current **Random Forest** estimates a probability for each class. The app averages the probabilities across active windows, weighted by duration. A 70% happy score describes model confidence. It cannot establish how the speaker felt or how much of the recording sounded happy. Accent, delivery and recording conditions can affect predictions.

## Transcription and privacy

- Vosk downloads the US English model `vosk-model-small-en-us-0.15` (about 40 MB) on first use if missing. Subsequent transcription runs locally at 16 kHz. Transcript words do not influence emotion scores.
- The browser sends audio to the local Flask server. Live previews are temporary. Completed analyses save scores, timeline data and any requested transcript in `history.sqlite3`. The database excludes raw audio.
- A browser cookie links up to 50 saved analyses to that browser. Use **Clear history** before deleting cookies to remove saved rows. Losing the cookie leaves the rows in SQLite.
- The interface loads Bootstrap, Chart.js and fonts from external services. Offline styling and navigation may differ.

## Training

The local Toronto Emotional Speech Set (TESS) contains **2,800 WAV files** across 14 speaker/emotion folders. The saved arrays contain 400 examples per label. `X_data.npy` has shape `(2800, 180)` and `Y_data.npy` has shape `(2800,)`.

### Rebuild the arrays only if needed

Skip this step if both arrays are already available. Choose the command that matches the dataset layout. Extraction replaces the existing arrays.

**Direct layout** — folders such as `data/OAF_angry/` and `data/YAF_happy/`

```powershell
.\venv\Scripts\python.exe data_loader.py
```

**Nested layout** — folders such as `data/TESS Toronto emotional speech set data/OAF_angry/`

```powershell
@'
import numpy as np
from data_loader import load_data

X, y = load_data('data/TESS Toronto emotional speech set data')
assert X.shape == (2800, 180) and len(y) == 2800
np.save('X_data.npy', X)
np.save('Y_data.npy', y)
'@ | .\venv\Scripts\python.exe -
```

The loader recognizes `OAF_*` and `YAF_*` folders and normalizes surprise labels. It also supports a `RAVDESS/` actor directory, which can add a calm class. Use TESS alone to reproduce the seven-class configuration.

### Compare classifiers

Back up `best_model.pkl` if you want to keep the current model. Training replaces it when a winner is selected.

```powershell
.\venv\Scripts\python.exe train_models.py
```

The script splits examples 80/20 with `random_state=42`, compares an RBF SVM, Random Forest, K-nearest neighbors, multilayer perceptron and Gaussian Naive Bayes, then saves the highest-scoring classifier. Restart Flask to load it.

The split is by recording, so the same speaker can appear on both sides. The test split also determines the winner. Treat the printed accuracy as a comparison between models. Evaluating performance on new speakers requires a separate set of speakers excluded from training and selection.

## Tests

```powershell
.\venv\Scripts\python.exe -B -m unittest test_studio
```

The integration test uses a temporary SQLite database. It checks page loading, quiet audio handling, live previews, probability totals, transcription, PDF generation, browser isolation and history deletion. It requires a working classifier and access to the Vosk model. Check microphone permissions and playback separately in a browser.

## Project files

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Flask routes, audio processing, Vosk, SQLite history and ReportLab PDFs |
| [feature_extraction.py](feature_extraction.py) | Shared feature extraction for training and prediction |
| [data_loader.py](data_loader.py) | Dataset scanning, labels and NumPy array generation |
| [train_models.py](train_models.py) | Model comparison and serialization with Joblib |
| [templates/](templates/) | Navigation, home, detector, dashboard and About pages |
| [static/](static/) | Browser recording, playback, charts, styles and speech visualization |
| [test_studio.py](test_studio.py) | Flask integration test |
| [requirements.txt](requirements.txt) | Python dependencies |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Microphone unavailable | Use localhost, 127.0.0.1 or HTTPS and allow microphone access. |
| Audio too quiet | Move closer to the microphone or retry with noise reduction disabled. |
| No audio files found | Check which folder directly contains the `OAF_*` and `YAF_*` directories. |
| Transcription unavailable | Check Vosk installation and internet access for the first model download. |
| Empty history | Use the same browser profile and hostname. Switching between localhost and 127.0.0.1 changes the cookie context. |

## Author

Developed by **Siddharth Gunjala**.
