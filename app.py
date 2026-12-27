from collections import Counter
from contextlib import closing
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import secrets
import sqlite3
import textwrap

from flask import Flask, request, render_template, jsonify, send_file, abort
import joblib
import librosa
import numpy as np
import soundfile as sf
from reportlab.pdfgen.canvas import Canvas
from feature_extraction import signal_features

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
ROOT = Path(app.root_path)
app.config.update(MAX_CONTENT_LENGTH=25*1024**2, DATABASE=ROOT/'history.sqlite3')
model = joblib.load(ROOT/'best_model.pkl')
SR = 22050
icons = dict(angry='😠', disgust='🤢', fear='😨', happy='😊', neutral='😐',
             sad='😢', surprise='😮', quiet='🔇')


@lru_cache(maxsize=1)
def speech_model():
    from vosk import Model
    return Model(model_name='vosk-model-small-en-us-0.15')


def transcribe(audio):
    from vosk import KaldiRecognizer
    decoder = KaldiRecognizer(speech_model(), 16000)
    pcm = librosa.resample(audio, orig_sr=SR, target_sr=16000)
    words = []
    for i in range(0, len(pcm), 4000):
        chunk = (pcm[i:i+4000].clip(-1, 1)*32767).astype('<i2')
        if decoder.AcceptWaveform(chunk.tobytes()):
            words.append(json.loads(decoder.Result())['text'])
    words.append(json.loads(decoder.FinalResult())['text'])
    return ' '.join(words).strip() or 'No words recognized.'


def read_audio(file):
    with sf.SoundFile(file.stream) as source:
        if not 8000 <= source.samplerate <= 192000 or source.channels > 8:
            raise ValueError('Unsupported sample rate or channel count.')
        if not .25 <= source.frames/source.samplerate <= 120:
            raise ValueError('Choose between 0.25 and 120 seconds of audio.')
        audio = source.read(dtype='float32', always_2d=True).mean(axis=1)
        if not np.isfinite(audio).all() or not len(audio):
            raise ValueError('Invalid audio samples.')
        return librosa.resample(audio, orig_sr=source.samplerate, target_sr=SR)


def analyze(audio, clean):
    if clean:
        spectrum = librosa.stft(audio, n_fft=1024)
        magnitude = np.abs(spectrum)
        floor = np.percentile(magnitude, 20, axis=1, keepdims=True)
        gain = np.maximum(.15, 1 - floor/(magnitude+1e-8))
        audio = librosa.istft(spectrum*gain, length=len(audio)).astype('float32')

    # Keep short tails with the previous window.
    windows = np.array_split(audio, max(1, round(len(audio)/(3*SR))))
    timeline, features, active, weights = [], [], [], []
    offset = 0
    for segment in windows:
        item = dict(start=round(offset/SR, 2), emotion='quiet', confidence=None)
        offset += len(segment)
        item['end'] = round(offset/SR, 2)
        timeline.append(item)
        if np.sqrt(np.mean(segment**2)) > .001:
            features.append(signal_features(segment, SR))
            active.append(item)
            weights.append(len(segment))
    if not features:
        raise ValueError('Audio too quiet. Try speaking closer to the microphone.')
    scores = model.predict_proba(features)*100
    for item, row in zip(active, scores):
        item.update(emotion=str(model.classes_[row.argmax()]), confidence=round(float(row.max()), 1))
    avg = np.average(scores, axis=0, weights=weights)
    return dict(emotion=str(model.classes_[avg.argmax()]), confidence=round(float(avg.max()), 1),
                probabilities=dict(zip(map(str, model.classes_), avg.round(1).tolist())),
                timeline=timeline, clean=clean, duration=round(len(audio)/SR, 2))


def database():
    db = sqlite3.connect(app.config['DATABASE'])
    db.execute("""CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP,
        result TEXT)""")
    return closing(db)


@app.get('/')
def home():
    return render_template('home.html')


@app.get('/about')
def about():
    return render_template('about.html')


@app.get('/dashboard')
def dashboard():
    owner = request.cookies.get('studio')
    with database() as db:
        rows = db.execute('SELECT id,created,result FROM reports WHERE owner=? ORDER BY id DESC',
                          (owner,)).fetchall()
    entries = [dict(id=i, date=date, **json.loads(data)) for i, date, data in rows]
    path = ROOT/'Y_data.npy'
    training = Counter(map(str, np.load(path))) if path.exists() else {}
    return render_template('dashboard.html', entries=entries, icons=icons, training=training,
                           counts=Counter(r['emotion'] for r in entries))


@app.delete('/history')
def clear():
    with database() as db:
        db.execute('DELETE FROM reports WHERE owner=?', (request.cookies.get('studio'),))
        db.commit()
    return '', 204


@app.route('/detector', methods=['GET', 'POST'])
def detector():
    if request.method == 'GET':
        return render_template('detector.html', icons=icons, labels=model.classes_)
    file = request.files.get('file')
    if not file:
        return jsonify(error='Select an audio file.'), 400
    try:
        audio = read_audio(file)
        result = analyze(audio, request.form.get('clean') == 'true')
    except sf.LibsndfileError:
        return jsonify(error='Cannot decode audio. Try a WAV file.'), 400
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if request.form.get('preview') == 'true':
        return jsonify(result)
    if request.form.get('speech') == 'true':
        try:
            result['text'] = transcribe(audio)
        except Exception:
            app.logger.exception('Transcription failed')
            result['text'] = 'Transcription unavailable. Check the Vosk installation and model.'
    owner = request.cookies.get('studio') or secrets.token_hex(32)
    with database() as db:
        key = db.execute('INSERT INTO reports(owner,result) VALUES (?,?)',
                         (owner, json.dumps(result))).lastrowid
        db.execute('DELETE FROM reports WHERE owner=? AND id NOT IN '
                   '(SELECT id FROM reports WHERE owner=? ORDER BY id DESC LIMIT 50)', (owner, owner))
        db.commit()
    response = jsonify(**result, id=key)
    response.set_cookie('studio', owner, httponly=True, samesite='Lax', max_age=31536000)
    return response


@app.get('/report/<int:key>')
def report(key):
    with database() as db:
        row = db.execute('SELECT created,result FROM reports WHERE id=? AND owner=?',
                         (key, request.cookies.get('studio'))).fetchone()
    if not row:
        abort(404)
    data = json.loads(row[1])
    output = BytesIO()
    pdf = Canvas(output, pagesize=(595, 842))
    y = 800

    def line(value, heading=False):
        nonlocal y
        if y < 45:
            pdf.showPage()
            y = 800
        color = (.26, .2, .75) if heading else (.1, .15, .25)
        pdf.setFillColorRGB(*color)
        pdf.setFont('Helvetica-Bold' if heading else 'Helvetica', 15 if heading else 11)
        pdf.drawString(45, y, value)
        y -= 27 if heading else 18

    line('AudioVoice AI   /   Emotion analysis', True)
    line(f"{row[0]} UTC    |    {data['duration']} seconds    |    Noise reduction: {data['clean']}")
    line(f"{data['emotion'].title()}    {data['confidence']}% model confidence", True)
    for name, score in data['probabilities'].items():
        line(f'{name.title():16}   {score}%')
        pdf.rect(210, y+18, score*3, 7, stroke=0, fill=1)
    line('Timeline', True)
    for item in data['timeline']:
        score = '' if item['confidence'] is None else f"  {item['confidence']}%"
        line(f"{item['start']} - {item['end']} s     {item['emotion'].title()}{score}")
    if 'text' in data:
        line('English transcript', True)
        for part in textwrap.wrap(data['text'], 80):
            line(part)
    line('Scores estimate vocal expression and may be inaccurate.')
    pdf.save()
    output.seek(0)
    return send_file(output, mimetype='application/pdf', as_attachment=True,
                     download_name=f'emotion-{key}.pdf', max_age=0)


if __name__ == '__main__':
    app.run()
