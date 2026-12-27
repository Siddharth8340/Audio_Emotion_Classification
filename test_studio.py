import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from app import app, SR


class StudioTest(unittest.TestCase):
    def test_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            app.config.update(TESTING=True, DATABASE=Path(folder)/'test.db')
            client = app.test_client()
            for path in ['/', '/dashboard', '/detector', '/about']:
                self.assertEqual(client.get(path).status_code, 200)

            def post(audio, **options):
                buf = BytesIO()
                sf.write(buf, audio, SR, format='WAV')
                buf.seek(0)
                return client.post('/detector', data=dict(file=(buf,'clip.wav'), **options))

            self.assertEqual(post(np.zeros(SR)).status_code, 400)
            sample = next(Path('data').rglob('*.wav'), None)
            if sample:
                import librosa
                audio, _ = librosa.load(sample, sr=SR, duration=3)
            else:
                audio = .2*np.sin(np.arange(SR)*.12)
            audio = np.pad(audio, (0, 3*SR-len(audio)))
            preview = post(audio, preview='true').get_json()
            self.assertNotIn('id', preview)
            self.assertEqual(len(preview['probabilities']), 7)
            result = post(np.concatenate([audio, np.zeros_like(audio), audio]),
                          clean='true', speech='true').get_json()
            self.assertAlmostEqual(sum(result['probabilities'].values()),100,delta=.4)
            self.assertEqual(result['timeline'][1]['emotion'], 'quiet')
            self.assertNotIn('unavailable', result['text'])
            self.assertIn(b'Download PDF', client.get('/dashboard').data)
            url = '/report/'+str(result['id'])
            self.assertTrue(client.get(url).data.startswith(b'%PDF'))
            self.assertEqual(app.test_client().get(url).status_code, 404)
            self.assertEqual(client.delete('/history').status_code, 204)
            self.assertEqual(client.get(url).status_code, 404)


if __name__ == '__main__':
    unittest.main()
