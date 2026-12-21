"""Tests for the small embedding interface."""

from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tiny_voca.runtime import AudioResult, InferenceEngine, checkpoint_language


class _Config:
    speakers = ("ZH_F1", "ZH_M1")
    sample_rate = 24000
    max_tokens = 512


class _Model:
    config = _Config()


class _Phones:
    symbols = ("<bos>", "ni3", "hao3", "<eos>")


class RuntimeTests(unittest.TestCase):
    def test_audio_result_writes_float_wav(self):
        result = AudioResult(np.array([0.0, 0.25, -0.5], dtype=np.float32), 24000)
        data = result.wav_bytes()
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:12], b"WAVE")
        self.assertEqual(struct.unpack_from("<H", data, 20)[0], 3)  # IEEE float
        self.assertEqual(struct.unpack_from("<I", data, data.find(b"data") + 4)[0], 12)
        self.assertAlmostEqual(result.duration, 3 / 24000)
        with tempfile.TemporaryDirectory() as directory:
            path = result.write(Path(directory) / "nested" / "voice.wav")
            self.assertEqual(path.read_bytes(), data)

    def test_audio_result_rejects_non_contiguous_or_non_finite_audio(self):
        with self.assertRaises(ValueError):
            AudioResult(np.array([1, 2], dtype=np.float64), 24000)
        with self.assertRaises(ValueError):
            AudioResult(np.array([np.nan], dtype=np.float32), 24000)

    def test_checkpoint_language_reads_frontend_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"frontend": {"language": "zh"}}, path)
            self.assertEqual(checkpoint_language(path), "zh")
            torch.save({"frontend": {"phonemizer": "espeak"}}, path)
            self.assertEqual(checkpoint_language(path), "en")

    def test_engine_reuses_model_and_returns_numpy_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"frontend": {"language": "en"}}, path)
            model = _Model()
            infer = __import__("tiny_voca.infer", fromlist=["infer"])
            with patch("tiny_voca.runtime.checkpoint_language", return_value="en"), \
                    patch.object(infer, "load_model", return_value=model), \
                    patch.object(infer, "speak_text", return_value=(
                        torch.tensor([0.1, -0.2], dtype=torch.float32), [_Phones()])) as speak:
                engine = InferenceEngine(path)
                result = engine.speak("你好", voice="ZH_F1")
            self.assertEqual(result.sample_rate, 24000)
            self.assertEqual(result.audio.dtype, np.float32)
            np.testing.assert_array_equal(result.audio, np.array([0.1, -0.2], dtype=np.float32))
            self.assertEqual(result.phonemes, ("<bos> ni3 hao3 <eos>",))
            self.assertEqual(speak.call_args.kwargs["peak"], 0.99)

    def test_frontend_is_selected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({"frontend": {"language": "en"}}, path)
            model = _Model()
            infer = __import__("tiny_voca.infer", fromlist=["infer"])
            with patch("tiny_voca.runtime.checkpoint_language", return_value="en"), \
                    patch.object(infer, "load_model", return_value=model), \
                    patch.object(infer, "set_frontend") as select:
                InferenceEngine(path, frontend="espeak")
            select.assert_called_once_with("espeak")


if __name__ == "__main__":
    unittest.main()
