
from __future__ import annotations

import io
import wave
from typing import Iterable, Sequence, Tuple, Union

import numpy as np

SAMPLE_RATE = 44100
DEFAULT_AMPLITUDE = 0.45


def _time_axis(duration: float) -> np.ndarray:
    duration = max(0.1, float(duration))
    return np.linspace(0.0, duration, int(SAMPLE_RATE * duration), endpoint=False)


def generate_sine_wave(frequency_hz: float, duration: float, amplitude: float = DEFAULT_AMPLITUDE) -> np.ndarray:
    t = _time_axis(duration)
    return amplitude * np.sin(2.0 * np.pi * float(frequency_hz) * t)


def generate_solfeggio_tone(frequency_hz: float, duration: float, amplitude: float = DEFAULT_AMPLITUDE) -> np.ndarray:
    # Gentle harmonic coloring while keeping the tone clean and audible.
    t = _time_axis(duration)
    base = np.sin(2.0 * np.pi * float(frequency_hz) * t)
    overtone = 0.18 * np.sin(2.0 * np.pi * float(frequency_hz) * 2.0 * t)
    shimmer = 0.08 * np.sin(2.0 * np.pi * float(frequency_hz) * 3.0 * t)
    return amplitude * (base + overtone + shimmer) / 1.26


def generate_binaural_beat(carrier_hz: float, beat_hz: float, duration: float, amplitude: float = DEFAULT_AMPLITUDE) -> Tuple[np.ndarray, np.ndarray]:
    t = _time_axis(duration)
    carrier_hz = float(carrier_hz)
    beat_hz = abs(float(beat_hz))

    left_hz = max(0.1, carrier_hz - beat_hz / 2.0)
    right_hz = carrier_hz + beat_hz / 2.0
    left = amplitude * np.sin(2.0 * np.pi * left_hz * t)
    right = amplitude * np.sin(2.0 * np.pi * right_hz * t)
    return left, right


def apply_fade(audio: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]], fade_ms: int = 20):
    fade_samples = max(1, int(SAMPLE_RATE * (fade_ms / 1000.0)))

    def _fade_mono(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32).copy()
        if arr.size <= fade_samples * 2:
            return arr
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp
        arr[-fade_samples:] *= ramp[::-1]
        return arr

    if isinstance(audio, tuple):
        return (_fade_mono(audio[0]), _fade_mono(audio[1]))
    return _fade_mono(audio)


def audio_to_wav_bytes(audio: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]], stereo: bool = False) -> bytes:
    if stereo:
        if not isinstance(audio, tuple) or len(audio) != 2:
            raise ValueError("stereo=True expects a (left, right) tuple")
        left = np.asarray(audio[0], dtype=np.float32)
        right = np.asarray(audio[1], dtype=np.float32)
        n = min(len(left), len(right))
        data = np.column_stack([left[:n], right[:n]])
    else:
        if isinstance(audio, tuple):
            left, right = audio
            n = min(len(left), len(right))
            data = np.column_stack([np.asarray(left[:n], dtype=np.float32), np.asarray(right[:n], dtype=np.float32)])
            stereo = True
        else:
            data = np.asarray(audio, dtype=np.float32)

    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2 if stereo else 1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
