from collections import deque

import numpy as np
from scipy.signal import butter, filtfilt

BUFFER_SEC = 10.0
MIN_HZ = 0.7
MAX_HZ = 4.0
TARGET_FS = 30.0


def clarity_label(clarity):
    """Translate internal signal clarity into a plain-language label."""
    if clarity is None:
        return None
    if clarity >= 4.5:
        return "Steady"
    if clarity >= 3.0:
        return "Fair"
    return "Weak"


def resample_uniform(rgb_samples: np.ndarray, timestamps: np.ndarray, target_fs: float = TARGET_FS):
    """Resample an (N, 3) RGB signal onto a uniform time grid."""
    if len(timestamps) < 4:
        return None, None

    t0, t1 = float(timestamps[0]), float(timestamps[-1])
    duration = t1 - t0
    if duration <= 1.0:
        return None, None

    n_samples = int(duration * target_fs)
    if n_samples < 32:
        return None, None

    uniform_t = np.linspace(t0, t1, n_samples)
    resampled = np.empty((n_samples, 3), dtype=np.float64)
    for ch in range(3):
        resampled[:, ch] = np.interp(uniform_t, timestamps, rgb_samples[:, ch])

    return uniform_t, resampled


def pos_project(rgb_uniform: np.ndarray, window_sec: float = 1.6, fs: float = TARGET_FS) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) pulse extraction."""
    n = rgb_uniform.shape[0]
    win = max(8, int(round(window_sec * fs)))
    if n < win:
        win = n

    pulse = np.zeros(n, dtype=np.float64)
    eps = 1e-6

    for i in range(n - win + 1):
        seg = rgb_uniform[i : i + win]
        mean_rgb = np.mean(seg, axis=0)
        mean_rgb = np.where(mean_rgb < eps, eps, mean_rgb)
        c_norm = seg / mean_rgb

        # POS projection vectors
        s1 = c_norm[:, 1] - c_norm[:, 2]
        s2 = c_norm[:, 1] + c_norm[:, 2] - 2.0 * c_norm[:, 0]

        std_s1 = np.std(s1)
        std_s2 = np.std(s2)
        alpha = std_s1 / (std_s2 + eps)
        h = s1 + alpha * s2
        h = h - np.mean(h)

        pulse[i : i + win] += h

    return pulse


def bandpass_zero_phase(signal: np.ndarray, fs: float = TARGET_FS, low_hz: float = MIN_HZ, high_hz: float = MAX_HZ):
    """Zero-phase Butterworth bandpass filter using filtfilt."""
    nyquist = 0.5 * fs
    low = max(0.01, low_hz / nyquist)
    high = min(0.99, high_hz / nyquist)
    if low >= high or len(signal) < 24:
        return signal - np.mean(signal)

    b, a = butter(3, [low, high], btype="band")
    padlen = min(3 * max(len(a), len(b)), len(signal) - 1)
    if padlen <= 0:
        return signal - np.mean(signal)

    return filtfilt(b, a, signal, padlen=padlen)


def estimate_bpm_pos(rgb_buffer, ts_buffer, fs: float = TARGET_FS):
    """Estimate heart rate (BPM) and internal signal clarity from buffered RGB samples."""
    rgb_arr = np.asarray(rgb_buffer, dtype=np.float64)
    ts_arr = np.asarray(ts_buffer, dtype=np.float64)

    if rgb_arr.ndim != 2 or rgb_arr.shape[1] != 3 or len(ts_arr) != len(rgb_arr):
        return None, None

    _, rgb_uniform = resample_uniform(rgb_arr, ts_arr, target_fs=fs)
    if rgb_uniform is None:
        return None, None

    raw_pulse = pos_project(rgb_uniform, window_sec=1.6, fs=fs)
    filtered = bandpass_zero_phase(raw_pulse, fs=fs, low_hz=MIN_HZ, high_hz=MAX_HZ)

    # Windowed frequency analysis with zero-padding for smoother resolution
    window = np.hanning(len(filtered))
    detrended = (filtered - np.mean(filtered)) * window
    n_fft = max(1024, 1 << int(np.ceil(np.log2(len(detrended) * 2))))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(detrended, n=n_fft)) ** 2

    band_mask = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)
    if not np.any(band_mask):
        return None, None

    band_freqs = freqs[band_mask]
    band_power = spectrum[band_mask]

    peak_idx = int(np.argmax(band_power))
    peak_val = float(band_power[peak_idx])
    med_val = float(np.median(band_power))
    clarity = peak_val / (med_val + 1e-12)

    bpm = float(band_freqs[peak_idx] * 60.0)
    return bpm, clarity


def compute_pulse_wave(rgb_buffer, ts_buffer, fs: float = TARGET_FS, trace_len: int = 120):
    """Return the recent filtered pulse wave normalized to [-1, 1] for display."""
    rgb_arr = np.asarray(rgb_buffer, dtype=np.float64)
    ts_arr = np.asarray(ts_buffer, dtype=np.float64)
    if rgb_arr.ndim != 2 or rgb_arr.shape[1] != 3 or len(ts_arr) != len(rgb_arr):
        return None

    _, rgb_uniform = resample_uniform(rgb_arr, ts_arr, target_fs=fs)
    if rgb_uniform is None:
        return None

    raw_pulse = pos_project(rgb_uniform, window_sec=1.6, fs=fs)
    filtered = bandpass_zero_phase(raw_pulse, fs=fs, low_hz=MIN_HZ, high_hz=MAX_HZ)

    tail = filtered[-min(len(filtered), trace_len) :]
    scale = max(float(np.max(np.abs(tail))), 1e-9)
    return tail / scale


class BPMTracker:
    def __init__(self, history_len=9, min_bpm=45.0, max_bpm=180.0, max_jump=15.0):
        self.hist = deque(maxlen=history_len)
        self.min_bpm = min_bpm
        self.max_bpm = max_bpm
        self.max_jump = max_jump
        self.pending_jump = []

    def reset(self):
        self.hist.clear()
        self.pending_jump.clear()

    def update(self, bpm, clarity, min_clarity=3.0):
        if bpm is None or clarity is None:
            return self.value()
        if not (self.min_bpm <= bpm <= self.max_bpm) or clarity < min_clarity:
            return self.value()

        if not self.hist:
            self.hist.append(float(bpm))
            return self.value()

        med = float(np.median(self.hist))
        if abs(bpm - med) <= self.max_jump:
            self.pending_jump.clear()
            self.hist.append(float(bpm))
        else:
            self.pending_jump.append(float(bpm))
            if len(self.pending_jump) >= 3:
                self.hist.extend(self.pending_jump)
                self.pending_jump.clear()
        return self.value()

    def value(self):
        return float(np.median(self.hist)) if self.hist else None
