"""Experimental webcam pulse estimates from timestamped facial RGB samples."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.signal import butter, sosfiltfilt

WINDOW = 15  # trailing window in seconds
MAX_GAP = 0.30  # maximum gap to bridge by interpolation
RATE = 30  # uniform samples per second after interpolation
BAND = (0.7, 3.0)
FILTER = butter(3, BAND, fs=RATE, btype="bandpass", output="sos")


@dataclass(frozen=True)
class Reading:
    status: str
    bpm: float | None = None
    last_bpm: float | None = None
    age: float = 0.0


def pos(rgb):
    """Plane-Orthogonal-to-Skin projection (Wang et al., doi:10.1109/TBME.2016.2609282)."""
    size = round(1.6 * RATE)
    # Each overlapping window uses its own baseline to reduce slow light changes.
    windows = np.lib.stride_tricks.sliding_window_view(rgb, size, axis=0)
    red, green, blue = (windows / windows.mean(axis=2, keepdims=True)).transpose(1, 0, 2)
    first = green - blue
    second = green + blue - 2 * red
    # Balance the two colour projections by their local standard deviations.
    alpha = first.std(axis=1) / np.maximum(second.std(axis=1), 1e-9)
    pulses = first + alpha[:, None] * second
    pulses -= pulses.mean(axis=1, keepdims=True)

    # Add overlapping contributions and compensate for fewer windows at the edges.
    total = np.zeros(len(rgb))
    for offset, column in enumerate(pulses.T):
        total[offset:offset + len(column)] += column
    weights = np.convolve(np.ones(len(windows)), np.ones(size))
    return total / weights


@dataclass(frozen=True)
class Peak:
    bpm: float
    strength: float  # Fraction of in-band power near the dominant frequency.


def spectral_peak(wave):
    """Measure spectral concentration separately from the decision to show BPM."""
    if not np.isfinite(wave).all() or wave.std() < 1e-5:
        return None
    power = abs(np.fft.rfft(wave * np.hanning(len(wave)), n=4096)) ** 2
    freq = np.fft.rfftfreq(4096, 1 / RATE)
    band = (freq >= BAND[0]) & (freq <= BAND[1])
    best = freq[band][power[band].argmax()]
    near = band & (abs(freq - best) <= 0.10)
    return Peak(float(best * 60), float(power[near].sum() / power[band].sum()))


def region_wave(times, colours, grid):
    # Resample only inside the observed range. Never fill a long gap or pad an edge.
    rgb = np.column_stack([np.interp(grid, times, channel) for channel in colours.T])
    return sosfiltfilt(FILTER, pos(rgb))


def phase_agrees(left, right, bpm):
    """Check for repeated pulse timing agreement, not just a similar FFT peak."""
    basis = np.exp(-2j * np.pi * (bpm / 60) * np.arange(len(left)) / RATE)
    for part in np.array_split(np.arange(len(left)), 3):
        # Compare the phase of the candidate frequency in each third of the window.
        weights = basis[part] * np.hanning(len(part))
        a, b = np.dot(left[part], weights), np.dot(right[part], weights)
        if (a * b.conjugate()).real <= 0.60 * abs(a) * abs(b):
            return False
    return True


def evaluate_pair(left, right):
    """Both waves must cover the same timestamps and agree independently."""
    a, b = spectral_peak(left), spectral_peak(right)
    if a is None or b is None:
        return None
    delta = abs(a.bpm - b.bpm)
    strength = min(a.strength, b.strength)
    if delta <= 5 and strength >= 0.40:
        return Reading("Good", (a.bpm + b.bpm) / 2), strength

    # Weaker peaks must agree more closely and reinforce each other when combined.
    # Averaging normalized traces prevents a noisy, high-amplitude cheek dominating.
    if delta > 3 or strength < 0.20:
        return None
    combined = (left / left.std() + right / right.std()) / 2
    joint = spectral_peak(combined)
    if (joint is not None and joint.strength >= 0.36
            and max(abs(joint.bpm - a.bpm), abs(joint.bpm - b.bpm)) <= 3
            and phase_agrees(left, right, joint.bpm)):
        return Reading("Weak signal", joint.bpm), strength
    return None


def estimate(times, colours):
    """Evaluate a window of synchronized RGB samples, NaN for unavailable regions."""
    if (len(times) - 1) / (times[-1] - times[0]) < 10:
        return Reading("Low FPS")
    valid = np.isfinite(colours).all(axis=2)
    candidates = []
    cache = {}
    for i, j in combinations(range(colours.shape[1]), 2):
        # A pair is evaluated on exactly the frames where BOTH regions were usable.
        shared = valid[:, i] & valid[:, j]
        if not shared[-1] or shared.mean() < 0.80:
            continue
        t = times[shared]
        # Once a longer dropout has ended, use only uninterrupted recent data.
        breaks = np.flatnonzero(np.diff(t) > MAX_GAP)
        if breaks.size:
            restart = t[breaks[-1] + 1]
            shared &= times >= restart
            t = times[shared]
        if t[-1] - t[0] < 12:
            continue
        if (len(t) - 1) / (t[-1] - t[0]) < 10:
            continue
        count = min(WINDOW * RATE, int((t[-1] - t[0]) * RATE) + 1)
        grid = t[-1] - np.arange(count - 1, -1, -1) / RATE
        pair = []
        for index in (i, j):
            key = (index, shared.tobytes())
            if key not in cache:
                cache[key] = region_wave(t, colours[shared, index], grid)
            pair.append(cache[key])
        result = evaluate_pair(*pair)
        if result:
            candidates.append(result)
    if not candidates:
        return Reading("Weak signal")
    # Prefer a clean pair even if a third region disagrees or is missing.
    return max(candidates, key=lambda item: (item[0].status == "Good", item[1]))[0]


class PulseTracker:
    """Store time-aligned region data. A missing cheek leaves the other traces intact."""

    def __init__(self):
        self.history = deque()
        self.reset("Waiting for face")

    def reset(self, reason):
        self.history.clear()
        self.previous = {}
        self.updated = -np.inf
        self.active = set()
        self.last_good = None
        self.reading = Reading(reason)
        return self.reading

    def _usable(self, samples):
        # Compare landmarks by name so losing one cheek cannot swap the other two.
        current = {}
        for name, (polygon, rgb) in samples.items():
            colour = np.asarray(rgb, dtype=float)
            if np.isfinite(colour).all() and colour.min() >= 10 and colour.max() <= 250:
                current[name] = (polygon.reshape(-1, 2).mean(axis=0), colour)
        if not current:
            return {}, "Check lighting"
        usable = {}
        issue = "Show full face"
        span = 0
        if len(self.previous) >= 2:
            centres = [centre for centre, _ in self.previous.values()]
            span = np.ptp(centres, axis=0).max()
        for name, (centre, rgb) in current.items():
            if name in self.previous:
                old_centre, old_rgb = self.previous[name]
                if span and np.linalg.norm(centre - old_centre) > 0.12 * span:
                    issue = "Hold still"
                    continue
                if abs(rgb.mean() / old_rgb.mean() - 1) > 0.18:
                    issue = "Lighting changed"
                    continue
            usable[name] = rgb
        self.previous = current
        return usable, issue

    def update(self, timestamp_ms, samples):
        if not samples:
            return self.reset("Show full face")
        now = timestamp_ms / 1000
        if self.history and not 0 < now - self.history[-1][0] <= MAX_GAP:
            return self.reset("Frame gap")
        usable, issue = self._usable(samples)
        if not usable:
            return self.reset(issue)

        self.history.append((now, usable))
        while len(self.history) > 1 and self.history[1][0] <= now - WINDOW:
            self.history.popleft()
        # Re-evaluate when a previously used region disappears, even between ticks.
        if self.active - usable.keys():
            self.updated = -np.inf
        self.active = set(usable)
        if len(usable) < 2:
            return Reading(issue)
        elapsed = now - self.history[0][0]
        if elapsed < WINDOW:
            return Reading(f"Collecting {int(elapsed)}/{WINDOW}s")

        if now - self.updated >= 1:
            names = sorted(usable)
            times, rows = zip(*self.history)
            missing = (np.nan, np.nan, np.nan)
            colours = np.asarray([[row.get(name, missing) for name in names] for row in rows])
            self.reading = estimate(np.asarray(times), colours)
            self.updated = now
            if self.reading.status == "Good":
                self.last_good = (now, self.reading.bpm)

        # A recent value is display-only. It must never count as a live prediction.
        if self.reading.status == "Weak signal" and self.reading.bpm is None and self.last_good:
            stamp, value = self.last_good
            if now - stamp <= 3:
                return Reading("Weak signal", last_bpm=value, age=now - stamp)
        return self.reading
