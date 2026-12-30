"""Private A/B pilot for episodes 006 and 013 only. Run with input folder and new output folder. Requires FFmpeg rubberband, numpy, scipy."""
from scipy.io.wavfile import read, write
from scipy import signal
import numpy as np
from pathlib import Path
import sys
folder, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=False)
for key in ('006', '013'):
    f = folder / f'review-{key}-original.wav'
    s, x = read(f)
    if s != 44100 or x.dtype != np.int32 or x.shape != ((10 if key == '006' else 14) * s, 2):
        raise ValueError(f)
    x = x / 2 ** 31
    spans = {'006': [(3.88, 7.04)], '013': [(2.85, 11.56)]}[key]

    def low(z):
        return signal.sosfiltfilt(signal.butter(6, 105, fs=s, output='sos'), z, axis=0)
    l = low(x)
    h = x - l

    def region(a, b):
        return h[round(a * s):round(b * s)]
    import subprocess

    def stretch(q, start, end):
        size = int(s * (end - start))
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(s), '-ac', '2', '-i', '-', '-af', f'rubberband=tempo={len(q) / size}:transients=smooth:channels=together', '-f', 'f32le', '-'], input=q.astype('f').tobytes())
        z = np.frombuffer(raw, 'f').reshape(-1, 2)
        left = int(start * s)
        return np.pad(z, ((left, max(0, len(x) - len(z) - left)), (0, 0)), mode='reflect')[:len(x)]
    times = np.arange(len(x)) / s
    if key == '006':
        a = stretch(region(2.35, 3.83), 3.35, 7.35)
        b = stretch(region(7.21, 8.61), 5.05, 7.45)
        u = np.interp(times, [5.1, 7.1], [0, np.pi / 2])[:, None]
        bed = a * np.cos(u) + b * np.sin(u)
    else:
        a = stretch(region(1.51, 2.81), 2.52, 6.81)
        b = stretch(region(6.6, 7.12), 5.15, 8.7)
        c = stretch(region(9.06, 9.84), 6.95, 12.05)
        u = np.interp(times, [5.24, 6.99], [0, np.pi / 2])[:, None]
        v = np.interp(times, [7.12, 8.58], [0, np.pi / 2])[:, None]
        bed = (a * np.cos(u) + b * np.sin(u)) * np.cos(v) + c * np.sin(v)
    if key == '013':
        bed = bed * 1.17
    mask = np.maximum.reduce([np.interp(times, [a - 0.18, a, b, b + 0.16], [0, 1, 1, 0]) for a, b in spans])[:, None]
    high = signal.sosfiltfilt(signal.butter(4, 7900, fs=s, btype='high', output='sos'), x, axis=0)
    bed = bed + high * 0.62
    y = l + h * np.cos(mask * np.pi / 2) + bed * np.sin(mask * np.pi / 2)
    y[mask[:, 0] == 0] = x[mask[:, 0] == 0]
    assert np.max(abs(y)) < 1
    write(output / f'CrowdClean-{key}.wav', s, np.rint(y * 2 ** 31).astype('int32'))
    print(key, abs(y).max())
