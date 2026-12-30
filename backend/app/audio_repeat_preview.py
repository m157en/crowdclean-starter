"""Private listening experiment. Use only repeats in the supplied recording."""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

from app.audio_stems_v3 import TARGETS


def scores(x, i, length, flank):
    # Rank by the weaker boundary so a single matching beat cannot dominate.
    energy = np.r_[0., np.cumsum(x*x, dtype=float)]
    def similarity(offset):
        y = x[i+offset:i+offset+flank]
        norm = np.sqrt((energy[flank:] - energy[:-flank]) * (y @ y))
        return (correlate(x, y, mode="valid", method="fft") /
                np.maximum(norm, 1e-10))[offset:offset+len(x)-length+1]
    return np.minimum(similarity(0), similarity(length-flank))


def main():
    home = Path.home()
    source = home / ".crowdclean-private/lost-frequencies.mp3"
    out = home / "Documents/crowdclean-starter/backend/storage/analysis/repeats-v5"
    out.mkdir(parents=True, exist_ok=False)
    page = ['<meta charset="utf-8"><title>CrowdClean v5</title><h1>Проверка повторов</h1>']
    rate = 44100
    for name, (start, end) in TARGETS.items():
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", str(start-93), "-i", str(source),
            "-t", str(186+end-start), "-ar", str(rate), "-ac", "2",
            "-f", "f32le", "-"])
        audio = np.frombuffer(raw, "<f4").reshape(-1, 2)
        assert np.isfinite(audio).all()
        mono = audio.mean(axis=1)
        i, n = 90*rate, round((6+end-start)*rate)
        original = audio[i:i+n]
        page.append(f"<h2>{name}</h2>")
        variants = [("original", original)]
        rank = scores(resample_poly(mono, 1, 10), i//10, n//10, rate//5)
        rank[max(0,(i-n)//10):(i+n)//10+1] = -2
        for k in range(2):
            pos = int(rank.argmax())
            if rank[pos] <= 0:
                break
            rank[max(0,pos-rate//2):pos+rate//2] = -2
            lo = max(0, pos*10-30)
            lo = min(lo, len(mono)-n-60)
            chunk = mono[lo:lo+n+60]
            # Compute exact lag locally against the original flanks.
            f = 2*rate
            def match(a):
                ref = mono[i+a:i+a+f]
                return correlate(chunk[a:a+f+60], ref, mode="valid", method="fft") / max(ref@ref, 1e-9)
            quality = np.minimum(match(0), match(n-f))
            j = lo + int(quality.argmax())
            if abs(j-i) < n:
                continue
            donor = audio[j:j+n]
            edges = np.r_[0:f, n-f:n]
            gain = np.clip(np.linalg.norm(original[edges]) /
                           max(np.linalg.norm(donor[edges]), 1e-8), .85, 1.18)
            fade = rate//10
            weight = np.zeros(n)
            weight[3*rate:n-3*rate] = 1
            ramp = np.sin(np.linspace(0, np.pi/2, fade))**2
            weight[3*rate-fade:3*rate] = ramp
            weight[n-3*rate:n-3*rate+fade] = ramp[::-1]
            edited = original + weight[:, None]*(gain*donor-original)
            assert np.array_equal(edited[edges], original[edges])
            print(name, k+1, "offset seconds", round((j-i)/rate, 3),
                  "boundary projection", round(float(quality.max()), 3))
            variants.append((f"repeat-{k+1}", edited))
        scale = .98 / max(1., *(np.abs(y).max() for _, y in variants))
        for label, y in variants:
            path = out / f"{name}-{label}.wav"
            sf.write(path, y*scale, rate, subtype="PCM_24")
            assert sf.info(path).frames == n
            page.append(f'<p>{label}<br><audio controls src="{path.name}"></audio></p>')
    (out / "listen.html").write_text("\n".join(page), encoding="utf-8")


if __name__ == "__main__":
    main()
