"""CrowdClean V10 private CDX23 audition. Only the two original v5 WAVs."""
from pathlib import Path
import tempfile
import hashlib
import subprocess
import numpy as np
import soundfile as sf
import torch
from demucs.states import load_model
from demucs.apply import apply_model

BASE = Path.home() / "Documents/crowdclean-starter/backend/storage/analysis"
NAME = "97d170e1-dbb4db15.th"
URL = "https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/v.1.0.0/" + NAME
SPEECH = {"006": [(3.88, 7.04)], "013": [(2.85, 6.52), (7.12, 9.02), (9.88, 11.59)]}


def checkpoint():
    cache = Path.home() / ".crowdclean-private/cdx23"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / NAME
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / NAME
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--proto", "=https", "--retry", "2", "--max-time", "480",
                            "-o", str(part), URL], check=True)
            verify(part)
            part.replace(path)
    verify(path)
    return path


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            digest.update(chunk)
    print("CDX23 SHA256", digest.hexdigest(), flush=True)
    if not digest.hexdigest().startswith("dbb4db15"):
        raise ValueError("Unexpected CDX23 checkpoint checksum")


def mix(x, speech, spans):
    if speech.shape != x.shape or not np.isfinite(speech).all():
        raise ValueError("Invalid dialog stem")
    t = np.arange(len(x)) / 44100
    gate = np.maximum.reduce([np.interp(t, [a-.09, a, b, b+.18],
                                        [0, 1, 1, 0]) for a, b in spans])
    gate = (.5 - .5*np.cos(np.pi*gate))[:, None]
    y = x - gate*speech
    if not np.isfinite(y).all() or np.max(np.abs(y)) >= 1:
        raise ValueError("Unsafe output peak")
    return y, gate[:, 0] == 0


def main():
    torch.set_num_threads(2)
    torch.manual_seed(10)
    inputs = {}
    for key, seconds in [("006", 10), ("013", 14)]:
        src = BASE / "repeats-v5" / f"review-{key}-original.wav"
        x, sr = sf.read(src, dtype="float32")
        if sr != 44100 or x.shape != (seconds*sr, 2):
            raise ValueError("Expected stereo 44.1 kHz v5 originals")
        inputs[key] = x
    model = load_model(str(checkpoint())).cpu().eval()
    out = Path(tempfile.mkdtemp(prefix="cdx23-v10-", dir=BASE))
    print("OUTPUT", out.name, flush=True)
    html = ['<meta charset="utf-8"><title>CrowdClean V10</title><h1>Проверка CDX23</h1>']
    for key, x in inputs.items():
        with torch.no_grad():
            stems = apply_model(model, torch.from_numpy(x.T.copy())[None],
                                shifts=1, overlap=.8, device="cpu")[0]
        if tuple(stems.shape) != (3, 2, len(x)):
            raise ValueError("Invalid model output")
        # CDX23 release v.1.0.0 uses music, effect, dialog in this order.
        y, outside = mix(x, stems[2].numpy().T, SPEECH[key])
        html.append(f"<h2>{key}</h2>")
        for tag, label, data in [("original", "Оригинал", x), ("v10", "Обработка", y)]:
            file = out / f"{key}-{tag}.wav"
            sf.write(file, data, sr, subtype="PCM_24")
            check, rate = sf.read(file)
            if rate != sr or check.shape != x.shape or not np.array_equal(check[outside], x[outside]):
                raise ValueError("Timing or protected samples changed")
            html.append(f'<p>{label}<br><audio controls src="{file.name}"></audio></p>')
        print("PASS", key, len(x), float(abs(y).max()), int(outside.sum()), flush=True)
    (out / "listen.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    main()
