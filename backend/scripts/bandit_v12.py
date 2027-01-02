"""Bandit v2 multi, speech head. Watcharasupat, Wu & Orife.
Rostrum ONNX export, CC BY-SA 4.0, unchanged weights.
https://huggingface.co/rostrumstudios/bandit-v2
"""
from cdx23_v10 import BASE, SPEECH, mix
import numpy as np
from scipy import signal
import soundfile as sf
import torch
import tempfile
from pathlib import Path
import subprocess
import hashlib
import onnxruntime as ort

SR = 44100
SHA = '33a0c717281c33d582a6d958da12c7e50aa2a91281f0e8e525784b236bf509fb'
URL = 'https://huggingface.co/rostrumstudios/bandit-v2/resolve/main/bandit_v2_speech.onnx'


def session():
    cache = Path.home()/'.crowdclean-private/bandit-v2'
    cache.mkdir(parents=True, exist_ok=True)
    file = cache/'speech.onnx'
    if not file.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            p = Path(tmp)/'model.onnx'
            subprocess.run(['curl','-fsSL','--proto','=https','--retry','2','--max-time','360','-o',str(p),URL],check=True)
            if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:
                raise ValueError('Unexpected Bandit download')
            p.replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Invalid Bandit weights')
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    model = ort.InferenceSession(str(file),opt,providers=['CPUExecutionProvider'])
    print('MODEL',model.get_inputs()[0].shape,model.get_outputs()[0].shape,flush=True)
    return model


def estimate(model,x):
    inp = model.get_inputs()[0]
    win = torch.hann_window(2048)
    audio = signal.resample_poly(x,160,147,axis=0).astype('float32')
    channels = []
    for channel in audio.T:
        z = torch.stft(torch.tensor(channel.copy()),2048,512,window=win,normalized=True,return_complex=True)
        a = torch.view_as_real(z.T).contiguous().numpy()
        if inp.shape[-3]==1025:
            a = a.transpose(1,0,2)
        a = np.ascontiguousarray(a.reshape((1,)*(len(inp.shape)-3)+a.shape))
        y = model.run(None,{inp.name:a})[0].squeeze()
        if y.shape[0]!=1025:
            y = y.transpose(1,0,2)
        assert y.shape==(*z.shape,2) and np.isfinite(y).all()
        speech = torch.view_as_complex(torch.tensor(y.copy()))
        channels.append(torch.istft(speech,2048,512,window=win,normalized=True,length=len(channel)).numpy())
    return signal.resample_poly(np.stack(channels,axis=1),147,160,axis=0)[:len(x)]


def protect_bass(delta):
    return signal.sosfiltfilt(signal.butter(6, 125, 'highpass', fs=SR, output='sos'), delta, axis=0)


def metrics(x, y, active):
    def rms(v):
        return np.sqrt(np.mean(v[active]**2, dtype=np.float64))
    values = []
    for lo, hi in [(30,110),(125,250),(250,2000),(2000,8000)]:
        filt = signal.butter(4, [lo,hi], 'bandpass', fs=SR, output='sos')
        a,b = [rms(signal.sosfiltfilt(filt, v, axis=0)) for v in (x,y)]
        values.append(round(float(20*np.log10((b+1e-12)/(a+1e-12))),2))
    return values


def main():
    torch.set_num_threads(2)
    model = session()
    root = BASE/'cdx-v11-58eoaiah'
    out = Path(tempfile.mkdtemp(prefix='bandit-v12-',dir=BASE))
    print('OUTPUT',out.name,flush=True)
    html = ['<meta charset=utf-8><title>CrowdClean V12</title><style>body{font:18px system-ui;background:#17202c;color:white;margin:4% auto;max-width:760px}audio{width:100%}button{padding:9px;margin:4px}</style><h1>CrowdClean V12</h1><p>Запусти фрагмент и переключай варианты кнопками. Позиция сохранится.</p>']
    for key, seconds in [('006',10),('013',14)]:
        original, sr = sf.read(root/f'{key}-original.wav',dtype='float32')
        prior, rate = sf.read(root/f'{key}-B.wav',dtype='float32')
        assert sr==rate==SR and original.shape==prior.shape==(seconds*SR,2)
        x = original
        dialog = estimate(model,x)
        active = np.zeros(len(x),bool)
        for a,b in SPEECH[key]:
            active[round(a*SR):round(b*SR)] = True
        cleaned, outside = mix(x,protect_bass(dialog),SPEECH[key])
        html.append(f'<section><h2>{key}</h2><audio controls src="{key}-V12.wav"></audio><p>V12 · Bandit</p>')
        for tag,label,data in [('original','Оригинал',x),('B','V11 B',prior),('V12','Bandit',cleaned)]:
            path = out/f'{key}-{tag}.wav'
            sf.write(path,data,SR,subtype='PCM_24')
            check, rate = sf.read(path)
            assert rate==SR and check.shape==x.shape and np.array_equal(check[outside],x[outside])
            print('PASS',key,tag,metrics(x,check,active),flush=True)
            html.append(f'<button data-wav="{path.name}">{tag} · {label}</button>')
        html.append('</section>')
    html.append("""<script>for(const section of document.querySelectorAll('section')){
    const a=section.querySelector('audio');
    a.onplay=()=>document.querySelectorAll('audio').forEach(b=>{if(a!==b)b.pause()});
    for(const b of section.querySelectorAll('button'))b.onclick=()=>{
    const t=a.ended?0:a.currentTime; a.src=b.dataset.wav;a.currentTime=t;
    section.querySelector('p').textContent=b.textContent;a.play()}}</script>""")
    (out/'listen.html').write_text('\n'.join(html),encoding='utf-8')


if __name__=='__main__':
    main()
