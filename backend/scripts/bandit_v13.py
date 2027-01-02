"""V13: soften spectral dips in existing private Bandit previews."""
from cdx23_v10 import BASE, SPEECH
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import tempfile
import soundfile as sf
from pathlib import Path
SR=44100


def refine(x, v, active):
    def spec(z):
        return signal.stft(z.T, SR, nperseg=2048, noverlap=1536)
    freqs, times, source = spec(x)
    bandit = spec(v)[2]
    removed = source - bandit
    def power(z):
        return gaussian_filter(np.mean(abs(z)**2,axis=0),(1.6,3))
    # Let music-dominated bins through. Keep deep speech suppression.
    speech = power(removed)
    music = power(bandit)
    confidence = speech/(speech+music+1e-13)
    recovery = np.interp(freqs,[0,130,220,900,2400,6000,9500,16000],
                         [0,.5,.75,.32,.49,.79,.92,.6])[:,None]
    detail = bandit + removed*recovery*(1-confidence)**1.6
    # Slow stereo-linked correction on the retained signal, capped by band.
    db = np.zeros_like(music)
    points = [0,125,250,650,1600,3200,5500,8500,14000,23000]
    curves = []
    for lo,hi,limit in zip(points,points[1:],[0,1.3,1.1,1.3,2.4,3.3,3.6,2.5,1.1]):
        k = (freqs>=lo)&(freqs<hi)
        def trend(z):
            return gaussian_filter1d(np.mean(abs(z[:,k])**2,axis=(0,1)),28)
        a,b = trend(source),trend(detail)
        curves.append(np.clip(7*np.log10((a+1e-12)/(b+1e-12)),0,limit))
    centers = np.mean([points[:-1],points[1:]],axis=0)
    for i,c in enumerate(np.array(curves).T):
        db[:,i]=np.interp(freqs,centers,c)
    corrected = detail*10**(db*(1-.8*confidence)/20)
    change = signal.istft(corrected-bandit,SR,nperseg=2048,noverlap=1536)[1].T[:len(x)]
    edge = gaussian_filter1d(active[::441].astype(float),8)
    env = np.interp(np.arange(len(x))/441,np.arange(len(edge)),edge)
    y = v + change*env[:,None]
    y[np.all(v==x,axis=1)] = x[np.all(v==x,axis=1)]
    assert np.isfinite(y).all() and np.max(np.abs(y))<1
    return y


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
    root=BASE/'bandit-v12-l8zymyqv'
    out=Path(tempfile.mkdtemp(prefix='v13-',dir=BASE))
    print('OUTPUT',out.name,flush=True)
    html = ['<meta charset=utf-8><title>CrowdClean V13</title><style>body{font:18px system-ui;background:#17202c;color:white;margin:4% auto;max-width:760px}audio{width:100%}button{padding:9px;margin:4px}</style><h1>CrowdClean V13</h1><p>Запусти фрагмент и переключай варианты кнопками. Позиция сохранится.</p>']
    for key, seconds in [('013',14),('006',10)]:
        original, sr = sf.read(root/f'{key}-original.wav',dtype='float32')
        prior, rate = sf.read(root/f'{key}-V12.wav',dtype='float32')
        assert sr==rate==SR and original.shape==prior.shape==(seconds*SR,2)
        x = original
        outside = np.all(x==prior,axis=1)
        active = np.zeros(len(x),bool)
        for a,b in SPEECH[key]:
            active[round(a*SR):round(b*SR)] = True
        cleaned = refine(x,prior,active)
        html.append(f'<section><h2>{key}</h2><audio controls src="{key}-V13.wav"></audio><p>V13 · Мягкая обработка</p>')
        for tag,label,data in [('original','Оригинал',x),('V12','Bandit',prior),('V13','Мягкая обработка',cleaned)]:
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
