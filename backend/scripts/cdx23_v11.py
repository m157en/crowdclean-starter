"""V11. Second CDX pass on private V10 audio. No audio leaves the Mac."""
from cdx23_v10 import BASE, SPEECH, mix, checkpoint, load_model, apply_model
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter
import soundfile as sf
import torch
import tempfile
from pathlib import Path

SR = 44100


def protect_bass(delta):
    return signal.sosfiltfilt(signal.butter(6, 125, 'highpass', fs=SR, output='sos'), delta, axis=0)


def stronger(x, prior, dialog, music):
    def spec(z):
        return signal.stft(z.T, SR, nperseg=2048, noverlap=1536)[2]
    def power(z):
        return gaussian_filter(np.sum(np.abs(z)**2, axis=0), (.7, 1.6))
    # Refine only where the two speech estimates outweigh music.
    residual = prior - dialog
    target = power(spec(x-prior)) + power(spec(dialog))
    keep = power(spec(music))
    attenuation = (1 + 1.8*target/(keep+1e-10))**(-.65)
    cleaned = signal.istft(spec(residual)*attenuation, SR, nperseg=2048,
                           noverlap=1536)[1].T[:len(x)]
    return cleaned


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
    torch.manual_seed(11)
    model = load_model(str(checkpoint())).cpu().eval()
    print('MODEL',model.sources,flush=True)
    root = BASE / 'cdx23-v10-w9eyovfd'
    out = Path(tempfile.mkdtemp(prefix='cdx-v11-', dir=BASE))
    print('OUTPUT',out.name,flush=True)
    html = ['<meta charset=utf-8><title>CrowdClean V11</title><style>body{font:18px system-ui;background:#17202c;color:white;margin:4% auto;max-width:760px}audio{width:100%}button{padding:9px;margin:4px}</style><h1>CrowdClean V11</h1><p>Запусти фрагмент и переключай варианты кнопками. Позиция сохранится.</p>']
    for key, seconds in [('006',10),('013',14)]:
        original, sr = sf.read(root/f'{key}-original.wav',dtype='float32')
        prior, rate = sf.read(root/f'{key}-v10.wav',dtype='float32')
        assert sr==rate==SR and original.shape==prior.shape==(seconds*SR,2)
        with torch.no_grad():
            stems = apply_model(model,torch.from_numpy(prior.T.copy())[None],
                                device='cpu',shifts=1,overlap=.5)[0].numpy()
        assert stems.shape==(3,2,len(prior)) and np.isfinite(stems).all()
        music, effect, dialog = stems.transpose(0,2,1)
        x = original
        active = np.zeros(len(x),bool)
        for a,b in SPEECH[key]:
            active[round(a*SR):round(b*SR)] = True
        print('STEM RMS',key,[round(float(np.sqrt(np.mean(v[active]**2))),5)
                           for v in (music,effect,dialog,x-prior)],flush=True)
        html.append(f'<section><h2>{key}</h2><audio controls src="{key}-A.wav"></audio><p>A · Усиленное подавление</p>')
        for tag,label,data in [('original','Оригинал',x),('v10','V10',prior),
                               ('A','Усиленное подавление',stronger(x,prior,dialog,music)),
                               ('B','Музыка с исходным басом',music)]:
            if tag in ('A','B'):
                data, outside = mix(x,protect_bass(x-data),SPEECH[key])
            else:
                _, outside = mix(x,np.zeros_like(x),SPEECH[key])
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
