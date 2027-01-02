"""Local ranking. A missing transcript alone never qualifies a candidate."""
from dj_check import PRIVATE, ROOT, decode, whisper, torch
from cdx23_v10 import SPEECH
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import soundfile as sf
import re, json, tempfile
from pathlib import Path

SR=44100
WORDS={'006':{'tomorrow','tomorrowland','guys','music','tonight','ready','hope','new'},
       '013':{'everybody','see','put','flags','flag','crowd','guys','come','where','from','wanna'}}


def check(model,x,key):
    audio = signal.resample_poly(x.mean(1),160,441).astype('float32')
    text = ' '.join(s['text'] for s in decode(model,audio))
    return sorted(set(re.findall('[a-z]+',text.lower())) & WORDS[key])


def bands(x,lo,hi):
    return signal.sosfiltfilt(signal.butter(4,[lo,hi],btype="bandpass",fs=SR,output='sos'),x,axis=0)


def power(x):
    return np.mean(x.astype(float)**2,axis=1).reshape(-1,2205).mean(1)


def db(b,a):
    return 10*np.log10((b+1e-14)/(a+1e-14))


def repair(x,v,spans):
    # Recover presence only in the retained signal. Never mix the extracted words back in.
    ts=np.arange(len(x))/SR
    masker=np.maximum.reduce([np.interp(ts,[a-.09,a,b,b+.18],[0,1,1,0]) for a,b in spans])
    y=v.astype(float)
    for lo,hi,bound in [(140,450,1.3),(450,2000,1.5),(2000,8000,3.8),(8000,15000,2.2)]:
        detail=bands(v,lo,hi)
        p,q=[gaussian_filter1d(power(z),6) for z in (bands(x,lo,hi),detail)]
        restore=np.clip(.55*db(p,q),0,bound)
        boost=np.interp(ts,np.arange(len(q))*.05+.025,restore)
        y+=detail*(10**(boost*masker/20)-1)[:,None]
    return y


def assess(x,y,spans):
    t=np.arange(len(x))/SR
    speech=np.maximum.reduce([(t>=a)&(t<b) for a,b in spans])
    protected=np.minimum.reduce([(t<a-.09)|(t>b+.18) for a,b in spans])
    assert np.array_equal(x[protected],y[protected]) and np.max(np.abs(y))<1
    frames=speech.reshape(-1,2205).mean(1)>.8
    gaps=(~frames)&(np.arange(len(frames))*.05>spans[0][0])&(np.arange(len(frames))*.05<spans[-1][1])
    scores=[]
    for lo,hi in [(30,110),(250,2000),(2000,8000)]:
        a,b=[power(bands(v,lo,hi)) for v in (x,y)]
        scores.append(round(float(db(b[frames].mean(),a[frames].mean())),2))
        if hi==8000:
            scores.append(round(float(db(b[gaps].mean(),a[gaps].mean())),2) if gaps.any() else None)
            scores.append(round(float(np.percentile(db(b,a)[frames],10)),2))
    return scores


def main():
    torch.set_num_threads(3)
    model=whisper.load_model('tiny.en',device='cpu',download_root=str(PRIVATE/'whisper'))
    folder=Path(tempfile.mkdtemp(prefix='qa-mix-',dir=ROOT.parent))
    print('OUTPUT',folder.name)
    for k,spans in SPEECH.items():
        def read(tag):
            y,sr=sf.read(ROOT/f'{k}-{tag}.wav')
            assert sr==SR
            return y
        x=read('original')
        reference=check(model,x,k)
        print('REF',k,reference)
        best=None
        for tag,v in [('V12',read('V12')),('V13',read('V13')),('detail',repair(x,read('V12'),spans))]:
            y=np.floor(v*8388608)/8388608
            scores=assess(x,y,spans)
            words=check(model,y,k)
            removed=check(model,x-y,k)
            bass,mid,high,gap,tail=scores
            ok=(len(reference)>=2 and len(removed)>=2 and not words and abs(bass)<.5
                and mid>=-4.5 and -5<=high<=1 and abs(gap or 0)<2 and tail>=-10)
            print('QA',k,tag,scores,words,removed,ok,flush=True)
            rank=abs(mid)+abs(high)+abs(gap or 0)
            if ok and (best is None or rank<best[0]):
                best=rank,tag,y
        if best:
            sf.write(folder/f'{k}.wav',best[2],SR,subtype='PCM_24')
            print('SELECT',k,best[1])
        else:
            print('REJECT',k)


if __name__=='__main__':
    main()
