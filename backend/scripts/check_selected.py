"""Independent CPU speech check and one private audition WAV with no rejected takes."""
from rank_pilots import *
import hashlib


def recognize(model,z):
    audio = signal.resample_poly(z,160,441).astype('float32')
    return ' '.join(s['text'] for s in decode(model,audio))


def main():
    torch.set_num_threads(3)
    model = whisper.load_model('base.en',device='cpu',download_root=str(PRIVATE/'whisper'))
    selected = ROOT.parent/'qa-mix-r5olwyr3'
    clips=[]
    for k in ('006','013'):
        x,sr=sf.read(ROOT/f'{k}-original.wav')
        y,rate=sf.read(selected/f'{k}.wav')
        assert sr==rate==SR and x.shape==y.shape
        scores=assess(x,y,SPEECH[k])
        print('METRIC',k,scores,flush=True)
        words=WORDS[k]|{'tomorrowland','tomorrow','everybody','tonight','crowd'}
        def detect(z):
            return sorted(words & set(re.findall('[a-z]+',recognize(model,z).lower())))
        original=detect(x.mean(1))
        removed=detect((x-y).mean(1))
        heard=detect(y.mean(1))
        emphasis=bands(y,220,5600).mean(1)
        boosted=detect(emphasis/max(.001,np.max(np.abs(emphasis)))*.85)
        print('VERIFY',k,original,removed,heard,boosted,flush=True)
        if len(original)>=2 and len(removed)>=2 and not heard and not boosted:
            clips.append(y)
    if len(clips)!=2:
        print('REJECT',len(clips))
        return
    out=Path(tempfile.mkdtemp(prefix='approved-check-',dir=ROOT.parent))
    file=out/'CrowdClean-check.wav'
    data=np.vstack([clips[0],np.zeros((SR,2)),clips[1]])
    sf.write(file,data,SR,subtype='PCM_24')
    check,rate=sf.read(file)
    assert rate==SR and np.array_equal(data,check)
    print('OUTPUT',out.name,file.name,len(data),flush=True)


if __name__=='__main__':
    main()
