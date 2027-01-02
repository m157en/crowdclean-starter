"""Local-only DJ cue screening. Never publish transcripts or accept by silence."""
import re
import subprocess
import tempfile
from pathlib import Path
import json
import numpy as np
import torch
import whisper
from cdx23_v10 import BASE

PRIVATE = Path.home()/'.crowdclean-private'
ROOT = BASE/'v13-0eep6ccl'
CUES = ['tomorrowland','tomorrow','crowd','flag','flags','guys','tonight','everybody',
        'hands','clap','jump','belgium','festival','ready','scream','noise','countries',
        'together','sing','thank','welcome','people','microphone','appreciate','cheer']


def decode(model, audio):
    result = model.transcribe(audio,language='en',fp16=False,temperature=0,
                              condition_on_previous_text=False,verbose=None)
    return result['segments']


def cues(text):
    return sorted(set(re.findall('[a-z]+',text.lower())).intersection(CUES))


def main():
    torch.set_num_threads(3)
    model = whisper.load_model('tiny.en',device='cpu',download_root=str(PRIVATE/'whisper'))
    out = Path(tempfile.mkdtemp(prefix='speech-check-',dir=BASE))
    print('OUTPUT',out.name,flush=True)
    for k in ['006','013']:
        for tag in ['original','V12','V13']:
            path = ROOT/f'{k}-{tag}.wav'
            data = whisper.load_audio(str(path))
            text = ' '.join(s['text'] for s in decode(model,data))
            print('QA',k,tag,cues(text),flush=True)
    audio = whisper.load_audio(str(PRIVATE/'lost-frequencies.mp3'))
    assert len(audio)>3500*16000
    hits=[]
    for start in range(0,len(audio)//16000,27):
        for seg in decode(model,audio[16000*start:16000*(start+30)]):
            words = cues(seg['text'])
            if words:
                hits.append([round(start+seg['start'],2),round(start+seg['end'],2),words])
        if start%270==0:
            (out/'partial.json').write_text(json.dumps(hits))
    (out/'cues.json').write_text(json.dumps(hits))
    print('SCAN',len(audio)/16000,len(hits))
    for hit in hits:
        print('CUE',*hit)


if __name__=='__main__':
    main()
