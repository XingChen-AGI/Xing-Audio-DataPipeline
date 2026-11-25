import os
import sys

import torch
import torchaudio
from xing_audio_dialectasr.model import XingAudioDialectASRModel

model = XingAudioDialectASRModel(
            config_path='./model/xing_audio_dialectasr/train.yaml', 
            model_path='./model/xing_audio_dialectasr/xing_audio_dialectasr.pt',
            cuda=True)
wav = ['data/cantonese.wav', 'data/minnan.wav', 'data/sichuan.wav', 'data/wuyu.wav']
results = model.transcribe(wav, timestamp=True)
print(results)

wav = [torchaudio.load(w) for w in wav]
results = model.transcribe(wav, timestamp=True)
print(results)
