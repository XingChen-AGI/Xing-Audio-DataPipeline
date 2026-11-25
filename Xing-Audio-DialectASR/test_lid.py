import os
import sys
import torch
import torchaudio

from xing_audio_dialectasr.model import XingAudioDialectLIDModel


model = XingAudioDialectLIDModel(
            config_path='./model/xing_audio_dialectlid/train.yaml', 
            model_path='./model/xing_audio_dialectlid/xing_audio_dialectlid.pt', 
            cuda=True)
wav = ['data/cantonese.wav', 'data/minnan.wav', 'data/sichuan.wav', 'data/wuyu.wav']
results = model.transcribe(wav)
print(results)

wav = [torchaudio.load(w) for w in wav]
results = model.transcribe(wav)
print(results)
