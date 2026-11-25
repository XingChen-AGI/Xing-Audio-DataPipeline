# Copyright 2027 TeleAI. (Author: Changhao Shan)

from typing import Dict, List, Optional, Tuple

import re
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
from torch.nn.utils.rnn import pad_sequence

import yaml
from xing_audio_dialectasr.ctc import CTC
from xing_audio_dialectasr.conformer_encoder import ConformerEncoder, GlobalCMVN
from xing_audio_dialectasr.transformer_decoder import TransformerDecoder
from xing_audio_dialectasr.utils import load_cmvn, read_symbol_table, read_prior_data, read_confusion_data
import time

SAMPLE_RATE = 16000
START_WITH_LID = 8636
START_WITH_NOLID = 8637
_LID_ANY_TOKEN_RE = re.compile(r"<[^<>\n]+>")

class XingAudioDialectASRModel(torch.nn.Module):
    """CTC-attention hybrid Encoder-Decoder model"""
    def __init__(self, config_path, model_path=None, cuda=True):
        super().__init__()
        with open(config_path, 'r') as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)

        mean, istd = load_cmvn(configs['cmvn_conf']['cmvn_file'])
        global_cmvn = GlobalCMVN(torch.from_numpy(mean).float(),
                                 torch.from_numpy(istd).float())
        self.encoder = ConformerEncoder(configs['input_dim'], 
                                        global_cmvn=global_cmvn, 
                                        **configs['encoder_conf'])
        self.decoder = TransformerDecoder(configs['output_dim'], 
                                          self.encoder.output_size(),
                                          **configs['decoder_conf'])
        self.ctc = CTC(configs['output_dim'], self.encoder.output_size())

        if model_path is not None:
            checkpoint = torch.load(model_path, map_location='cpu', mmap=True)
            missing_keys, unexpected_keys = self.load_state_dict(checkpoint, strict=False)
            for key in missing_keys:
                print("missing tensor: {}".format(key))
            for key in unexpected_keys:
                print("unexpected tensor: {}".format(key))

        self.char_dict = read_symbol_table(configs['tokenizer_conf']['symbol_table_path'])

        self.device = torch.device('cpu')
        if cuda:
            self.device = torch.device('cuda')
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        self.ctc = self.ctc.to(self.device)

    def tokens2text(self, tokens):
        text = [self.char_dict[t] for t in tokens]
        text = ''.join(text)
        return text

    def compute_feature(self, wav):
        speech = []
        for wav_file in wav:
            if type(wav_file) is str:
                waveform, sample_rate = torchaudio.load(wav_file)
            elif type(wav_file) in [tuple, list] and len(wav_file) == 2:
                waveform, sample_rate = wav_file
            if waveform.size(0) != 1:
                waveform = waveform[0:1, :]
            if sample_rate != SAMPLE_RATE:
                waveform = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=SAMPLE_RATE)(waveform)
            waveform = waveform * (1 << 15)
            # Only keep key, feat, label
            mat = kaldi.fbank(waveform,
                              num_mel_bins=80,
                              frame_length=25,
                              frame_shift=10,
                              dither=0.0,
                              energy_floor=0.0,
                              sample_frequency=sample_rate,
                              window_type="povey")
            speech.append(mat)

        feats_length = torch.tensor([x.size(0) for x in speech], 
                                    dtype=torch.int64)
        feats = pad_sequence(speech, batch_first=True,
                             padding_value=0)
        return feats, feats_length


    def extract_lid(self, results):
        for result in results:
            for res in result: 
                text = res['text']
                if '<predict_lid>' in text:
                    text = text.replace('<predict_lid>', '')
                    matches = _LID_ANY_TOKEN_RE.findall(text)
                    for m in matches:
                        text = text.replace(m, '')
                    lid = ''.join(matches)
                else:
                    text = text.replace('<not_predict_lid>', '')
                    lid = ''
                res['text'] = text
                res['lid'] = lid
        return results


    def decode(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        beam_size: int = 10,
        length_penalty: float = 0.0,
        nbest: int = 1, 
        start_id: int = -1,
        timestamp: bool = False,
    ):
        assert speech.shape[0] == speech_lengths.shape[0]
        enc_outputs, enc_lengths, enc_mask = self.encoder(speech, speech_lengths)
        ctc_logits = self.ctc(enc_outputs)
        nbest_hyps = self.decoder.batch_beam_search(
            enc_outputs, enc_mask, beam_size, nbest=nbest, decode_max_len=0,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
            elm=None, elm_weight=0.0, start_id=start_id)
        results = []
        for i, hyps in enumerate(nbest_hyps):
            result = []
            for n, hyp in enumerate(hyps):
                conf = hyp['confidence'].item()
                token = hyp['yseq'].tolist()
                text = self.tokens2text(token)
                res = {'nbest_id': n, 'confidence': conf, 'text': text, 'token': token}
                if timestamp:
                    n_ctc_logits = ctc_logits[i, :enc_lengths[i]]
                    y = hyp['yseq']
                    y = y[(y != 0) & ((y < 8632) | (y > 8711))]
                    if y.numel() > 0 and n_ctc_logits.size(0) > 0 and y.numel() <= n_ctc_logits.size(0):
                        alignment, _ = torchaudio.functional.forced_align(
                            n_ctc_logits.unsqueeze(0), y.unsqueeze(0).to(n_ctc_logits.device), blank=0)
                        alignment = alignment[0].cpu().tolist()
                        start_times, end_times = self.ctc.ctc_alignment_to_timestamp(
                            alignment, self.encoder.subsampling, blank_id=0)
                        timestamp = [[c.item(), s, e] for c, s, e in zip(y, start_times, end_times)]
                        res['timestamp'] = timestamp
                result.append(res)
            results.append(result)
        return results

    def transcribe(self, wav, start_id=START_WITH_LID, timestamp=False):
        """Transcribe for cli"""
        self.eval()
        with torch.no_grad():
            speech, speech_lengths = self.compute_feature(wav)
            speech = speech.to(self.device)
            speech_lengths = speech_lengths.to(self.device)
            results = self.decode(speech, speech_lengths, start_id=start_id, timestamp=timestamp)
            results = self.extract_lid(results)
        return results


class XingAudioDialectLIDModel(torch.nn.Module):
    """CTC-attention hybrid Encoder-Decoder model"""
    def __init__(self, config_path, model_path=None, cuda=True):
        super().__init__()
        with open(config_path, 'r') as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)

        mean, istd = load_cmvn(configs['cmvn_conf']['cmvn_file'])
        global_cmvn = GlobalCMVN(torch.from_numpy(mean).float(),
                                 torch.from_numpy(istd).float())
        self.encoder = ConformerEncoder(configs['input_dim'], 
                                        global_cmvn=global_cmvn, 
                                        **configs['encoder_conf'])
        self.decoder = TransformerDecoder(configs['output_dim'], 
                                          self.encoder.output_size(),
                                          **configs['decoder_conf'])
        self.ctc = CTC(configs['output_dim'], self.encoder.output_size())

        if model_path is not None:
            checkpoint = torch.load(model_path, map_location='cpu', mmap=True)
            missing_keys, unexpected_keys = self.load_state_dict(checkpoint, strict=False)
            for key in missing_keys:
                print("missing tensor: {}".format(key))
            for key in unexpected_keys:
                print("unexpected tensor: {}".format(key))

        self.char_dict = read_symbol_table(configs['tokenizer_conf']['symbol_table_path'])
        self.prior_dict = read_prior_data(configs['prior_file'])
        self.confusion_matrix = read_confusion_data(configs['confusion_file'])

        self.device = torch.device('cpu')
        if cuda:
            self.device = torch.device('cuda')
        self.encoder = self.encoder.to(self.device)
        self.decoder = self.decoder.to(self.device)
        self.ctc = self.ctc.to(self.device)

    def tokens2text(self, tokens):
        text = [self.char_dict[t] for t in tokens]
        text = ''.join(text)
        return text

    def compute_feature(self, wav):
        speech = []
        for wav_file in wav:
            if type(wav_file) is str:
                waveform, sample_rate = torchaudio.load(wav_file)
            elif type(wav_file) in [tuple, list] and len(wav_file) == 2:
                waveform, sample_rate = wav_file
            if waveform.size(0) != 1:
                waveform = waveform[0:1, :]
            if sample_rate != SAMPLE_RATE:
                waveform = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=SAMPLE_RATE)(waveform)
            waveform = waveform * (1 << 15)
            # Only keep key, feat, label
            mat = kaldi.fbank(waveform,
                              num_mel_bins=80,
                              frame_length=25,
                              frame_shift=10,
                              dither=0.0,
                              energy_floor=0.0,
                              sample_frequency=sample_rate,
                              window_type="povey")
            speech.append(mat)

        feats_length = torch.tensor([x.size(0) for x in speech], 
                                    dtype=torch.int64)
        feats = pad_sequence(speech, batch_first=True,
                             padding_value=0)
        return feats, feats_length

    def postprocess(self, data):
        for d in data:
            d['confidence'] += self.prior_dict.get(d['text'], 0.0)
        data.sort(key=lambda d: d['confidence'], reverse=True)
        if data[0]['text'] in self.confusion_matrix.keys():
            cm = self.confusion_matrix[data[0]['text']]
            for i, d in enumerate(data[1:]):
                d['confidence'] += cm.get(d['text'], [0.0, 0.0, 0.0, 0.0])[i]
        data.sort(key=lambda d: d['confidence'], reverse=True)
        for i, d in enumerate(data):
            d['nbest_id'] = i
        return data


    def decode(
        self,
        speech: torch.Tensor,
        speech_lengths: torch.Tensor,
        beam_size: int = 10,
        length_penalty: float = 0.0,
        nbest: int = 1, 
    ):
        assert speech.shape[0] == speech_lengths.shape[0]
        enc_outputs, enc_lengths, enc_mask = self.encoder(speech, speech_lengths)
        nbest_hyps = self.decoder.batch_beam_search(
            enc_outputs, enc_mask, beam_size, nbest=nbest, decode_max_len=4,
            softmax_smoothing=1.25, length_penalty=0.6, eos_penalty=1.0,
            elm=None, elm_weight=0.0, start_id=-1)
        results = []
        for i, hyps in enumerate(nbest_hyps):
            result = []
            for n, hyp in enumerate(hyps):
                conf = hyp['confidence'].item()
                token = hyp['yseq'].tolist()
                text = self.tokens2text(token)
                res = {'nbest_id': n, 'confidence': conf, 'text': text, 'token': token}
                result.append(res)
            result = self.postprocess(result)
            results.append(result)
        return results

    def transcribe(self, wav):
        """Transcribe for cli"""
        self.eval()
        with torch.no_grad():
            speech, speech_lengths = self.compute_feature(wav)
            speech = speech.to(self.device)
            speech_lengths = speech_lengths.to(self.device)
            results = self.decode(speech, speech_lengths, nbest=5)
        return results

