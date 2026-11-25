"""Multilingual forced alignment pipeline.

Pipeline stages:
    g2p_mix -> romanization (uroman) -> normalization -> tokenizer -> MMS FA

Given audio waveforms and corresponding transcripts (optionally mixed Chinese,
Japanese, Korean, English, etc.), produces per-token time stamps and confidence
scores.
"""

import re
from dataclasses import dataclass
from typing import Any

import torch
import torchaudio
import uroman as ur
from g2p_mix import G2pMix
from torchaudio.pipelines import MMS_FA as MMS_FA_BUNDLE

from pipelines.stage51_ctc.mms_fa_align.text_normalizer import normalize_uroman

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


# All-caps words containing an apostrophe, e.g. ``I'M``, ``UK'S``.
_UPPER_APOSTROPHE_RE = re.compile(r"\b[A-Z]+['][A-Z]+\b")

# Whitespace run, used for equality-check strips.
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TokenInfo:
    """A single token produced by the g2p stage.

    Attributes:
        word: Original surface text of the token.
        lang: Language tag — one of ``"ZH"``, ``"EN"``, ``"NUM"``, ``"SYM"``,
            ``"OTHER"``.
        phones: Phoneme list (structure depends on ``lang``).
        start: Character offset of ``word`` in the source text.
    """

    word: str
    lang: str
    phones: Any
    start: int


@dataclass
class AlignResult:
    """Alignment result for a single token.

    Attributes:
        word: Original surface text.
        phones: Romanized phone string, or ``None`` if no alignment.
        lang: Language tag.
        start: Start time in seconds, or ``None``.
        end: End time in seconds, or ``None``.
        score: Confidence score in ``[0, 1]``, or ``None``.
    """

    word: str
    phones: str | None
    lang: str
    start: float | None
    end: float | None
    score: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation (for JSON serialization)."""
        return {
            "word": self.word,
            "phones": self.phones,
            "lang": self.lang,
            "start": self.start,
            "end": self.end,
            "score": self.score,
        }


@dataclass
class _ProcessedItem:
    """Intermediate representation of one input item after text processing."""

    token_infos: list[TokenInfo]
    transcript: list[str]
    token_to_words_map: list[list[int]]
    text: str


# ---------------------------------------------------------------------------
# Aligner
# ---------------------------------------------------------------------------


class MultiLingualAligner:
    """Multilingual forced aligner backed by MMS FA.

    Pipeline stages:
        1. **g2p** — Chinese word segmentation + pinyin, English word
           segmentation.  Non-covered scripts (Japanese kana, Hangul, …) are
           recovered as ``OTHER`` tokens.
        2. **Romanize + normalize** — ``uroman`` converts non-Latin scripts to
           Latin; the result is lowercased and filtered to ``[a-z']``.
        3. **Forced alignment** — MMS FA model produces frame-level emissions;
           the torchaudio aligner maps them to token-level time spans.

    Args:
        device: ``"cuda"`` / ``"cpu"``.  Auto-detected when ``None``.
        use_g2pw: Enable g2pw model in G2pMix.
        model_dir: Torch hub cache directory for MMS FA weights.
        batch_size: Number of waveforms per model forward pass.
    """

    def __init__(
        self,
        device: str = "cpu",
        use_g2pw: bool = False,
        model_dir: str = "",
        batch_size: int = 8,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.g2p = G2pMix(g2pw=use_g2pw, tn=False)
        self.uroman = ur.Uroman()

        torch.hub.set_dir(model_dir)
        self.model = MMS_FA_BUNDLE.get_model(with_star=False).to(self.device)
        self.model.eval()

        # MMS FA normalizes the entire batch at once by default; zero-padded
        # values skew the layer-norm statistics per item.  Disable the model's
        # internal normalization and apply it per-item in ``align()`` instead.
        self.model.normalize_waveform = False

        self.tokenizer = MMS_FA_BUNDLE.get_tokenizer()
        self.aligner = MMS_FA_BUNDLE.get_aligner()
        self.sample_rate = MMS_FA_BUNDLE.sample_rate
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Stage 1 — g2p
    # ------------------------------------------------------------------

    @staticmethod
    def _split_gap(gap: str, base: int) -> list[TokenInfo]:
        """Split an uncovered text segment into ``OTHER`` tokens by whitespace.

        ``re.finditer`` is used (rather than ``str.find``) so that repeated
        segments — e.g. ``"こんにちは こんにちは"`` — each get the correct
        character offset.

        Args:
            gap: The uncovered substring of the source text.
            base: Character offset of ``gap`` within the full source text.

        Returns:
            One :class:`TokenInfo` per non-whitespace run.
        """
        tokens: list[TokenInfo] = []
        for m in re.finditer(r"\S+", gap):
            seg = m.group(0)
            tokens.append(TokenInfo(word=seg, lang="OTHER", phones=[seg], start=base + m.start()))
        return tokens

    def _g2p_tokenize(self, text: str) -> list[TokenInfo]:
        """Run g2p_mix and recover uncovered tokens.

        g2p_mix handles Chinese and English but silently ignores other scripts
        (Japanese kana, Hangul, …).  This method detects those gaps and creates
        ``OTHER`` tokens so the full source text is covered.

        Note:
            g2p_mix v0.6.0 raises ``KeyError("'")`` for all-caps apostrophe
            words (e.g. ``I'M``) because the apostrophe is absent from
            CMUDICT.  Such words are lowercased before g2p as a workaround.

        Args:
            text: Source text to tokenize.

        Returns:
            Ordered list of :class:`TokenInfo` covering **all** characters in
            ``text``.

        Raises:
            RuntimeError: If pre-processing changes string length or g2p
                output cannot be aligned back to the source text.
        """
        # Lowercase all-caps apostrophe words (I'M -> i'm) to avoid g2p KeyError.
        text_pre = _UPPER_APOSTROPHE_RE.sub(lambda m: m.group(0).lower(), text)
        if len(text_pre) != len(text):
            raise RuntimeError(
                "Pre-processing changed string length; "
                "this should not happen with the current regex."
            )

        raw_tokens = self.g2p.g2p(text_pre)

        # Collect g2p tokens, tracking their positions in the original text.
        g2p_tokens: list[TokenInfo] = []
        covered_ranges: list[tuple[int, int]] = []
        prev_end = 0
        for token in raw_tokens:
            word = token.word
            start = text.find(word, prev_end)
            if start == -1:
                start = text_pre.find(word, prev_end)
                if start == -1:
                    raise RuntimeError(f"g2p token {word!r} cannot be located in source text.")
                word = text[start : start + len(word)]
            end = start + len(word)
            covered_ranges.append((start, end))
            prev_end = end
            g2p_tokens.append(
                TokenInfo(word=word, lang=token.lang, phones=token.phones, start=start)
            )

        # Find uncovered segments (Japanese/Korean/etc.) and fill them in.
        gap_tokens: list[TokenInfo] = []
        cursor = 0
        for start, end in covered_ranges:
            if start > cursor:
                gap_tokens.extend(self._split_gap(text[cursor:start], cursor))
            cursor = end
        if cursor < len(text):
            gap_tokens.extend(self._split_gap(text[cursor:], cursor))

        all_tokens = g2p_tokens + gap_tokens
        all_tokens.sort(key=lambda t: t.start)

        # Sanity check: concatenated words must reproduce the source text
        # (ignoring whitespace).
        # TODO: merge adjacent SYM + OTHER tokens.
        reconstructed = "".join(t.word for t in all_tokens)
        if _WS_RE.sub("", reconstructed) != _WS_RE.sub("", text):
            raise RuntimeError(
                f"Reconstructed text does not match source: "
                f"got {reconstructed!r} expected {text!r}."
            )

        return all_tokens

    # ------------------------------------------------------------------
    # Stage 2 — Romanize + normalize
    # ------------------------------------------------------------------

    @staticmethod
    def _token_to_romanizable(token: TokenInfo) -> str:
        """Convert a token to a string suitable for ``uroman``.

        - **ZH** — pinyin with tone digits stripped.
        - **EN** — lowercased surface word.
        - **NUM** / **OTHER** — surface word as-is (uroman handles it).

        Returns an empty string for tokens that should be skipped.
        """
        lang = token.lang
        word = token.word
        phones = token.phones

        if lang == "ZH":
            parts: list[str] = []
            for phone_list in phones:
                if isinstance(phone_list, list):
                    cleaned = [p[:-1] if p and p[-1].isdigit() else p for p in phone_list if p]
                    syllable = "".join(cleaned)
                    if syllable:
                        parts.append(syllable)
                elif isinstance(phone_list, str) and phone_list:
                    parts.append(phone_list[:-1] if phone_list[-1:].isdigit() else phone_list)
            return "".join(parts) if parts else word

        if lang == "EN":
            return word.lower()

        # NUM, OTHER, SYM — return as-is.
        return word

    def _romanize_and_normalize(self, tokens: list[TokenInfo]) -> tuple[list[str], list[list[int]]]:
        """Romanize and normalize tokens, building a token-to-word mapping.

        Args:
            tokens: Output of :meth:`_g2p_tokenize`.

        Returns:
            A pair ``(transcript, token_to_words_map)`` where:

            * ``transcript`` — list of normalized Latin words fed to the MMS
              tokenizer.
            * ``token_to_words_map`` — for each input token, the list of
              indices into ``transcript`` it produced.
        """
        transcript: list[str] = []
        token_to_words_map: list[list[int]] = []

        for token in tokens:
            text_to_romanize = self._token_to_romanizable(token)
            if not text_to_romanize:
                token_to_words_map.append([])
                continue

            romanized = normalize_uroman(self.uroman.romanize_string(text_to_romanize))

            word_indices: list[int] = []
            for w in romanized.split():
                if w:
                    word_indices.append(len(transcript))
                    transcript.append(w)

            token_to_words_map.append(word_indices)

        return transcript, token_to_words_map

    # ------------------------------------------------------------------
    # Stage 3 — Forced alignment
    # ------------------------------------------------------------------

    def _align_single_emission(
        self,
        emission: torch.Tensor,
        length: int,
        waveform: torch.Tensor,
        transcript: list[str],
        token_infos: list[TokenInfo],
        token_to_words_map: list[list[int]],
    ) -> list[AlignResult]:
        """Run forced alignment on one emission and build token-level results.

        Args:
            emission: Model output ``(num_frames, vocab)``.
            length: Actual number of frames for this item.
            waveform: Original (pre-pad) mono waveform ``(1, num_samples)``.
            transcript: Romanized word list.
            token_infos: g2p token list.
            token_to_words_map: Mapping from token index to transcript indices.

        Returns:
            One :class:`AlignResult` per token.
        """
        with torch.inference_mode():
            token_spans = self.aligner(emission[:length], self.tokenizer(transcript))

        ratio = waveform.size(1) / length

        # Build per-transcript-word results.
        word_results: dict[int, dict[str, float | str]] = {}
        for idx, (word, spans) in enumerate(zip(transcript, token_spans, strict=True)):
            if not spans:
                continue
            x0 = int(ratio * spans[0].start)
            x1 = int(ratio * spans[-1].end)
            total_frames = sum(s.end - s.start for s in spans)
            word_score = sum(s.score * (s.end - s.start) for s in spans) / total_frames
            word_results[idx] = {
                "phones": word,
                "start": x0 / self.sample_rate,
                "end": x1 / self.sample_rate,
                "score": word_score,
            }

        # Map transcript-word results back to original tokens.
        results: list[AlignResult] = []
        for token_idx, word_indices in enumerate(token_to_words_map):
            token = token_infos[token_idx]

            if not word_indices:
                results.append(
                    AlignResult(
                        word=token.word,
                        phones=None,
                        lang=token.lang,
                        start=None,
                        end=None,
                        score=None,
                    )
                )
                continue

            # Duration-weighted average score across mapped words.
            total_score = 0.0
            total_duration = 0.0
            phones_parts: list[str] = []
            for wi in word_indices:
                wr = word_results[wi]
                duration: float = wr["end"] - wr["start"]  # type: ignore[operator]
                total_score += wr["score"] * duration  # type: ignore[operator]
                total_duration += duration
                phones_parts.append(str(wr["phones"]))

            results.append(
                AlignResult(
                    word=token.word,
                    phones=" ".join(phones_parts),
                    lang=token.lang,
                    start=word_results[word_indices[0]]["start"],  # type: ignore[arg-type]
                    end=word_results[word_indices[-1]]["end"],  # type: ignore[arg-type]
                    score=total_score / total_duration if total_duration > 0 else 0.0,
                )
            )

        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def align(self, items: list[dict[str, Any]]) -> list[list[AlignResult]]:
        """Run batched forced alignment.

        Args:
            items: List of dicts, each containing:

                * ``waveform`` — ``torch.Tensor`` of shape ``(channel, num_samples)``.
                * ``sample_rate`` — int, sample rate of ``waveform``.
                * ``text`` — str, transcript text.

        Returns:
            One list of :class:`AlignResult` per input item, in the same order.
        """
        if not items:
            return []

        # -- Text processing (per item) --
        processed: list[_ProcessedItem] = []
        for item in items:
            text = item["text"]
            token_infos = self._g2p_tokenize(text)
            transcript, token_to_words_map = self._romanize_and_normalize(token_infos)
            processed.append(
                _ProcessedItem(
                    token_infos=token_infos,
                    transcript=transcript,
                    token_to_words_map=token_to_words_map,
                    text=text,
                )
            )

        # -- Audio pre-processing (per item) --
        waveforms: list[torch.Tensor] = []
        for item in items:
            waveform = item["waveform"]
            sample_rate = item["sample_rate"]
            if sample_rate != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveforms.append(waveform)

        # -- Partition: items with empty transcript skip model inference --
        all_results: list[list[AlignResult] | None] = [None] * len(items)
        infer_indices: list[int] = []
        infer_waveforms: list[torch.Tensor] = []

        for i, p in enumerate(processed):
            if not p.transcript:
                all_results[i] = [
                    AlignResult(
                        word=ti.word,
                        phones=None,
                        lang=ti.lang,
                        start=None,
                        end=None,
                        score=None,
                    )
                    for ti in p.token_infos
                ]
            else:
                infer_indices.append(i)
                infer_waveforms.append(waveforms[i])

        # -- Batched model inference --
        for batch_start in range(0, len(infer_waveforms), self.batch_size):
            batch_waveforms = infer_waveforms[batch_start : batch_start + self.batch_size]
            batch_indices = infer_indices[batch_start : batch_start + self.batch_size]

            # Pad to a common length; apply per-item layer-norm.
            max_len = max(w.size(1) for w in batch_waveforms)
            batch_audio = torch.zeros(len(batch_waveforms), max_len)
            audio_lens = torch.zeros(len(batch_waveforms), dtype=torch.int32)
            for j, w in enumerate(batch_waveforms):
                w_1d = w.squeeze(0)
                w_1d = torch.nn.functional.layer_norm(w_1d, w_1d.shape)
                batch_audio[j, : w_1d.size(0)] = w_1d
                audio_lens[j] = w_1d.size(0)

            with torch.inference_mode():
                emissions, lengths = self.model(
                    batch_audio.to(self.device),
                    audio_lens.to(self.device),
                )

            for j, idx in enumerate(batch_indices):
                p = processed[idx]
                all_results[idx] = self._align_single_emission(
                    emission=emissions[j],
                    length=lengths[j].item(),
                    waveform=batch_waveforms[j],
                    transcript=p.transcript,
                    token_infos=p.token_infos,
                    token_to_words_map=p.token_to_words_map,
                )

        return all_results  # type: ignore[return-value]

    def align_multi_text(self, items: list[dict[str, Any]]) -> list[list[list[AlignResult] | None]]:
        """Run batched forced alignment where each waveform has multiple texts.

        Emission is computed once per waveform, then alignment is performed
        separately for each text — avoiding redundant model forward passes.

        Args:
            items: List of dicts, each containing:

                * ``waveform`` — ``torch.Tensor`` of shape ``(channel, num_samples)``.
                * ``sample_rate`` — int, sample rate of ``waveform``.
                * ``texts`` — list[str], one or more transcript texts for the
                  same audio segment.

        Returns:
            One ``list[list[AlignResult] | None]`` per input item.  The outer
            list corresponds to ``items`` (same order); the inner list
            corresponds to ``texts`` within that item.  ``None`` indicates that
            text failed during processing or alignment — other texts for the
            same audio are unaffected.
        """
        if not items:
            return []

        # -- Text processing (per item, per text) --
        processed_groups: list[list[_ProcessedItem | None]] = []
        for item in items:
            texts = item["texts"]
            group: list[_ProcessedItem | None] = []
            for text in texts:
                try:
                    token_infos = self._g2p_tokenize(text)
                    transcript, token_to_words_map = self._romanize_and_normalize(token_infos)
                    group.append(
                        _ProcessedItem(
                            token_infos=token_infos,
                            transcript=transcript,
                            token_to_words_map=token_to_words_map,
                            text=text,
                        )
                    )
                except Exception:
                    group.append(None)
            processed_groups.append(group)

        # -- Audio pre-processing (per item) --
        waveforms: list[torch.Tensor] = []
        for item in items:
            waveform = item["waveform"]
            sample_rate = item["sample_rate"]
            if sample_rate != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveforms.append(waveform)

        # -- Batched model inference (one emission per waveform) --
        all_results: list[list[list[AlignResult] | None]] = [
            [None for _ in group] for group in processed_groups
        ]
        for batch_start in range(0, len(waveforms), self.batch_size):
            batch_waveforms = waveforms[batch_start : batch_start + self.batch_size]
            batch_indices = list(
                range(batch_start, min(batch_start + self.batch_size, len(waveforms)))
            )

            # Pad to a common length; apply per-item layer-norm.
            max_len = max(w.size(1) for w in batch_waveforms)
            batch_audio = torch.zeros(len(batch_waveforms), max_len)
            audio_lens = torch.zeros(len(batch_waveforms), dtype=torch.int32)
            for j, w in enumerate(batch_waveforms):
                w_1d = w.squeeze(0)
                w_1d = torch.nn.functional.layer_norm(w_1d, w_1d.shape)
                batch_audio[j, : w_1d.size(0)] = w_1d
                audio_lens[j] = w_1d.size(0)

            with torch.inference_mode():
                emissions, lengths = self.model(
                    batch_audio.to(self.device),
                    audio_lens.to(self.device),
                )

            for j, idx in enumerate(batch_indices):
                group = processed_groups[idx]
                for text_idx, p in enumerate(group):
                    # 文本处理阶段失败的，直接返回 None 结果
                    if p is None:
                        all_results[idx][text_idx] = None
                        continue
                    try:
                        if not p.transcript:
                            all_results[idx][text_idx] = [
                                AlignResult(
                                    word=ti.word,
                                    phones=None,
                                    lang=ti.lang,
                                    start=None,
                                    end=None,
                                    score=None,
                                )
                                for ti in p.token_infos
                            ]
                        else:
                            all_results[idx][text_idx] = self._align_single_emission(
                                emission=emissions[j],
                                length=lengths[j].item(),
                                waveform=batch_waveforms[j],
                                transcript=p.transcript,
                                token_infos=p.token_infos,
                                token_to_words_map=p.token_to_words_map,
                            )
                    except Exception:
                        all_results[idx][text_idx] = None

        return all_results
