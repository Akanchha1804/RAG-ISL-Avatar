"""
Hindi -> English translation stage (M2).

Why this exists: the gloss pipeline (retrieval, T5, CISLR vocabulary) only
understands English, but M1 emits Hindi transcripts in Devanagari script.
Without translation, Hindi input fell through to a garbage word-by-word echo
of Hindi words that no animation source can resolve.

Approach: script-detect Devanagari -> OPUS-MT hi->en (Helsinki-NLP, ~78M
params, ~0.5s/sentence on CPU) -> the unchanged English pipeline. Retrieval
(M3) and gloss generation then operate on English with no Hindi-specific
branches anywhere else.

Scope notes:
  - Devanagari input (what faster-whisper emits for language="hi") is fully
    supported. Romanized Hinglish ("main kal market ja raha hoon") is NOT:
    the hi->en model mistranslates it, so Latin-script input stays on the
    English path (best-effort, documented gap).
  - Non-Latin, non-Devanagari scripts are reported as unsupported_language
    by the caller instead of producing silent garbage.
"""

import os
import re
import threading
import time

MODEL_NAME = os.environ.get("MT_MODEL", "Helsinki-NLP/opus-mt-hi-en")
DISABLED = os.environ.get("MT_DISABLED", "0") == "1"

_model = None
_tokenizer = None
_load_failed = False
_retry_at = 0.0
_load_lock = threading.Lock()

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def reset_model_state():
    """Test hook: forget load failures and drop cached objects."""
    global _model, _tokenizer, _load_failed, _retry_at
    _retry_at = 0.0
    _model = None
    _tokenizer = None
    _load_failed = False


def is_hindi_text(text: str) -> bool:
    """True when the text contains Devanagari script (M1 Hindi output)."""
    return bool(text and DEVANAGARI_RE.search(text))


def is_unsupported_script(text: str) -> bool:
    """True when text has letters but neither Latin nor Devanagari ones.

    Catches e.g. Tamil/Gurmukhi input that neither the English pipeline
    nor the hi->en translator can handle, so the caller can say so
    explicitly instead of echoing garbage glosses.
    """
    if not text or not text.strip():
        return False
    has_letter = bool(re.search(r"[^\W\d_]", text, re.UNICODE))
    if not has_letter:
        return False
    return not LATIN_RE.search(text) and not DEVANAGARI_RE.search(text)


def _tokenizer_and_model_classes(model_name: str, **kwargs):
    """Classes that can actually load this checkpoint.

    transformers 5 removed slow tokenizers from AutoTokenizer, and the OPUS
    Marian checkpoints ship only a slow sentencepiece tokenizer, so
    AutoTokenizer.from_pretrained(<marian>) raises "Unrecognized
    configuration class ... to build an AutoTokenizer". Marian's explicit
    classes still work (sentencepiece is pinned in requirements.txt); every
    other checkpoint keeps the auto mapping.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_name, **kwargs)
    if config.model_type == "marian":
        from transformers import MarianMTModel, MarianTokenizer

        return MarianTokenizer, MarianMTModel

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    return AutoTokenizer, AutoModelForSeq2SeqLM


def load_model() -> bool:
    global _model, _tokenizer, _load_failed, _retry_at
    if DISABLED:
        return False
    with _load_lock:
        if _model is not None:
            return True
        if _load_failed and time.monotonic() < _retry_at:
            return False
        try:
            print(f"[MT] Loading {MODEL_NAME} (hi->en)...")
            # Prefer the complete cached checkpoint: a network outage must not
            # disable Hindi when its model is already installed.
            try:
                options = {"local_files_only": True}
                tokenizer_cls, model_cls = _tokenizer_and_model_classes(MODEL_NAME, **options)
                tokenizer = tokenizer_cls.from_pretrained(MODEL_NAME, **options)
                model = model_cls.from_pretrained(MODEL_NAME, **options)
            except OSError:
                # First-run cache miss: retain the original download behavior.
                tokenizer_cls, model_cls = _tokenizer_and_model_classes(MODEL_NAME)
                tokenizer = tokenizer_cls.from_pretrained(MODEL_NAME)
                model = model_cls.from_pretrained(MODEL_NAME)
            _tokenizer, _model = tokenizer, model.eval()
            _load_failed = False
            _retry_at = 0.0
            print("[MT] Model loaded.")
            return True
        except Exception as e:
            print(f"[MT] Failed to load model: {e}")
            _model = None
            _tokenizer = None
            # A temporary RAM/network failure must not disable Hindi forever.
            _load_failed = True
            _retry_at = time.monotonic() + 15.0
            return False


def translate_hi_to_en(text: str) -> str | None:
    """Translate Devanagari Hindi to English. None when unavailable/failed."""
    if not text or not text.strip():
        return None
    if not load_model():
        return None
    try:
        import torch

        inputs = _tokenizer(
            [text.strip()],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        with torch.no_grad():
            out = _model.generate(
                **inputs, max_length=128, num_beams=4, early_stopping=True
            )
        result = _tokenizer.decode(out[0], skip_special_tokens=True).strip()
        return result or None
    except Exception as e:
        print(f"[MT] Inference error: {e}")
        return None
