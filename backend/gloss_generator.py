"""
Gloss Generator Module.
Uses fine-tuned Flan-T5-small for English-to-ISL gloss generation.

Two prompt families exist and the checkpoint decides which one is live:

  context_v1  (prompt_format=context_v1 in TRAINING_INFO.txt)
      Retrieved examples:
      English: <retrieved sentence>
      ISL: <retrieved glosses>
      ...
      Target English: <query>
      Generate ISL gloss:

  legacy
      translate English to ISL: <query>

The legacy checkpoint was trained only on the bare line, so injecting
retrieved pairs made it stitch them together instead of translating the
query. The context-capable checkpoint is trained on BOTH forms (with and
without the retrieved block), so RAG on/off changes only whether context is
present - not which model or decoding is used.
"""

import time
from pathlib import Path

from paths import get_paths

# The context-capable checkpoint was trained with exactly this many retrieved
# pairs per prompt (notebooks/finetune_t5_context.py: CONTEXT_EXAMPLES = 2).
# Retrieval still returns top_k (default 5) candidates for the UI and for
# evidence, but the prompt must keep the trained shape, or inference sees a
# 5-pair block it never saw during training. Two pairs also matches the DFD's
# "sentence + 2-3 retrieved examples" edge (Slide 13).
MAX_CONTEXT_EXAMPLES = 2

_paths = get_paths()
MODEL_DIR = _paths.model_dir

_model = None
_tokenizer = None
_model_available = False
# Set once a load attempt has failed so a broken directory is not re-read on
# every request (each attempt costs a ~300 MB from_pretrained).
_load_failed = False

# A load can fail for a transient reason (Windows Application Control briefly
# blocking a torch DLL, a short-lived memory spike). Those used to disable the
# model for the whole process, so every later request silently fell back to
# word_by_word. Retry a bounded number of times after a cooldown instead.
_MAX_LOAD_ATTEMPTS = 3
_RETRY_COOLDOWN_S = 30.0
_load_attempts = 0
_retry_at = 0.0

TRAINING_PREFIX = "translate English to ISL: "
CONTEXT_PROMPT_FORMAT = "context_v1"
_CONTEXT_MARKER = "prompt_format=context_v1"
_context_prompt_supported = None


def supports_context_prompt() -> bool:
    """True when this checkpoint was trained on the structured context prompt.

    TRAINING_INFO.txt is written by the training script; the marker keeps the
    old checkpoint on its bare prompt instead of feeding it an out-of-
    distribution format that was already shown to produce stitched glosses.
    """
    global _context_prompt_supported
    if _context_prompt_supported is None:
        try:
            info = (MODEL_DIR / "TRAINING_INFO.txt").read_text(encoding="utf-8")
        except OSError:
            _context_prompt_supported = False
        else:
            _context_prompt_supported = _CONTEXT_MARKER in info.lower()
    return _context_prompt_supported


def is_model_available():
    global _model_available
    if _model is not None:
        return True
    if _load_failed:
        # Transient failures should not disable generation for the lifetime of
        # the process: retry once the cooldown has elapsed, up to the cap.
        if _load_attempts < _MAX_LOAD_ATTEMPTS and time.monotonic() >= _retry_at:
            return load_model()
        return False
    if not _model_available and MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        _model_available = True
    return _model_available


def reset_model_state():
    """Test hook: forget any previous load failure and drop the cached model."""
    global _model, _tokenizer, _model_available, _load_failed, _context_prompt_supported
    global _load_attempts, _retry_at
    _model = None
    _tokenizer = None
    _model_available = False
    _load_failed = False
    _context_prompt_supported = None
    _load_attempts = 0
    _retry_at = 0.0


def load_model():
    global _model, _tokenizer, _model_available, _load_failed
    global _load_attempts, _retry_at

    if _model is not None:
        return True

    if _load_failed:
        if _load_attempts >= _MAX_LOAD_ATTEMPTS or time.monotonic() < _retry_at:
            return False
        # Cooldown elapsed and attempts remain: clear the flag and try again.
        _load_failed = False

    if not MODEL_DIR.exists() or not any(MODEL_DIR.iterdir()):
        print(f"[GlossGenerator] Model not found at {MODEL_DIR}")
        _model_available = False
        _load_failed = True
        return False

    _load_attempts += 1
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch

        print("[GlossGenerator] Loading fine-tuned Flan-T5 model...")
        _tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        _model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR))

        if torch.cuda.is_available():
            _model = _model.cuda()

        _model_available = True
        _load_attempts = 0
        _retry_at = 0.0
        print("[GlossGenerator] Model loaded successfully.")
        return True
    except Exception as e:
        # Some failures (notably Application Control DLL blocks) raise an
        # exception whose str() is empty, which made the old log unreadable.
        detail = f"{type(e).__name__}: {e!r}" if not str(e) else f"{type(e).__name__}: {e}"
        print(
            f"[GlossGenerator] Failed to load model "
            f"(attempt {_load_attempts}/{_MAX_LOAD_ATTEMPTS}): {detail}"
        )
        _model = None
        _tokenizer = None
        _model_available = False
        _load_failed = True
        _retry_at = time.monotonic() + _RETRY_COOLDOWN_S
        return False


def _context_pairs(retrieved_examples: list | None) -> list[tuple[str, str]]:
    pairs = []
    for example in retrieved_examples or []:
        if not isinstance(example, dict):
            continue
        sentence = str(example.get("sentence", "")).strip()
        glosses = str(example.get("glosses", "")).strip()
        if sentence and glosses:
            pairs.append((sentence, glosses))
    return pairs


# Possessive/pronoun variants the model may legitimately emit for a source
# word. Constrained decoding would otherwise force "YOUR" where the curated
# ISL gloss uses "YOU".
_EQUIVALENT_WORDS = {
    "YOUR": ("YOU",),
    "YOURS": ("YOU",),
    "MY": ("I", "ME"),
    "MINE": ("I", "ME"),
    "HIS": ("HE", "HIM"),
    "HER": ("SHE", "HER"),
    "HERS": ("SHE", "HER"),
    "THEIR": ("THEY", "THEM"),
    "THEIRS": ("THEY", "THEM"),
    "OUR": ("WE", "US"),
    "OURS": ("WE", "US"),
    "ITS": ("IT",),
}


def _grounded_words(english_sentence: str) -> list[str]:
    """Words a generated gloss may use: source words + canonical ISL signs.

    The small checkpoint sometimes invents a word that was never spoken
    ("hello how are you" -> "HAPPY HOW YOU"). Constrained decoding masks the
    vocabulary to this grounded set, so the model still generates token by
    token with retrieved context but cannot introduce an unspoken concept.
    """
    words: list[str] = []
    for token in str(english_sentence).upper().split():
        clean = token.strip(".,!?;:'\"")
        if clean:
            words.append(clean)

    try:
        from isl_grammar import canonicalize

        canonical, _dropped = canonicalize(list(words))
        for token in canonical:
            words.extend(str(token).upper().split())
    except Exception:
        pass

    for word in list(words):
        words.extend(_EQUIVALENT_WORDS.get(word, ()))

    seen = set()
    grounded = []
    for word in words:
        if word and word not in seen:
            seen.add(word)
            grounded.append(word)
    return grounded


class _TrieNode:
    __slots__ = ("children", "end")

    def __init__(self) -> None:
        self.children: dict[int, "_TrieNode"] = {}
        self.end = False


def _build_allowed_trie(words: list[str], tokenizer) -> _TrieNode:
    root = _TrieNode()
    for word in words:
        try:
            ids = tokenizer.encode(word, add_special_tokens=False)
        except Exception:
            continue
        if not ids:
            continue
        node = root
        for token_id in ids:
            node = node.children.setdefault(int(token_id), _TrieNode())
        node.end = True
    return root


def _first_token_words(words: list[str], tokenizer) -> dict[int, set[str]]:
    """Map a word-start token to the grounded words that begin with it."""
    mapping: dict[int, set[str]] = {}
    for word in words:
        try:
            ids = tokenizer.encode(word, add_special_tokens=False)
        except Exception:
            continue
        if ids:
            mapping.setdefault(int(ids[0]), set()).add(word.upper())
    return mapping


# Mirrors main._FUNCTION_WORDS closely enough to decide which source words a
# gloss must cover before it may stop. Kept local so this module stays
# importable without main.py (and therefore without the database stack).
_STOPWORDS = frozenset(
    """
    a an the is am are was were be been being do does did done
    will would shall should can could may might must
    have has had to of for and or but so that this these those
    there here it its i me my mine you your yours he him his
    she her hers we us our ours they them their theirs
    in on at by with from into onto about over under again
    very just also too then than as if because while
    """.split()
)


def _canonical_words(text: str) -> list[str]:
    words = [
        token.strip(".,!?;:'\"").upper()
        for token in str(text).split()
        if token.strip(".,!?;:'\"")
    ]
    try:
        from isl_grammar import canonicalize

        canonical, _dropped = canonicalize(words)
        words = [part.upper() for token in canonical for part in str(token).split()]
    except Exception:
        pass
    return words


def _required_content_words(english_sentence: str) -> list[str]:
    """Content signs the gloss must contain before it is allowed to stop."""
    required = [
        word for word in _canonical_words(english_sentence)
        if word.lower() not in _STOPWORDS
    ]
    return list(dict.fromkeys(required))


def _grounded_prefix_fn(
    trie: _TrieNode,
    start_token_id: int,
    eos_token_id: int,
    tokenizer,
    required: list[str],
    first_token_words: dict[int, set[str]],
):
    """Prefix-constrained decoding over a word trie.

    The model may only emit tokens that continue a grounded word, may not
    repeat a word it has already produced, and may only stop once the source's
    required content signs are present (or the output is already long).
    """

    def prefix_allowed_tokens_fn(batch_id, input_ids):
        generated = input_ids.tolist()
        if generated and generated[0] == start_token_id:
            generated = generated[1:]

        # Walk the trie, resetting to the root at a word boundary so the
        # model can start another grounded word after finishing one.
        node = trie
        for token_id in generated:
            token_id = int(token_id)
            if token_id in node.children:
                node = node.children[token_id]
            elif node.end and token_id in trie.children:
                node = trie.children[token_id]
            else:
                return [eos_token_id]

        allowed = list(node.children.keys())
        if node.end:
            text = tokenizer.decode(generated, skip_special_tokens=True)
            words = text.upper().split()
            used = set(words) if words else set()

            # Start a new word only if it has not been signed already.
            for token_id, candidates in first_token_words.items():
                if any(word not in used for word in candidates):
                    allowed.append(token_id)

            covered = True
            if required:
                present = set(_canonical_words(text))
                covered = all(word in present for word in required)
            if covered or len(generated) >= 24:
                allowed.append(eos_token_id)

        if not allowed:
            allowed = list(trie.children.keys()) or [eos_token_id]
        return list(dict.fromkeys(allowed))

    return prefix_allowed_tokens_fn



def build_prompt(
    english_sentence: str,
    retrieved_examples: list | None = None,
    use_rag: bool = True,
) -> str:
    """Build the generator input for the live checkpoint.

    context_v1, RAG on:
        Retrieved examples:
        English: <sentence>
        ISL: <glosses>
        Target English: <query>
        Generate ISL gloss:

    context_v1, RAG off:
        Target English: <query>
        Generate ISL gloss:

    legacy (old checkpoint), RAG on keeps the historical few-shot block; the
    live pipeline never passes examples to the legacy checkpoint.
    """
    if supports_context_prompt():
        lines = []
        pairs = (
            _context_pairs(retrieved_examples)[:MAX_CONTEXT_EXAMPLES]
            if use_rag else []
        )
        if pairs:
            lines.append("Retrieved examples:")
            for sentence, glosses in pairs:
                lines.append(f"English: {sentence}")
                lines.append(f"ISL: {glosses}")
        lines.append(f"Target English: {english_sentence}")
        lines.append("Generate ISL gloss:")
        return "\n".join(lines)

    query_line = f"{TRAINING_PREFIX}{english_sentence}"
    if not use_rag or not retrieved_examples:
        return query_line

    lines = ["Examples:"]
    for sentence, glosses in _context_pairs(retrieved_examples)[:MAX_CONTEXT_EXAMPLES]:
        lines.append(f"EN: {sentence} -> ISL: {glosses}")
    lines.append(query_line)
    return "\n".join(lines)


def generate_gloss(
    english_sentence: str,
    retrieved_examples: list | None = None,
    use_rag: bool = True,
    max_length: int | None = None,
) -> str | None:
    """Generate an ISL gloss string for one English sentence.

    Returns None when the model is unavailable or inference fails, so the
    pipeline can fall back without crashing.
    """
    if not load_model():
        return None

    try:
        import torch

        input_text = build_prompt(
            english_sentence,
            retrieved_examples=retrieved_examples,
            use_rag=use_rag,
        )

        # RAG prompts are longer; keep the query line from being truncated.
        if max_length is None:
            max_length = 256 if (use_rag and retrieved_examples) else 128

        inputs = _tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        )

        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Constrain decoding to source-grounded words + canonical ISL signs.
        # This is still real generation (the model chooses order and form),
        # but it cannot invent an unspoken concept such as HAPPY for "hello".
        generate_kwargs = {}
        grounded = _grounded_words(english_sentence)
        if grounded:
            trie = _build_allowed_trie(grounded, _tokenizer)
            if trie.children:
                start_id = getattr(_model.config, "decoder_start_token_id", None)
                if start_id is None:
                    start_id = _tokenizer.pad_token_id or 0
                eos_id = getattr(_model.config, "eos_token_id", None)
                if eos_id is None:
                    eos_id = _tokenizer.eos_token_id
                if eos_id is not None:
                    generate_kwargs["prefix_allowed_tokens_fn"] = _grounded_prefix_fn(
                        trie,
                        int(start_id),
                        int(eos_id),
                        _tokenizer,
                        _required_content_words(english_sentence),
                        _first_token_words(grounded, _tokenizer),
                    )

        with torch.no_grad():
            outputs = _model.generate(
                **inputs,
                max_length=64,
                num_beams=4,
                early_stopping=True,
                **generate_kwargs,
            )

        gloss = _tokenizer.decode(outputs[0], skip_special_tokens=True)
        return gloss.strip()
    except Exception as e:
        print(f"[GlossGenerator] Inference error: {e}")
        return None
