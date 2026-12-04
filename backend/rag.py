"""
RAG Retrieval Module.
Uses sentence-transformers + FAISS to find similar ISL training examples.

Similarity values follow similarity.distance_to_similarity():
    similarity = 1 / (1 + L2_distance), range (0, 1].
Exact string match has distance 0 and therefore similarity 1.0.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import faiss

from paths import get_paths
from similarity import distance_to_similarity, EXTRACTIVE_MATCH_THRESHOLD

# =====================================================
# PATHS
# =====================================================

_paths = get_paths()
MAPPING_FILE = _paths.mapping_file
INDEX_DIR = _paths.index_dir
INDEX_FILE = INDEX_DIR / "faiss.index"
METADATA_FILE = INDEX_DIR / "metadata.json"
# Leakage control: the index may only contain the train split. The manifest
# lives next to the backend (not DATA_DIR) so the Docker image carries it.
SPLITS_FILE = Path(__file__).resolve().parent / "data" / "splits.json"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# GLOBALS
# =====================================================

_model = None
_index = None
_metadata = None
_sentences = None          # every corpus key (lookup metadata)
_index_sentences = None    # train split only (what FAISS contains)
_splits = None
_encoder_kind = None
_retrieval_warned = False


class _TransformersEncoder:
    """MiniLM text encoder without the sentence-transformers package.

    Newer sentence-transformers imports datasets -> pyarrow at module load.
    On this machine Windows Application Control blocks pyarrow's _dataset.dll,
    so `from sentence_transformers import SentenceTransformer` raises
    ImportError and RAG ON used to fail with HTTP 500. This encoder loads the
    exact same all-MiniLM-L6-v2 weights through transformers and reproduces
    sentence-transformers' mean pooling + L2 normalisation, so the persisted
    FAISS vectors stay compatible.
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self._model = AutoModel.from_pretrained(self.MODEL_NAME)
        self._model.eval()

    def encode(self, sentences, show_progress_bar: bool = False, batch_size: int = 32):
        import torch

        if isinstance(sentences, str):
            sentences = [sentences]

        vectors = []
        with torch.no_grad():
            for start in range(0, len(sentences), batch_size):
                batch = list(sentences[start:start + batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                hidden = self._model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy())
        return np.vstack(vectors)



def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def load_splits() -> dict:
    """Load the split manifest, or {} when none exists (dev fallback)."""
    global _splits
    if _splits is None:
        if not SPLITS_FILE.exists():
            print(f"WARNING: split manifest not found: {SPLITS_FILE}")
            _splits = {}
        else:
            try:
                with open(SPLITS_FILE, "r", encoding="utf-8") as f:
                    _splits = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                print(f"WARNING: unreadable split manifest ({e}); using all sentences")
                _splits = {}
    return _splits


def splits_digest() -> str | None:
    """Content hash recorded in index metadata, so a stale index is visible."""
    try:
        return hashlib.sha256(SPLITS_FILE.read_bytes()).hexdigest()
    except OSError:
        return None


def load_index_sentences() -> list:
    """Sentences that belong in FAISS: the train split, never test/val."""
    global _index_sentences
    if _index_sentences is None:
        sentences = load_mapping()
        manifest = load_splits()
        entries = manifest.get("sentences") if isinstance(manifest, dict) else None
        if not entries:
            print("WARNING: no split manifest; indexing all sentences (dev fallback)")
            _index_sentences = list(sentences)
        else:
            _index_sentences = [
                s for s in sentences
                if (entries.get(_norm(s)) or {}).get("split") == "train"
            ]
            if not _index_sentences:
                print("WARNING: train split resolved empty; indexing all sentences")
                _index_sentences = list(sentences)
    return _index_sentences


def reset_cache() -> None:
    """Test hook: forget mapping/splits/index caches."""
    global _index, _metadata, _sentences, _index_sentences, _splits
    global _retrieval_warned, _encoder_probe
    _index = None
    _metadata = None
    _sentences = None
    _index_sentences = None
    _splits = None
    _retrieval_warned = False
    _encoder_probe = None


_encoder_probe = None


def configured_encoder() -> str:
    """Which text encoder the next RAG call will use, without loading weights.

    sentence-transformers is preferred. On this machine its optional
    `datasets` dependency cannot import because Windows Application Control
    blocks pyarrow's ``_dataset`` extension, so the exact same MiniLM weights
    are loaded through transformers instead. The probe imports the package
    but loads no model, so /api/health stays cheap and reports the truth
    rather than the preference.
    """
    global _encoder_probe
    if _encoder_kind:
        return _encoder_kind
    if _encoder_probe is None:
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401

            _encoder_probe = "sentence-transformers"
        except (ImportError, OSError):
            _encoder_probe = "transformers"
    return _encoder_probe


def encoder_model() -> str:
    return _TransformersEncoder.MODEL_NAME.split("/")[-1]


def get_model():
    global _model, _encoder_kind
    if _model is None:
        # Imported here, not at module scope: sentence-transformers pulls in
        # datasets/pandas, so keeping it lazy lets the lookup logic (splits,
        # metadata, threshold handling) be imported and tested without the
        # model stack. The text encoder is only needed once a query runs.
        try:
            from sentence_transformers import SentenceTransformer
        except (ImportError, OSError) as e:
            # Windows Application Control (SAC) can block torch_python.dll or
            # pyarrow's _dataset.dll. ImportError was not caught before, so a
            # blocked DLL turned every RAG request into HTTP 500. Fall back to
            # the same MiniLM weights via transformers.
            print(f"[RAG] sentence-transformers unavailable ({type(e).__name__}: {e})")
            print("[RAG] Falling back to transformers MiniLM encoder.")
            _model = _TransformersEncoder()
            _encoder_kind = "transformers"
            print("[RAG] Model loaded (transformers fallback).")
            return _model

        print("Loading sentence-transformers model...")
        try:
            _model = SentenceTransformer("all-MiniLM-L6-v2")
            _encoder_kind = "sentence-transformers"
            print("Model loaded.")
        except Exception as e:
            # A failure after the import (SAC on a torch DLL during weight
            # load, missing cache) should not take retrieval down either.
            print(f"[RAG] sentence-transformers load failed ({type(e).__name__}: {e})")
            print("[RAG] Falling back to transformers MiniLM encoder.")
            _model = _TransformersEncoder()
            _encoder_kind = "transformers"
            print("[RAG] Model loaded (transformers fallback).")
    return _model


def load_mapping():
    global _sentences, _metadata
    if _sentences is None:
        if not MAPPING_FILE.exists():
            print(f"WARNING: Mapping file not found: {MAPPING_FILE}")
            _sentences = []
            _metadata = {}
            return

        with open(MAPPING_FILE, "r", encoding="utf-8") as f:
            _metadata = json.load(f)

        _sentences = list(_metadata.keys())
        print(f"Loaded {len(_sentences)} sentences from mapping.")
    return _sentences


def build_index():
    global _index, _index_sentences

    sentences = load_index_sentences()
    if not sentences:
        return

    model = get_model()
    print(f"Encoding {len(sentences)} train-split sentences...")
    embeddings = model.encode(sentences, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    _index = faiss.IndexFlatL2(dimension)
    _index.add(embeddings)

    faiss.write_index(_index, str(INDEX_FILE))

    manifest = load_splits()
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "sentences": sentences,
            "dimension": dimension,
            "count": len(sentences),
            "split": "train" if manifest.get("sentences") else "all",
            "splits_sha256": splits_digest(),
            "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, f, indent=2)

    print(f"FAISS index built: {len(sentences)} vectors, dim={dimension}")


def load_index():
    global _index

    if _index is not None:
        return

    sentences = load_index_sentences()

    if INDEX_FILE.exists():
        print("Loading existing FAISS index...")
        index = faiss.read_index(str(INDEX_FILE))

        # The vectors are positional: vector i must be sentences[i]. If the
        # mapping or the split manifest changed since the index was written,
        # reusing it would serve stale/mismatched sentences or test leakage,
        # so rebuild instead.
        if index.ntotal == len(sentences) and _index_matches_mapping(sentences):
            _index = index
            print(f"Index loaded: {_index.ntotal} vectors.")
            return

        print(
            f"Index out of date (index={index.ntotal} vectors, "
            f"expected={len(sentences)} train sentences) - rebuilding..."
        )
        _index = None

    build_index()


def _index_matches_mapping(sentences: list) -> bool:
    """True when the persisted index metadata matches sentences + split."""
    if not METADATA_FILE.exists():
        return False
    try:
        with open(METADATA_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("sentences") != sentences:
        return False
    manifest = load_splits()
    expected_split = "train" if manifest.get("sentences") else "all"
    if meta.get("split") != expected_split:
        return False
    return meta.get("splits_sha256") == splits_digest()


def search(query: str, top_k: int = 5) -> list:
    """Retrieve the top_k most similar corpus sentences for a query.

    Returns a list of dicts ordered by descending similarity:
        {sentence, glosses, landmark_file, similarity, distance}
    similarity = 1 / (1 + L2_distance)  (see similarity.py).

    Never raises: when the encoder or index is unavailable it returns [] so
    the caller can degrade to generation/word-by-word instead of HTTP 500.
    """
    global _retrieval_warned

    try:
        load_index()
    except Exception as e:
        if not _retrieval_warned:
            print(f"[RAG] Index unavailable: {type(e).__name__}: {e}")
            _retrieval_warned = True
        return []

    if _index is None or _index.ntotal == 0:
        return []

    try:
        model = get_model()
        query_embedding = model.encode([query])
    except Exception as e:
        if not _retrieval_warned:
            print(f"[RAG] Retrieval unavailable: {type(e).__name__}: {e}")
            _retrieval_warned = True
        return []

    query_embedding = np.array(query_embedding, dtype="float32")

    distances, indices = _index.search(query_embedding, top_k)

    results = []
    sentences = load_index_sentences()

    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(sentences):
            continue

        sentence = sentences[idx]
        entry = _metadata.get(sentence, {})

        results.append({
            "sentence": sentence,
            "glosses": entry.get("glosses", ""),
            "landmark_file": entry.get("landmark_file", ""),
            "similarity": round(distance_to_similarity(float(dist)), 4),
            "distance": round(float(dist), 4)
        })

    return results


def get_closest_match(query: str, threshold: float = EXTRACTIVE_MATCH_THRESHOLD) -> dict | None:
    results = search(query, top_k=1)
    if results and results[0]["similarity"] >= threshold:
        return results[0]
    return None
