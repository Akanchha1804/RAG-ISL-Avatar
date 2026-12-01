# Architecture Overview

This document summarizes the **current repository implementation**. It distinguishes the deployed request pipeline from offline data preparation and calls out the renderer boundary: the backend can resolve and serve landmark resources, but the README notes that the web and Unity retargeters were removed in the animation reset, so this build does not animate the avatar on screen.

## Runtime architecture

```mermaid
flowchart LR
    User[User: English or Hindi text; optional English/Hindi speech] --> Web[React + Vite frontend]
    Web -->|REST or stage-streaming WebSocket| API[FastAPI backend<br/>backend/main.py]

    API -->|audio input| STT[faster-whisper STT<br/>backend/stt.py]
    STT --> Transcript[Transcript]
    API -->|text input| Transcript
    Transcript --> HI{Hindi in Devanagari?}
    HI -->|yes| MT[OPUS-MT hi→en<br/>backend/mt.py]
    HI -->|no / English| English[English text]
    MT --> English

    English --> Retrieve[Sentence retrieval<br/>all-MiniLM-L6-v2 + FAISS<br/>backend/rag.py]
    Retrieve --> Decision{Exact corpus entry<br/>or similarity ≥ 0.75?}
    English --> Decision
    Decision -->|yes| Curated[Reuse curated sentence glosses]
    Decision -->|no| T5[Fine-tuned Flan-T5 gloss generation<br/>backend/gloss_generator.py]
    T5 -->|unavailable or invalid output| Fallback[Word-by-word gloss fallback]
    Curated --> Canon[Canonicalize ISL gloss sequence<br/>backend/isl_grammar.py]
    T5 --> Canon
    Fallback --> Canon

    Canon --> Resolve[Resolve sentence landmarks or per-gloss playlist<br/>backend/retrieval.py + animation_resolver.py]
    Resolve --> Result[Pipeline result: glosses, coverage, resource URLs]
    Result -->|REST response or streamed WS stages| Web
    Result -->|landmark update metadata| Unity[Optional Unity WebSocket client]

    Web -->|HTTP GET| Assets[FastAPI static resources<br/>landmarks, reference clips, VRM model]
    Unity -->|HTTP GET landmark data| Assets
    Assets -.->|resources are available; renderer is not included in this build| Render[Avatar retargeting / playback]

    API -.->|best-effort translation history| DB[(PostgreSQL)]

    classDef optional stroke-dasharray: 5 5;
    class Unity,Render,DB optional;
```

### Request flow

1. The frontend (`frontend/src/App.jsx`) submits text or speech through `/api/pipeline/ws`; REST endpoints are available as fallbacks. The socket streams transcription, retrieval, generation, and animation-resolution status.
2. Audio is transcribed by faster-whisper. Devanagari Hindi is translated to English with OPUS-MT before the English gloss pipeline; English passes through unchanged. Unsupported scripts are reported rather than silently treated as English.
3. Retrieval uses `all-MiniLM-L6-v2` embeddings and a FAISS index over curated sentence mappings. An exact sentence or a match meeting the 0.75 similarity threshold uses curated glosses. Otherwise, the fine-tuned Flan-T5 is tried; invalid/unavailable generation falls back to word-by-word glossing. Glosses are canonicalized before asset lookup.
4. `backend/retrieval.py` selects sentence-level landmark data for a curated sentence hit, or resolves a composed per-gloss playlist for other inputs. Missing or unsupported signs are returned in the result rather than silently substituted.
5. The backend returns glosses, match/coverage metadata, and resource URLs to the frontend. `/landmarks`, `/clips`, and `/avatar/model.vrm` serve available files. The API also supports a Unity WebSocket protocol that sends resource references; landmark payloads are fetched separately over HTTP.

> **Playback status:** Landmark extraction, resolution, resource serving, and the Unity notification protocol are present. The README documents that the web and Unity retargeters were removed in the animation reset; consequently, a functioning avatar playback renderer is not part of this build. Composed gloss-by-gloss playback is experimental and should not be read as fluent ISL translation.

## Offline data preparation

```mermaid
flowchart LR
    Corpus[ISL-CSLTR videos + sentence/gloss data] --> MP[ISL_MediaPipe/batch_process.py<br/>MediaPipe hand-landmark extraction]
    MP --> Clean[Landmark cleanup and mapping validation]
    Clean --> SentenceData[output_landmarks/*.json<br/>sentence_mapping.json]
    CISLR[CISLR vocabulary and sign footage] --> GlossData[Gloss vocabulary / reference clips]
    SentenceData --> Runtime[Backend resource lookup]
    GlossData --> Runtime

    Training[Gloss training data] --> Notebook[notebooks/finetune_t5.py<br/>offline fine-tuning]
    Notebook --> Weights[Optional Flan-T5 weights<br/>backend/models/isl_gloss_t5/]
    Weights --> Runtime
```

`ISL_MediaPipe/batch_process.py` extracts sentence-level hand landmarks and writes the mapping consumed by the backend. The Docker Compose configuration mounts the landmark directory and mapping read-only. The large CISLR reference-video dataset and fine-tuned Flan-T5 weights are not checked in; without model weights, the API can still use retrieval and the word-by-word fallback.

## Deployment shape

In the Docker Compose setup, nginx serves the built React frontend and proxies `/api/`, `/landmarks/`, `/clips/`, and `/avatar/` to the FastAPI backend. PostgreSQL stores translation history when available; the service is designed to degrade gracefully if the database is unavailable. The backend and frontend can also be run separately for local development.
