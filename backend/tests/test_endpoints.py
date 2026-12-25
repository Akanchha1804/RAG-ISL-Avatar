"""Endpoints: /api/translate schema, /api/animate, /api/health, validation."""


def test_translate_exact_lookup_schema(client, rag_module):
    resp = client.post(
        "/api/translate",
        json={"text": "hello how are you", "use_rag": True, "top_k": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_text"] == "hello how are you"
    # M4: curated tokens pass through canonical ISL order.
    assert body["glosses"] == "NAMASTE ARE_YOU HOW"
    assert body["gloss_sequence"] == ["NAMASTE", "ARE_YOU", "HOW"]
    assert body["method"] == "direct_lookup"
    assert body["similarity"] == 1.0
    assert body["landmark_file"] == "hello_landmarks.json"
    assert body["landmark_url"] == "/landmarks/hello_landmarks.json"
    assert body["use_rag"] is True
    assert body["top_k"] == 5
    assert isinstance(body["retrieved_examples"], list)
    assert isinstance(body["animation"], dict)
    assert body["animation"]["clip_playlist"]


def test_translate_rag_disabled_skips_retrieval(client, rag_module):
    resp = client.post(
        "/api/translate",
        json={"text": "hello how are you", "use_rag": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert rag_module.calls == []
    assert body["retrieved_examples"] == []
    assert body["use_rag"] is False
    # exact dictionary hit still works without RAG
    assert body["method"] == "direct_lookup"


def test_translate_retrieves_when_rag_enabled(client, rag_module):
    resp = client.post(
        "/api/translate",
        json={"text": "hello how are you", "use_rag": True, "top_k": 3},
    )
    assert resp.status_code == 200
    assert rag_module.calls == [{"query": "hello how are you", "top_k": 3}]
    assert len(resp.json()["retrieved_examples"]) <= 3


def test_translate_top_k_bounds(client):
    assert (
        client.post("/api/translate", json={"text": "hi", "top_k": 0}).status_code
        == 422
    )
    assert (
        client.post("/api/translate", json={"text": "hi", "top_k": 21}).status_code
        == 422
    )


def test_translate_empty_text_rejected(client):
    resp = client.post("/api/translate", json={"text": "   "})
    assert resp.status_code == 400


def test_animate_resolves_known_and_reports_unknown(client):
    resp = client.post(
        "/api/animate",
        json={"gloss_sequence": ["HI", "NOPE", "ARE_YOU"]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["resolved_tokens"] == ["HI", "ARE_YOU"]
    assert body["unresolved_tokens"] == ["NOPE"]
    assert len(body["clip_playlist"]) == 2
    assert body["clip_playlist"][0]["clip_id"] == "uid-hi"
    assert body["clip_playlist"][1]["landmark_file"] == "hello_landmarks.json"


def test_animate_empty_sequence_never_crashes(client):
    resp = client.post("/api/animate", json={"gloss_sequence": []})
    assert resp.status_code == 200
    assert resp.json()["clip_playlist"] == []


def test_coverage_endpoint_reports_served_bakes(client):
    """The deployed backend must expose the clips it can actually serve."""
    resp = client.get("/api/coverage")
    assert resp.status_code == 200
    body = resp.json()
    assert body["sentences"] == 3
    assert body["unique_glosses"] >= 1
    assert body["bake_files"] >= 1
    assert isinstance(body["missing_glosses"], list)
    assert "animations_dir" in body


def test_health_endpoint_rich(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] in ("connected", "disconnected")
    assert body["database_error"] or body["database"] == "connected"
    assert body["sentence_mappings"] == 3
    assert body["landmark_files"] >= 1
    assert body["landmarks_mounted"] is True
    assert "animations_mounted" in body
    # Absolute deployment paths must not be disclosed by a public diagnostic.
    assert "paths" not in body
    assert "faiss_index" in body
    # T5 weights are not in the repo
    assert body["t5_model"] in ("loaded", "not loaded")


def test_landmark_static_mount(client):
    resp = client.get("/landmarks/hello_landmarks.json")
    assert resp.status_code == 200
    assert "frames" in resp.json()


def test_avatar_model_serves_project_vrm(client, monkeypatch):
    import main

    # Tests run with DATA_DIR pointed at fixtures, so point the route at
    # the real project model for this test.
    real = main.BACKEND_DIR.parent / "ISL-3D Avatar" / "Assets" / "model_isl.vrm"
    monkeypatch.setattr(main, "VRM_MODEL_PATH", real)
    resp = client.get("/avatar/model.vrm")
    assert resp.status_code == 200
    assert int(resp.headers["content-length"]) > 1_000_000
    assert resp.content[:4] == b"glTF"


def test_avatar_model_missing_returns_404(client, monkeypatch, tmp_path):
    import main

    monkeypatch.setattr(main, "VRM_MODEL_PATH", tmp_path / "nope.vrm")
    assert client.get("/avatar/model.vrm").status_code == 404


def test_ready_reports_dependency_checks(client):
    resp = client.get("/api/ready")
    assert resp.status_code in (200, 503)
    body = resp.json()
    assert body["status"] in ("ready", "not_ready")
    assert set(body["checks"]) == {
        "database",
        "sentence_mapping",
        "landmarks",
        "animations",
        "vrm_model",
        "t5_model",
    }
    # The test DATABASE_URL points at a closed port, so readiness must fail
    # rather than reporting a healthy service with no persistence.
    assert body["checks"]["database"] is False
    assert resp.status_code == 503
