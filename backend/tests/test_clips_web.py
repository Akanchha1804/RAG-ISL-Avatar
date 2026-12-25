"""The H.264 reference-clip cache route.

The CISLR source clips are MPEG-4 Part 2, which browsers cannot decode, so
`/clips_web` transcodes them on demand. These tests cover the parts that do
not need a video encoder or the 10 GB dataset: path handling and the refusal
cases. The transcode itself is exercised against a real clip in the manual
verification step.
"""


def test_clips_web_rejects_path_traversal(client):
    # Encoded traversal must not escape the clips directory.
    for bad in ["..%2F..%2Fmain.py", "..%5C..%5Cmain.py"]:
        r = client.get(f"/clips_web/{bad}")
        assert r.status_code in (404, 400), bad


def test_clips_web_rejects_non_mp4(client):
    r = client.get("/clips_web/main.py")
    assert r.status_code == 404


def test_clips_web_missing_clip_is_404(client):
    r = client.get("/clips_web/definitely-not-a-real-clip.mp4")
    assert r.status_code == 404


def test_clips_web_route_is_registered(client):
    from main import app

    paths = {route.path for route in app.routes}
    assert "/clips_web/{filename}" in paths
    assert "/sentence_clips/{sentence}/{filename}" in paths


def test_sentence_clip_route_serves_mp4_and_rejects_traversal(client, tmp_path, monkeypatch):
    import main

    sentence_dir = tmp_path / "do not worry"
    sentence_dir.mkdir()
    clip = sentence_dir / "MVI_6633.MP4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    monkeypatch.setattr(main, "ISL_SENTENCE_VIDEOS_DIR", tmp_path)

    ok = client.get("/sentence_clips/do%20not%20worry/MVI_6633.MP4")
    assert ok.status_code == 200
    assert ok.content == clip.read_bytes()
    assert ok.headers["content-type"].startswith("video/mp4")

    for bad in [
        "/sentence_clips/..%2Fsecret/MVI_6633.MP4",
        "/sentence_clips/do%20not%20worry/..%2Fsecret.mp4",
        "/sentence_clips/do%20not%20worry/notes.txt",
    ]:
        r = client.get(bad)
        assert r.status_code == 404, bad


def test_sentence_source_uses_baked_landmark_video_name(tmp_path, monkeypatch):
    import json

    import main

    sentence = "do not worry"
    folder = tmp_path / "videos" / sentence
    folder.mkdir(parents=True)
    (folder / "MVI_6633.MP4").write_bytes(b"mp4")
    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()
    (pose_dir / "do_not_worry_landmarks.json").write_text(
        json.dumps({"video_name": "MVI_6633.MP4"}), encoding="utf-8"
    )
    monkeypatch.setattr(main, "ISL_SENTENCE_VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(main, "POSE_LANDMARKS_DIR", pose_dir)
    monkeypatch.setattr(main, "LANDMARKS_DIR", tmp_path / "none")
    monkeypatch.setattr(
        main,
        "load_mapping",
        lambda: {
            sentence: {
                "landmark_file": "do_not_worry_landmarks.json",
                # Stale mapping entry that no longer exists on disk.
                "video_used": "do not worry (2).mp4",
            }
        },
    )

    assert main.sentence_source_video(sentence, "do_not_worry_landmarks.json") == (
        sentence,
        "MVI_6633.MP4",
    )
    assert main.sentence_source_video("../escape", "do_not_worry_landmarks.json") is None
    assert main.sentence_source_video(sentence, "") is None


def test_fidelity_report_is_served(client):
    """The UI shows the measurement, so the endpoint must expose it."""
    import pathlib

    report = pathlib.Path(__file__).resolve().parents[1] / "eval" / "avatar_vs_signer.json"
    r = client.get("/api/fidelity")
    if not report.exists():
        assert r.status_code == 404
        return
    assert r.status_code == 200
    data = r.json()
    assert data["glosses_analyzed"] > 0
    assert 0 < data["overall_mae_deg"] < 90
    assert data["per_gloss"], "per-gloss numbers drive the UI badges"
    assert "matched_mean_r" in data["control"]
