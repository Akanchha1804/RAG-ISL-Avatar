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
    paths = client.get("/openapi.json").json()["paths"]
    assert "/clips_web/{filename}" in paths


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
