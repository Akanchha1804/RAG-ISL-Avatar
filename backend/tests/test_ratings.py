"""Human rating capture (Slide 13, stage 7: "BLEU + ratings").

The DB write itself is exercised against the live Postgres in verification.
These tests pin the input contract and the failure behaviour: a rating must be
1-5, and a dead database must not take the API down.
"""

import pytest
from pydantic import ValidationError

from schemas import RatingInput


def test_rating_input_accepts_a_full_payload():
    payload = RatingInput(
        text="i need water",
        glosses="WATER I",
        method="t5_context",
        use_rag=True,
        rating=4,
    )
    assert payload.rating == 4


@pytest.mark.parametrize("rating", [0, 6, -1])
def test_rating_input_rejects_out_of_range_scores(rating):
    with pytest.raises(ValidationError):
        RatingInput(text="hello", glosses="HELLO", rating=rating)


def test_rating_input_rejects_empty_glosses():
    with pytest.raises(ValidationError):
        RatingInput(text="hello", glosses="", rating=3)


def test_rating_post_reports_unavailable_store(client):
    response = client.post(
        "/api/ratings",
        json={"text": "hello", "glosses": "HELLO", "rating": 4},
    )
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_rating_summary_degrades_when_db_is_down(client):
    response = client.get("/api/ratings/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 0
    assert body["mean"] is None
    assert "error" in body or "note" in body
