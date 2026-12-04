"""Session persistence (Slide 15: Postgres stores sessions).

The table itself is exercised through the live database in verification; these
tests pin the input coercion, the non-fatal background path, and the degraded
read endpoint, which are the parts that must never take a request down.
"""

import uuid

import pytest
from pydantic import ValidationError

from crud import coerce_session_id, log_translation_background


def test_coerce_session_id_accepts_uuid_objects_and_strings():
    value = uuid.uuid4()
    assert coerce_session_id(value) == value
    assert coerce_session_id(str(value)) == value


@pytest.mark.parametrize("bad", [None, "", "not-a-uuid", 123, object()])
def test_coerce_session_id_rejects_unusable_values(bad):
    assert coerce_session_id(bad) is None


def test_background_log_with_bad_session_id_never_raises():
    # conftest points DATABASE_URL at 127.0.0.1:1; the write must be swallowed
    # whether the id is valid or not.
    import asyncio

    result = asyncio.run(
        log_translation_background(input_text="hello", session_id="nope")
    )
    assert result is None


def test_text_input_accepts_a_session_id():
    from schemas import TextInput

    payload = TextInput(text="hello", session_id="4b1f0f0e-1c2d-4e3f-8a9b-0c1d2e3f4a5b")
    assert payload.session_id == "4b1f0f0e-1c2d-4e3f-8a9b-0c1d2e3f4a5b"


def test_text_input_rejects_an_overlong_session_id():
    from schemas import TextInput

    with pytest.raises(ValidationError):
        TextInput(text="hello", session_id="x" * 65)


def test_sessions_endpoint_degrades_when_db_is_down(client):
    response = client.get("/api/sessions")
    assert response.status_code == 200
    body = response.json()
    assert body["sessions"] == []
    assert body["total"] == 0
    assert "error" in body or "note" in body
