"""The verdict store: round-tripping, failure handling, and resource hygiene."""

from __future__ import annotations

import gc
import json
import sqlite3
from datetime import datetime, timezone

import pytest

from app.models import Verdict
from app.storage import StoredPayloadError, VerificationStore
from tests.conftest import make_evidence_set, make_response


@pytest.fixture
def store(tmp_path) -> VerificationStore:
    return VerificationStore(db_path=tmp_path / "verifications.db")


class TestRoundTrip:
    def test_a_saved_verdict_comes_back_identical(self, store):
        response = make_response()
        store.save(response)
        assert store.get(response.verification_id).response == response

    def test_evidence_survives_the_round_trip_in_full(self, store):
        """The report quotes passages and tiers, so nothing may be lost here."""
        response = make_response(evidence=make_evidence_set(support=3, contradict=2, neutral=1))
        store.save(response)

        recovered = store.get(response.verification_id).response
        assert len(recovered.evidence) == 6
        assert recovered.evidence[0].passage.text == response.evidence[0].passage.text
        assert recovered.evidence[0].paper.publication_tier is not None
        assert recovered.coverage == response.coverage

    def test_created_at_is_recorded_and_timezone_aware(self, store):
        response = make_response()
        store.save(response)

        created_at = store.get(response.verification_id).created_at
        assert created_at.tzinfo is not None
        assert (datetime.now(timezone.utc) - created_at).total_seconds() < 60

    def test_an_unknown_id_returns_none_rather_than_raising(self, store):
        assert store.get("no-such-id") is None

    def test_saving_the_same_id_twice_replaces_rather_than_errors(self, store):
        first = make_response(claim="First claim.")
        second = make_response(claim="Second claim.", verdict=Verdict.CONTRADICTED)
        store.save(first)
        store.save(second)
        assert store.get(first.verification_id).response.claim == "Second claim."

    def test_reopening_the_same_file_sees_earlier_verdicts(self, tmp_path):
        """The point of persisting is surviving a restart."""
        path = tmp_path / "verifications.db"
        response = make_response()
        VerificationStore(db_path=path).save(response)
        assert VerificationStore(db_path=path).get(response.verification_id) is not None


class TestFailureHandling:
    def test_a_write_failure_is_swallowed_not_raised(self, store, monkeypatch, capsys):
        """A storage failure must never turn a successful verification into a 500."""

        def explode(*args, **kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(store, "_connect", explode)
        store.save(make_response())  # must not raise
        assert "could not persist" in capsys.readouterr().err

    def test_an_unreadable_payload_raises_a_named_error(self, store):
        """Schema drift should say so, not surface a pydantic validation dump."""
        response = make_response()
        store.save(response)
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "UPDATE verifications SET payload = ? WHERE verification_id = ?",
                (json.dumps({"verification_id": "x"}), response.verification_id),
            )

        with pytest.raises(StoredPayloadError, match="schema changed"):
            store.get(response.verification_id)

    def test_malformed_json_raises_the_same_named_error(self, store):
        response = make_response()
        store.save(response)
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "UPDATE verifications SET payload = ? WHERE verification_id = ?",
                ("{not json", response.verification_id),
            )

        with pytest.raises(StoredPayloadError):
            store.get(response.verification_id)

    def test_the_directory_is_created_if_missing(self, tmp_path):
        store = VerificationStore(db_path=tmp_path / "nested" / "deeper" / "v.db")
        response = make_response()
        store.save(response)
        assert store.get(response.verification_id) is not None


class TestResourceHygiene:
    def test_no_connection_outlives_the_operation_that_opened_it(self, store, monkeypatch):
        """`with sqlite3.connect(...)` commits the transaction; it does not close.

        FastAPI runs these endpoints in a thread pool and this store opens a
        connection per operation, so a connection still open after its call
        returned is a file handle held per request.
        """
        live: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def tracking_connect(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            live.append(conn)
            return conn

        monkeypatch.setattr(sqlite3, "connect", tracking_connect)

        response = make_response()
        for _ in range(50):
            store.save(response)
            store.get(response.verification_id)

        gc.collect()
        still_open = []
        for conn in live:
            try:
                conn.execute("SELECT 1")
                still_open.append(conn)
            except sqlite3.ProgrammingError:
                pass  # already closed, which is what we want

        assert not still_open, f"{len(still_open)} of {len(live)} connections left open"
