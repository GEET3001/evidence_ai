"""The HTTP surface.

The pipeline is stubbed out throughout: these tests are about status codes,
persistence wiring and response headers, none of which need a 1.6GB model to
exercise. Loading one would also make the suite too slow to run on every edit,
which is the fastest way to end up with tests nobody runs.
"""

from __future__ import annotations

from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from app import storage as storage_module
from app.main import app
from app.pipeline import service as service_module
from app.storage import VerificationStore
from tests.conftest import make_paper, make_response


class FakeStanceClassifier:
    source = "facebook/bart-large-mnli"
    device = "cpu"


class FakeRetrieval:
    def __init__(self):
        self.passages = [object()] * 446
        self.papers_by_id = {f"p{i}": make_paper(f"p{i}") for i in range(183)}


class FakePipelineService:
    """Returns a canned verdict without loading anything."""

    def __init__(self, response=None):
        self.retrieval = FakeRetrieval()
        self.stance_classifier = FakeStanceClassifier()
        self._response = response or make_response()
        self.calls: list[str] = []

    def verify(self, claim: str):
        self.calls.append(claim)
        return self._response


@pytest.fixture
def service(monkeypatch) -> FakePipelineService:
    fake = FakePipelineService()
    monkeypatch.setattr(service_module, "_service", fake)
    return fake


@pytest.fixture
def store(monkeypatch, tmp_path) -> VerificationStore:
    real = VerificationStore(db_path=tmp_path / "verifications.db")
    monkeypatch.setattr(storage_module, "_store", real)
    return real


@pytest.fixture
def client(service, store) -> TestClient:
    # No `with`: the lifespan handler loads real models and a real index.
    return TestClient(app)


class TestHealth:
    def test_reports_ok_when_the_pipeline_is_loaded(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["pipeline_loaded"] is True

    def test_reports_the_device_the_model_actually_landed_on(self, client):
        """Installing torch from the CPU index fails silently and costs 70x."""
        assert client.get("/health").json()["models"]["stance_model_device"] == "cpu"

    def test_reports_the_indexed_passage_count(self, client):
        assert client.get("/health").json()["models"]["passages_indexed"] == 446

    def test_reports_degraded_when_the_pipeline_is_missing(self, monkeypatch, store):
        monkeypatch.setattr(service_module, "_service", None)
        body = TestClient(app).get("/health").json()
        assert body["status"] == "degraded"
        assert body["pipeline_loaded"] is False
        assert body["models"] is None


class TestVerify:
    def test_returns_a_verdict(self, client, service):
        body = client.post("/verify", json={"claim": "Mindfulness reduces anxiety."}).json()
        assert body["verdict"] == "SUPPORTED"
        assert service.calls == ["Mindfulness reduces anxiety."]

    def test_an_empty_claim_is_rejected(self, client):
        assert client.post("/verify", json={"claim": ""}).status_code == 422

    def test_a_missing_claim_field_is_rejected(self, client):
        assert client.post("/verify", json={}).status_code == 422

    def test_the_verdict_is_persisted_for_later_retrieval(self, client, store, service):
        client.post("/verify", json={"claim": "Mindfulness reduces anxiety."})
        assert store.get(service._response.verification_id) is not None

    def test_a_storage_failure_does_not_fail_the_request(self, client, store, monkeypatch):
        """The verdict is already computed; losing the export is the smaller loss."""
        monkeypatch.setattr(store, "save", lambda response: None)
        assert client.post("/verify", json={"claim": "A claim."}).status_code == 200


class TestGetVerdict:
    def test_returns_a_previously_computed_verdict(self, client, service):
        client.post("/verify", json={"claim": "Mindfulness reduces anxiety."})
        response = client.get(f"/verify/{service._response.verification_id}")
        assert response.status_code == 200
        assert response.json()["verification_id"] == service._response.verification_id

    def test_an_unknown_id_is_404_with_an_explanation(self, client):
        response = client.get("/verify/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404
        assert "never verified" in response.json()["detail"]


class TestReport:
    @pytest.fixture
    def report(self, client, service):
        client.post("/verify", json={"claim": "Mindfulness reduces anxiety."})
        return client.get(f"/verify/{service._response.verification_id}/report")

    def test_returns_a_docx(self, report):
        assert report.status_code == 200
        assert "wordprocessingml" in report.headers["content-type"]
        assert report.content[:2] == b"PK"

    def test_sets_a_content_disposition_attachment(self, report):
        assert report.headers["content-disposition"].startswith("attachment;")

    def test_offers_both_the_ascii_and_the_rfc5987_filename(self, report):
        """Without the ASCII fallback older clients get no name at all."""
        disposition = report.headers["content-disposition"]
        assert 'filename="' in disposition
        assert "filename*=UTF-8''" in disposition

    def test_the_two_filenames_agree(self, report):
        disposition = report.headers["content-disposition"]
        ascii_name = disposition.split('filename="')[1].split('"')[0]
        encoded_name = unquote(disposition.split("filename*=UTF-8''")[1].strip())
        assert ascii_name == encoded_name

    def test_content_disposition_is_exposed_to_the_browser(self, client, service):
        """Without this the fetch cannot read the header and loses the filename."""
        client.post("/verify", json={"claim": "A claim."})
        response = client.get(
            f"/verify/{service._response.verification_id}/report",
            headers={"Origin": "http://localhost:3000"},
        )
        exposed = response.headers.get("access-control-expose-headers", "")
        assert "Content-Disposition" in exposed

    def test_an_unknown_id_is_404(self, client):
        response = client.get("/verify/00000000-0000-0000-0000-000000000000/report")
        assert response.status_code == 404

    @pytest.mark.parametrize(
        "origin",
        ["http://localhost:3000", "http://localhost:4310", "http://127.0.0.1:8080"],
    )
    def test_any_localhost_port_is_an_allowed_origin(self, client, service, origin):
        """Windows reserves TCP ranges that often include 3000.

        Pinning CORS to one port means the dev server silently starting on
        another produces a wall of CORS failures that read like a backend
        outage.
        """
        client.post("/verify", json={"claim": "A claim."})
        response = client.get(
            f"/verify/{service._response.verification_id}/report",
            headers={"Origin": origin},
        )
        assert response.headers.get("access-control-allow-origin") == origin

    def test_a_non_localhost_origin_is_not_allowed(self, client, service):
        client.post("/verify", json={"claim": "A claim."})
        response = client.get(
            f"/verify/{service._response.verification_id}/report",
            headers={"Origin": "https://evil.example.com"},
        )
        assert "access-control-allow-origin" not in response.headers

    def test_a_report_for_an_abstention_still_renders(self, client, store, service):
        """No verdict is exactly when someone wants the reasoning on paper."""
        from app.models import InsufficientReason, Verdict

        abstained = make_response(verdict=Verdict.INSUFFICIENT_EVIDENCE, evidence=[])
        abstained.insufficient_reason = InsufficientReason.NOT_COVERED_BY_CORPUS
        abstained.verification_id = "abstain-id"
        store.save(abstained)

        assert client.get("/verify/abstain-id/report").status_code == 200
