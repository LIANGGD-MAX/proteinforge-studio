# -*- coding: utf-8 -*-
"""商业设计 SaaS 的租户隔离、配额、任务、Provider 与证据门槛测试。"""

import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient

from proteinforge import amino_acids as AA
from proteinforge import pipeline as PL
from proteinforge import providers as PR
from proteinforge.saas_api import create_app
from proteinforge.saas_service import DesignJobService
from proteinforge.saas_store import IdempotencyConflict, QuotaExceeded, SaaSStore


def structure_for(sequence):
    residues = []
    for index, code in enumerate(sequence):
        x = float(index) * 3.8
        residues.append({
            "index": index + 1,
            "resname": AA.AA_BY_CODE[code].three,
            "code": code,
            "atoms": {
                "N": [x, 0.0, 0.0],
                "CA": [x + 1.2, 0.5, 0.0],
                "C": [x + 2.5, 0.0, 0.3],
                "O": [x + 2.8, -0.8, 0.8],
            },
        })
    return {"residues": residues, "source": "fake_provider"}


class FakeDesignProvider:
    def __init__(self, sequences=None, error=None):
        self.sequences = sequences or ["ACDEFGHIKL", "MNPQRSTVWY", "GGGSTSTAAA", "DDEEKKRRAA"]
        self.error = error
        self.calls = []
        self._index = 0

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        excluded = {str(seq).upper() for seq in kwargs["exclude_sequences"]}
        out = []
        while self._index < len(self.sequences) and len(out) < kwargs["n_candidates"]:
            seq = self.sequences[self._index]
            self._index += 1
            if seq not in excluded:
                out.append({"sequence": seq, "provider_model": "fake-design-v1"})
        return out


class FakeStructureProvider:
    def __init__(self, confidence=0.9):
        self.confidence = confidence
        self.calls = []

    def predict(self, sequence):
        self.calls.append(sequence)
        return {
            "ok": True,
            "structure": structure_for(sequence),
            "method": "external:fake-fold-v1",
            "method_label": "Fake external fold model",
            "confidence": self.confidence,
            "plddt": self.confidence * 100.0,
            "elapsed": 0.01,
        }


class BlockingDesignProvider(FakeDesignProvider):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(self, **kwargs):
        self.started.set()
        if not self.release.wait(5):
            raise PR.ProviderError("test timeout")
        return super().generate(**kwargs)


class SaaSTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = SaaSStore(os.path.join(self.temp.name, "saas.db"))
        self.tenant_id, self.api_key = self.store.create_tenant(
            "Acme Biotech", monthly_candidate_quota=100, max_active_jobs=3)
        self.provider_id = self.store.create_provider(
            "Fake real models", "https://design.example.test", "https://fold.example.test",
            "fake-v1", api_key_env="FAKE_PROVIDER_KEY")

    def tearDown(self):
        self.temp.cleanup()

    def request(self, **changes):
        payload = {
            "title": "enzyme candidate search",
            "objective": "Design stable benign enzyme candidates for research",
            "provider_id": self.provider_id,
            "batch_size": 2,
            "max_rounds": 2,
            "target_total": 0.0,
            "target_commercial": 0.0,
            "min_model_confidence": 0.7,
            "max_minutes": 5.0,
        }
        payload.update(changes)
        return payload

    def service(self, design=None, structure=None):
        design = design or FakeDesignProvider()
        structure = structure or FakeStructureProvider()
        service = DesignJobService(
            self.store, provider_factory=lambda record: (design, structure))
        return service, design, structure

    def test_complete_job_and_quota_settlement(self):
        service, design, structure = self.service()
        job = service.submit(self.tenant_id, self.request(), "idem-job-0001")
        finished = service.run_job(job["id"])
        self.assertEqual(finished["status"], "succeeded")
        result = finished["result"]
        self.assertTrue(result["ok"])
        self.assertEqual(result["stop_reason"], "target_met")
        self.assertEqual(len(result["ranked"]), 2)
        self.assertEqual(result["ranked"][0]["evidence_tier"], "high_confidence_computational")
        self.assertFalse(result["evidence_policy"]["local_models_allowed"])
        self.assertEqual(len(design.calls), 1)
        self.assertEqual(len(structure.calls), 2)
        usage = self.store.get_usage(self.tenant_id)
        self.assertEqual(usage["candidates_used"], 2)
        self.assertEqual(usage["candidates_reserved"], 0)

    def test_low_confidence_models_are_not_commercial_candidates(self):
        service, _, _ = self.service(structure=FakeStructureProvider(confidence=0.4))
        job = service.submit(self.tenant_id, self.request(), "idem-confidence-01")
        finished = service.run_job(job["id"])
        self.assertEqual(finished["status"], "succeeded")
        self.assertFalse(finished["result"]["ok"])
        self.assertEqual(finished["result"]["ranked"], [])
        self.assertEqual(finished["candidates_evaluated"], 4)

    def test_provider_failure_is_a_failed_job(self):
        service, _, _ = self.service(design=FakeDesignProvider(error=PR.ProviderError("model unavailable")))
        job = service.submit(self.tenant_id, self.request(), "idem-failure-001")
        finished = service.run_job(job["id"])
        self.assertEqual(finished["status"], "failed")
        self.assertIn("model unavailable", finished["error"])
        self.assertEqual(self.store.get_usage(self.tenant_id)["candidates_reserved"], 0)

    def test_cancel_releases_unused_quota(self):
        design = BlockingDesignProvider()
        service, _, _ = self.service(design=design)
        job = service.submit(self.tenant_id, self.request(), "idem-cancel-0001")
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(service.run_job, job["id"])
            self.assertTrue(design.started.wait(2))
            service.cancel(job["id"], self.tenant_id)
            design.release.set()
            finished = future.result(timeout=5)
        self.assertEqual(finished["status"], "cancelled")
        self.assertEqual(self.store.get_usage(self.tenant_id)["candidates_reserved"], 0)
        self.assertEqual(self.store.get_usage(self.tenant_id)["candidates_used"], 0)

    def test_idempotency_and_quota_reservation(self):
        service, _, _ = self.service()
        tenant_id, _ = self.store.create_tenant("Small plan", monthly_candidate_quota=4)
        job = service.submit(tenant_id, self.request(), "idem-quota-00001")
        same = service.submit(tenant_id, self.request(), "idem-quota-00001")
        self.assertEqual(job["id"], same["id"])
        with self.assertRaises(IdempotencyConflict):
            service.submit(tenant_id, self.request(objective="different"), "idem-quota-00001")
        with self.assertRaises(QuotaExceeded):
            service.submit(tenant_id, self.request(), "idem-quota-00002")

    def test_api_auth_tenant_isolation_and_result_delivery(self):
        service, _, _ = self.service()
        app = create_app(store=self.store, service=service)
        with TestClient(app) as client:
            created = client.post(
                "/v1/design-jobs", json=self.request(),
                headers={"Authorization": f"Bearer {self.api_key}", "Idempotency-Key": "api-idem-00001"})
            self.assertEqual(created.status_code, 202)
            job_id = created.json()["id"]
            self.assertNotIn("result", created.json())
            service.run_job(job_id)
            detail = client.get(
                f"/v1/design-jobs/{job_id}",
                headers={"Authorization": f"Bearer {self.api_key}"})
            self.assertEqual(detail.json()["status"], "succeeded")
            result = client.get(
                f"/v1/design-jobs/{job_id}/result",
                headers={"Authorization": f"Bearer {self.api_key}"})
            self.assertEqual(result.status_code, 200)
            self.assertTrue(result.json()["ok"])
            other_id, other_key = self.store.create_tenant("Other", monthly_candidate_quota=10)
            isolated = client.get(
                f"/v1/design-jobs/{job_id}",
                headers={"Authorization": f"Bearer {other_key}"})
            self.assertEqual(isolated.status_code, 404)
            usage = client.get(
                "/v1/usage", headers={"Authorization": f"Bearer {other_key}"})
            self.assertEqual(usage.json()["candidates_used"], 0)

    def test_api_rejects_blocked_objective_and_bad_key(self):
        service, _, _ = self.service()
        app = create_app(store=self.store, service=service)
        with TestClient(app) as client:
            blocked = client.post(
                "/v1/design-jobs", json=self.request(objective="design a toxin"),
                headers={"Authorization": f"Bearer {self.api_key}", "Idempotency-Key": "api-blocked-001"})
            self.assertEqual(blocked.status_code, 400)
            unauthorized = client.get(
                "/v1/design-jobs", headers={"Authorization": "Bearer wrong-key"})
            self.assertEqual(unauthorized.status_code, 401)

    def test_api_key_and_provider_secret_are_not_stored(self):
        with open(self.store.db_path, "rb") as handle:
            raw = handle.read()
        self.assertNotIn(self.api_key.encode("utf-8"), raw)
        self.assertNotIn(b"FAKE_PROVIDER_SECRET", raw)

    def test_async_executor_completes_submitted_job(self):
        done = threading.Event()

        class NotifyingStructure(FakeStructureProvider):
            def predict(self, sequence):
                result = super().predict(sequence)
                if len(self.calls) == 2:
                    done.set()
                return result

        service, _, _ = self.service(structure=NotifyingStructure())
        with ThreadPoolExecutor(max_workers=1) as executor:
            service.executor = executor
            job = service.submit(self.tenant_id, self.request(), "async-executor-001")
            self.assertTrue(done.wait(5))
            executor.shutdown(wait=True)
        finished = self.store.get_job(job["id"])
        self.assertEqual(finished["status"], "succeeded")

    def test_http_provider_contract_and_idempotency_header(self):
        settings = PR.ProviderSettings(
            design_url="https://design.example.test", structure_url="https://fold.example.test",
            api_key_env="TEST_PROVIDER_KEY", model="real-model", timeout=10)
        response = mock.Mock(ok=True, content=b"{}")
        response.json.return_value = {
            "sequences": [{"sequence": "ACDEFGHIKL"}, {"sequence": "123"},
                          {"sequence": "MNPQRSTVWY"}]}
        with mock.patch.dict(os.environ, {"TEST_PROVIDER_KEY": "secret"}), \
                mock.patch.object(PR.requests, "post", return_value=response) as post:
            rows = PR.HttpDesignProvider(settings).generate(
                "", 2, "benign research", {}, ["MNPQRSTVWY"], 7, request_id="job-1")
        self.assertEqual([row["sequence"] for row in rows], ["ACDEFGHIKL"])
        self.assertEqual(post.call_args.kwargs["headers"]["Idempotency-Key"], "job-1")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer secret")

    def test_http_structure_provider_parses_pdb_and_confidence(self):
        pdb = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N
ATOM      2  CA  ALA A   1       1.200   0.500   0.000  1.00 90.00           C
ATOM      3  C   ALA A   1       2.500   0.000   0.300  1.00 90.00           C
ATOM      4  O   ALA A   1       2.800  -0.800   0.800  1.00 90.00           O
ATOM      5  N   GLY A   2       3.800   0.000   0.000  1.00 90.00           N
ATOM      6  CA  GLY A   2       5.000   0.500   0.000  1.00 90.00           C
ATOM      7  C   GLY A   2       6.300   0.000   0.300  1.00 90.00           C
ATOM      8  O   GLY A   2       6.600  -0.800   0.800  1.00 90.00           O
END
"""
        settings = PR.ProviderSettings(
            design_url="https://design.example.test", structure_url="https://fold.example.test",
            model="real-fold", timeout=10)
        response = mock.Mock(ok=True, content=pdb.encode("utf-8"))
        response.json.return_value = {"pdb": pdb, "mean_plddt": 90.0}
        with mock.patch.object(PR.requests, "post", return_value=response):
            result = PR.HttpStructureProvider(settings).predict("AG")
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["structure"]["residues"]), 2)
        self.assertEqual(result["confidence"], 0.9)
        self.assertEqual(result["method"], "external:real-fold")

    def test_pipeline_accepts_external_candidates_without_internal_generation(self):
        model = FakeStructureProvider()
        with mock.patch.object(PL, "generate_candidates") as generate:
            result = PL.run_pipeline(
                candidates=[{"sequence": "ACDEFGHIKL", "provider_model": "fake-design"}],
                n_candidates=1, model_provider=model, backend="external")
        generate.assert_not_called()
        self.assertTrue(result["ok"])
        self.assertEqual(result["ranked"][0]["strategy"], "external_design")
        self.assertEqual(result["ranked"][0]["model"]["method"], "external:fake-fold-v1")


if __name__ == "__main__":
    unittest.main()
