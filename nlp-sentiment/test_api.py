import unittest

from fastapi.testclient import TestClient

from api import app


class ApiTests(unittest.TestCase):
    def test_readiness_and_predictions(self):
        with TestClient(app) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "ready", "model": "bert-tiny-sst2"})
            for text, expected in (
                ("An excellent film that I loved.", "POSITIVE"),
                ("A horrible, boring waste of time.", "NEGATIVE"),
            ):
                with self.subTest(text=text):
                    response = client.post("/predict", json={"text": text})
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertEqual(result["label"], expected)
                    self.assertEqual(result["model"], "bert-tiny-sst2")
                    self.assertTrue(0.5 <= result["confidence"] <= 1)

    def test_invalid_input(self):
        with TestClient(app) as client:
            for body in ({}, {"text": "  "}, {"text": 12}, {"text": "x" * 2001}, {"text": "movie " * 70}):
                with self.subTest(body=repr(body)[:60]):
                    response = client.post("/predict", json=body)
                    self.assertEqual(response.status_code, 422)
