import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.model import predict,evaluate,read
from app.monitor import stats
class TestTriage(unittest.TestCase):
    def test_holdout(self):
        r=evaluate()
        self.assertEqual(r["test_rows"],400)
        self.assertGreater(r["macro_f1"],.70)
        self.assertGreater(r["coverage"],0)
    def test_prediction(self):
        r=predict("I have lost my phone and cannot access my banking app")
        self.assertEqual(r["candidates"][0]["intent"],"lost_or_stolen_phone")
        self.assertEqual(predict("purple dinosaurs singing on mars",threshold=.95)["route"],"human_review")
    def test_api_feedback(self):
        with tempfile.TemporaryDirectory() as t:
            old=os.environ.get("TELEMETRY_DB");os.environ["TELEMETRY_DB"]=str(Path(t)/"metrics.db")
            try:
                c=TestClient(app)
                r=c.post("/predict",json={"text":"My card never arrived"}).json()
                self.assertEqual(c.post(f"/feedback/{r['id']}",json={"label":"card_arrival"}).status_code,200)
                self.assertEqual(c.get("/metrics").json()["feedback_count"],1)
                self.assertEqual(c.post(f"/feedback/{r['id']}",json={"label":"not_valid"}).status_code,422)
            finally:
                if old is None:os.environ.pop("TELEMETRY_DB",None)
                else:os.environ["TELEMETRY_DB"]=old
