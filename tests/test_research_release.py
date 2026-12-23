"""Exercise the packaged Dashboard with saved weights and no fitting or sync."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import torch

from src.radar.api import app, get_service
from src.radar.research import REPORTS, ResearchRadar, read_release
from src.radar.mlflow_registry import RadarModelRegistry


class ReleaseTest(unittest.TestCase):
    def test_changed_input_is_rejected(self):
        with (patch("src.radar.research.fingerprints", return_value={"pipeline.toml": "invalid"}),
              patch("src.radar.research.load_tensor", side_effect=AssertionError),
              self.assertRaisesRegex(ValueError, "pipeline.toml")):
            read_release()

    def test_preperiod_replay(self):
        with TemporaryDirectory() as tmp:
            service = ResearchRadar(Path(tmp))
            with (patch.dict(app.dependency_overrides, {get_service: lambda: service}),
                  patch.dict("os.environ", RADAR_SYNC_ON_STARTUP="true"),
                  patch("src.radar.api.catchup_and_refresh_flow", side_effect=AssertionError) as sync,
                  patch.object(RadarModelRegistry, "train_and_register_walk_forward", side_effect=AssertionError),
                  patch.object(torch.optim.Optimizer, "__init__", side_effect=AssertionError),
                  patch("src.radar.api.get_radar_config", return_value=service.config),
                  TestClient(app) as client):
                def get(path):
                    response = client.get("/api/v1/" + path)
                    self.assertEqual(response.status_code, 200, response.text[:180])
                    return response.json()

                self.assertEqual(get("ready")["status"], "ready")
                self.assertTrue(get("health")["research_mode"])
                radar = get("radar/latest")
                self.assertEqual(radar["last_closed_date"], "2025-12-30")
                self.assertEqual(radar["target_date"], "2025-12-31")
                self.assertEqual(len(radar["forecasts"]), 30)
                self.assertTrue(all(n["trading_date"] <= radar["last_closed_date"] for n in radar["recent_news"]))
                ref = pd.read_csv(REPORTS / "multimodal_predictions.csv")
                expected = ref[ref.trading_date == radar["target_date"]].set_index("ticker").pred_vol
                for r in radar["forecasts"]:
                    self.assertAlmostEqual(r["pred_daily_vol_pct"], 100 * expected[r["ticker"]], delta=0.00051)
                detail = get("radar/ticker/FPT")
                self.assertGreater(detail["test_realized_pct"], 0)
                self.assertEqual(detail["dates"][-1], radar["last_closed_date"])
                self.assertAlmostEqual(detail["next_pred_daily_vol_pct"], expected["FPT"] * 100, delta=0.000051)
                self.assertEqual(get("spillover/network")["target_date"], radar["target_date"])
                bt = get("portfolio/backtest")
                published = next(r for r in bt["published"] if "PhoBERT" in r["strategy"])
                self.assertAlmostEqual(published["test_vol_qlike"], 0.5621693672)
                self.assertEqual(published["cumulative_return_pct"], 19.01)
                self.assertEqual(bt["missing_baselines"], [])
                self.assertEqual(bt["n_sessions"], 212)
                self.assertEqual(len(get("portfolio/paper-trading")["nav_history"]), 212)
                m = get("monitoring/overview")
                self.assertEqual(m["champion"]["window"]["n_predictions"], 6360)
                self.assertEqual(m["forecast_graph"], dict(gamma=0.25, window_size=30, top_k=3, fevd_horizon=1))
                self.assertTrue(m["plugins"]["forecaster"]["multimodal_ready"])
                self.assertEqual(m["rolling_series"]["dates"][-1], radar["target_date"])
                self.assertEqual(bt["metrics"][0]["test_vol_qlike"], radar["champion_model"]["test_qlike"])
                self.assertAlmostEqual(m["champion"]["metrics"]["test_qlike"], 0.562169, places=6)
                self.assertEqual(client.post("/api/v1/jobs/catchup", json={},
                                             headers={"X-Radar-Token": service.config.admin_token}).status_code, 409)
                sync.assert_not_called()
