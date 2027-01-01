"""Exercise the pre-open / close boundary with an isolated, clocked registry."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.radar.calendar import next_business_date
from src.radar.competition import (
    ICT, competition_status, frozen_forecasts, issue_forecasts, score_forecasts,
)
from src.radar.config import get_radar_config
from src.radar.service import RadarService


class CompetitionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.svc = RadarService(get_radar_config(live_dir=Path(tmp.name)))
        self.store = self.svc.store
        self.store.ensure_schema()
        self.reg = self.svc.registry
        history = []
        for role, run in (("champion", "v3"), ("challenger", "v2")):
            folder = self.reg.registry_dir / role
            folder.mkdir()
            meta = dict(run_id=run, version=run, alias="@"+role, hyperparams={})
            history.append(meta)
            (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            torch.save(dict(marker=run), folder / "checkpoint.pt")
        self.reg._append_run_records(history)
        self.panel = dict(tickers=["a","b","c","d","e"], dates=[], last_closed_date="2025-12-31",
                          next_trading_date="2026-01-05")
        self.runs = ("v3", "v2")
        self.pred = dict(v3=np.full(5, .03), v2=np.full(5, .02))

    def at(self, hour):
        return datetime.fromisoformat(self.panel["next_trading_date"]).replace(hour=hour, tzinfo=ICT)

    def status(self):
        return competition_status(self.store, self.reg.get_champion_metadata(), self.reg.get_challenger_metadata())

    def day(self, actual=.02, missing=0, issue=True):
        p = self.panel
        if issue:
            self.assertTrue(issue_forecasts(self.store, p, {r:self.pred[r] for r in self.runs}, self.at(8)))
        day = p["next_trading_date"]
        p["dates"].append(day)
        p["last_closed_date"] = day
        p["y"] = np.vstack([p.get("y", np.empty((0, 5))), np.full(5, actual)])
        valid = np.arange(5) >= missing
        p["observed"] = np.vstack([p.get("observed", np.empty((0, 5), dtype=bool)), valid])
        self.assertEqual(score_forecasts(self.store, p, self.at(14)), 0)
        scored = score_forecasts(self.store, p, self.at(16))
        self.assertEqual(score_forecasts(self.store, p, self.at(16)), 0)
        p["next_trading_date"] = next_business_date(day)
        return scored

    def test_v3_stays_champion_even_if_v2_wins_every_session(self):
        for _ in range(25):
            self.assertEqual(self.day(), 1)
        self.assertEqual(self.status()["challenger_wins"], 20)
        self.assertFalse(self.status()["auto_switch"])
        self.assertEqual(self.reg.load_champion_bundle()["marker"], "v3")
        self.assertEqual(self.status()["sessions"], 20)
        self.assertEqual([b["marker"] for b in self.reg.load_active_bundles()], ["v3", "v2"])
        self.assertEqual([r["alias"] for r in self.reg.load_runs_history()], ["@champion", "@challenger"])

    def test_no_rewriting_or_backfilling(self):
        self.assertFalse(issue_forecasts(self.store, self.panel, self.pred, self.at(9)))
        self.assertTrue(issue_forecasts(self.store, self.panel, self.pred, self.at(8)))
        self.assertFalse(issue_forecasts(self.store, self.panel, dict(v2=self.pred["v3"], v3=self.pred["v2"]), self.at(8)))
        self.assertEqual(frozen_forecasts(self.store,self.panel,self.runs)[0][0], .03)
        self.day(issue=False, missing=1)
        self.day(issue=False)
        self.day(missing=2)
        self.assertEqual(self.status()["sessions"], 1)
        self.assertEqual(self.status()["challenger_qlike"], 0.)
        self.assertEqual(self.status()["last_scored"], "2026-01-05")

    def test_bootstrap_does_not_seal_and_api_detects_another_workers_issue(self):
        state = dict(panel=self.panel, runs=self.runs, champion_meta={"run_id": "v3"},
                     challenger_meta={"run_id": "v2"}, next_pred=self.pred["v3"], challenger_next=self.pred["v2"])
        sig = self.svc._current_signature()
        with (patch.object(self.store, "bootstrap_from_research", return_value={}),
              patch.object(self.svc, "_get_or_compute_state", return_value=state),
              patch.object(self.svc, "_materialize_ledgers"),
              patch.object(self.svc, "_freshness_info", return_value={"is_stale": False}),
              patch("src.radar.service.issue_forecasts") as issue):
            self.svc.ensure_ready()
            issue.assert_not_called()
            self.svc.ensure_ready(seal_premarket=True)
            issue.assert_called_once()
        other = RadarService(self.svc.config)
        self.assertTrue(issue_forecasts(other.store, self.panel, self.pred, self.at(8)))
        self.assertNotEqual(sig, self.svc._current_signature())

    def test_unsealed_forecast_expires_after_open_even_with_fresh_prices(self):
        with patch("src.radar.service.datetime") as clock:
            clock.now.return_value = self.at(9)
            state = {"panel": self.panel}
            self.assertEqual(self.svc._forecast_status(state, {"is_stale": False}), "MISSED_PREMARKET")
            self.assertEqual(self.svc._forecast_status(state, {"is_stale": True}), "STALE")

    def test_reporting_only_uses_latest_twenty_valid_sessions(self):
        for _ in range(12):
            self.day()
        for _ in range(10):
            self.day(actual=.03)
        self.assertEqual(self.status()["challenger_wins"], 10)
        self.assertEqual(self.status()["sessions"], 20)
        self.assertEqual(self.reg.get_champion_metadata()["version"], "v3")
