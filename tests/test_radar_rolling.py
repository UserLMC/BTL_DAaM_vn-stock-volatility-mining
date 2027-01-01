from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from hashlib import sha256
import torch

import numpy as np
import pandas as pd

from src.radar.competition import ICT, frozen_forecasts, issue_forecasts, score_forecasts
from src.radar.config import get_radar_config
from src.radar.market_graph import isolate_nodes
from src.radar.rolling import history, overrides, select_members, snapshot
from src.radar.storage import LiveRadarStore
from src.radar.universe_version import bind_pair, verify_pair, version_dir
from src.radar.rolling_evaluation import forward_by_sector, replay
from src.radar.exchange_notices import fetch_document, sync_notices
from src.radar.ingestion import sync_market_data_incremental


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.mapping = {f"T{i}": "S" for i in range(7)}
        self.days = pd.bdate_range("2026-01-01", "2026-12-31").strftime("%Y-%m-%d")
        self.data = pd.concat([pd.DataFrame(dict(
            trading_date=self.days, ticker=tk, is_imputed=False, volume=100+i,
            high=11, low=9, close=10)) for i, tk in enumerate(self.mapping)], ignore_index=True)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = LiveRadarStore(get_radar_config(live_dir=Path(folder.name)))
        self.store.ensure_schema()

    def test_periodic_review_and_no_future_data(self):
        jan = select_members(self.data, self.mapping, "2026-08-31")
        changed = self.data.copy()
        changed.loc[changed.ticker == "T0", "volume"] = 10000
        daily = select_members(changed, self.mapping, "2026-09-01", jan)
        self.assertEqual(daily["active"], jan["active"])
        self.assertEqual(daily["review"], "DAILY")
        quarter = select_members(changed, self.mapping, "2026-09-30", daily)
        self.assertEqual(quarter["members"]["T0"]["role"], "SATELLITE")
        monthly = select_members(changed, self.mapping, "2026-10-30", quarter)
        self.assertEqual(monthly["review"], "RESERVE")
        self.assertEqual(monthly["active"], quarter["active"])
        semi = select_members(changed, self.mapping, "2026-12-31", monthly)
        self.assertEqual(semi["members"]["T0"]["role"], "CORE")
        self.assertEqual(semi["target_date"], "2027-01-04")
        truncated = self.data[self.data.trading_date <= "2026-08-31"]
        self.assertEqual(jan, select_members(truncated, self.mapping, "2026-08-31"))

    def test_core_replacement_shortfall_and_recovery(self):
        old = select_members(self.data, self.mapping, "2026-12-28")
        new = select_members(self.data, self.mapping, "2026-12-29", old, {"T6": "REMOVED"})
        self.assertEqual(len(new["active"]), 5)
        self.assertNotIn("T6", new["active"])
        self.assertEqual(sum(r["role"] == "CORE" for r in new["members"].values()), 3)
        self.data.loc[(self.data.trading_date >= "2026-12-28") & (self.data.ticker == "T5"), "volume"] = 0
        self.data.loc[(self.data.trading_date == "2026-12-30") & (self.data.ticker == "T4"), "is_imputed"] = True
        short = select_members(self.data, self.mapping, "2026-12-30", new, {"T6": "SUSPENDED"})
        self.assertEqual(len(short["active"]), 4)
        self.assertEqual(short["members"]["T5"]["status"], "UNAVAILABLE")
        self.assertEqual(short["members"]["T4"]["status"], "WATCHLIST")
        self.assertEqual(short["members"]["T6"]["status"], "SUSPENDED")
        recovered = select_members(self.data, self.mapping, "2026-12-31", short)
        self.assertEqual(recovered["members"]["T4"]["status"], "ACTIVE")
        self.assertEqual(len(recovered["active"]), 5)

    def test_immutable_issue_and_score_by_issued_members(self):
        s = self.store
        u = snapshot(s, self.data, self.mapping)
        names = list(self.mapping)
        base = dict(tickers=names, last_closed_date=u["source_date"], next_trading_date=u["target_date"], universe=u)
        preds = {"x": np.full(7, .03), "y": np.full(7, .02)}
        morning = datetime(2027, 1, 4, 8, 23, tzinfo=ICT)
        self.assertTrue(issue_forecasts(s, base, preds, now=morning))
        events = s.live_dir / "universe_events.csv"
        events.write_text("effective_date,ticker,status\n2027-01-04,T6,REMOVED\n")
        self.assertEqual(snapshot(s, self.data, self.mapping), u)
        self.assertEqual(history(s, 1), [u])
        self.assertEqual(overrides(s, "2026-12-31", names), {})
        self.assertEqual(overrides(s, "2027-01-04", names), {"T6": "REMOVED"})
        reloaded = frozen_forecasts(s, base, ("x", "y"), (np.zeros(7), np.zeros(7)))
        self.assertEqual(np.count_nonzero(reloaded[0]), 5)
        panel = dict(tickers=names, dates=[u["target_date"]], last_closed_date=u["target_date"],
                     y=np.full((1, 7), .02), observed=np.ones((1, 7), bool))
        panel["observed"][0, -2:] = False
        self.assertEqual(score_forecasts(s, panel, morning.replace(hour=16)), 0)
        panel["observed"][0, -2] = True
        self.assertEqual(score_forecasts(s, panel, morning.replace(hour=16)), 1)

    def test_graph_retains_order_and_blocks_both_directions(self):
        adj = np.ones((2, 3, 3))
        valid = np.array([[True, False, True], [True, True, True]])
        masked = isolate_nodes(adj, valid)
        self.assertEqual(masked.shape, adj.shape)
        np.testing.assert_allclose(masked.sum(-1), valid)
        self.assertFalse(masked[0, :, 1].any())
        self.assertFalse(masked[0, 1, :].any())

    def test_data_outage_holds_role_without_forecast_then_replaces(self):
        u = select_members(self.data, self.mapping, "2026-12-28")
        self.data["data_source"] = "live"
        gap = (self.data.trading_date >= "2026-12-29") & self.data.ticker.eq("T6")
        self.data.loc[gap, ["is_imputed","data_source"]] = [True,"provider_gap"]
        for day in ["2026-12-29","2026-12-30"]:
            u = select_members(self.data, self.mapping, day, u)
            self.assertEqual(u["members"]["T6"]["role"], "CORE")
            self.assertEqual(u["members"]["T6"]["status"], "DATA_GAP")
            self.assertNotIn("T6",u["active"])
            self.assertEqual(u["sector_health"]["S"]["status"], "SHORT")
        final = select_members(self.data, self.mapping, "2026-12-31", u)
        self.assertEqual(final["members"]["T6"]["status"], "UNAVAILABLE")
        self.assertEqual(final["sector_health"]["S"]["status"], "LOW")
        self.assertEqual(len(final["active"]),5)
        self.data.loc[gap, "is_imputed"] = False
        recovered = select_members(self.data,self.mapping,"2026-12-30",u)
        self.assertIn("T6", recovered["active"])

    def pool(self):
        s = self.store
        (s.live_dir / "rolling.enabled").touch()
        pd.DataFrame(dict(ticker=list(self.mapping),sector="S",icbCode2="1234")).to_csv(s.tickers_path,index=False)
        return s

    def test_version_binds_members_sectors_and_models(self):
        s = self.pool()
        for role in ("champion","challenger"):
            folder = s.config.registry_dir / role
            folder.mkdir(parents=True)
            torch.save(dict(tickers=list(self.mapping)),folder/"checkpoint.pt")
            (folder/"metadata.json").write_text('{"run_id":"one"}')
        version = bind_pair(s, list(self.mapping))
        self.assertEqual(verify_pair(s),version)
        meta = s.load_tickers()
        meta.iloc[::-1].to_csv(s.tickers_path,index=False)
        self.assertEqual(verify_pair(s), version)
        meta.assign(sector="other").to_csv(s.tickers_path,index=False)
        with self.assertRaises(ValueError):
            verify_pair(s)
        meta.to_csv(s.tickers_path,index=False)
        (folder/"checkpoint.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify_pair(s)
        with self.assertRaises(ValueError):
            version_dir(s.live_dir, "../invalid")

    def test_reviewed_notice_required_and_idempotent(self):
        s = self.pool()
        for bad in ("http://hnx.vn/test.pdf","https://hnx.vn.bad/test.pdf","https://hnx.vn@localhost/test.pdf"):
            with self.assertRaises(ValueError):
                fetch_document(bad)
        path = s.live_dir / "notice_queue.csv"
        csv = "effective_date,ticker,status,url,sha256\n2027-01-04,T6,SUSPENDED,https://hnx.vn/test.pdf,"
        with patch("src.radar.exchange_notices.fetch_document",return_value=b"document"):
            path.write_text(csv)
            self.assertEqual(sync_notices(s)["status"],"review")
            self.assertFalse(overrides(s,"2027-01-04",self.mapping))
            path.write_text(csv+"wrong")
            with self.assertRaises(ValueError):
                sync_notices(s)
            path.write_text(csv+sha256(b"document").hexdigest())
            self.assertEqual(sync_notices(s)["added"],1)
            self.assertEqual(sync_notices(s)["added"],0)
            self.assertEqual(overrides(s,"2027-01-04",self.mapping),{"T6":"SUSPENDED"})

    def test_provider_gap_secondary_and_reverify(self):
        s = self.pool()
        def frame(tk,day="2026-12-29"):
            return pd.DataFrame([dict(trading_date=day,ticker=tk,sector="S",open=10.,low=9.,high=11.,
                                      close=10.,volume=100.,is_imputed=False,data_source="live")])
        frame("VNINDEX").to_parquet(s.vnindex_path)
        pd.concat([frame(tk) for tk in self.mapping]).to_parquet(s.ohlcv_path,index=False)
        pd.DataFrame().to_parquet(s.news_path)
        def fetch(tk,n):
            if tk=="T0":
                raise RuntimeError("offline")
            if tk=="T1":
                return frame(tk)
            return pd.concat([frame(tk),frame(tk,"2026-12-30")],ignore_index=True)
        def secondary(tk,day):
            return frame(tk,day).iloc[0].to_dict()
        a = sync_market_data_incremental(s,custom_fetcher=fetch,secondary_fetcher=secondary)
        self.assertEqual(a["tickers_with_new_prices"],len(self.mapping)-1)
        self.assertEqual(a["provider_gaps"],[["T0","2026-12-30"]])
        last = s.load_ohlcv().groupby("ticker").last()
        self.assertEqual(last.loc["T0","data_source"],"provider_gap")
        self.assertEqual(last.loc["T1","data_source"],"dnse_gap_fill")
        check=sync_market_data_incremental(s,custom_fetcher=fetch,allow_reverify_last=True)
        self.assertEqual(check["revised_tickers"],[])
        self.assertFalse(check["index_revised"])
        def revised(tk,n):
            df=fetch(tk,n)
            if tk=="T2":
                df.loc[df.trading_date=="2026-12-30","volume"]=110.
            return df
        changed=sync_market_data_incremental(s,custom_fetcher=revised,allow_reverify_last=True)
        self.assertEqual(changed["revised_tickers"],["T2"])
        self.assertEqual(s.load_ohlcv().groupby("ticker").last().loc["T1","volume"],100.)

    def test_replay_separate_from_forward(self):
        from types import SimpleNamespace
        s = self.pool()
        self.data.to_parquet(s.ohlcv_path,index=False)
        dates = ["2026-12-28","2026-12-29","2026-12-30"]
        panel = dict(tickers=list(self.mapping),sectors=["S"]*7,dates=dates,universe={"pool_version":"test"},
                     observed=np.ones((3,7),bool),y=np.full((3,7),.02))
        state = dict(panel=panel,runs=("a","b"),hist_preds=np.full((3,7),.02),
                     champion_meta=dict(window=dict(test_start=dates[1],test_end=dates[2])))
        summary = replay(SimpleNamespace(store=s,research_mode=False,_get_or_compute_state=lambda:state))
        self.assertEqual((summary["scored"],summary["n"],summary["qlike"]),(2,10,0.))
        self.assertFalse(history(s,10))
        self.assertEqual(forward_by_sector(s,state["runs"])["sessions"],0)
