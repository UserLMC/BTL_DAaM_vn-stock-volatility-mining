from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.radar.api import app,get_service
from src.radar.competition import issue_forecasts,ICT
from src.radar.config import get_radar_config
from src.radar.discovery import catalog, quality, eligible, proposal, scan_changes
from src.radar.job_results import feedback
from src.radar.management import edit, admin_key, build, preview_members
from src.radar.universe_version import pool_version, save_json
from src.radar.rolling import snapshot
from src.radar.storage import LiveRadarStore


class LiveManagementTest(unittest.TestCase):
    def test_scan_counts_membership_changes_even_when_size_is_constant(self):
        def item(tk, board="HOSE"):
            return dict(ticker=tk, name=tk, exchange=board)
        old = dict(items=[item("AAA"),item("BBB")], proposed=["AAA"])
        current = {"BBB":item("BBB","HNX"),"CCC":item("CCC")}
        delta = scan_changes(old, current, ["CCC"])
        self.assertEqual(delta, dict(added=["CCC"], absent=["AAA"], updated=["BBB"],
                                     new_proposals=["CCC"], dropped_proposals=["AAA"]))
        result = dict(boards={"HOSE":1,"HNX":1},proposed=["CCC"],changes=delta)
        job = dict(job_type="universe_scan", status="SUCCESS", summary=result)
        self.assertIn("1 mã mới (CCC)", feedback(job)["message"])
        self.assertIn("1 mã vắng trên nguồn (AAA)", feedback(job)["message"])
        result["changes"] = scan_changes({},current,["CCC"])
        self.assertIn("lần quét đầu tiên", feedback(job)["message"])
        result["changes"] = scan_changes(dict(items=list(current.values()),proposed=["CCC"]), current, ["CCC"])
        self.assertIn("danh mục không đổi", feedback(job)["message"])

    def test_job_feedback_separates_updates_partial_results_and_backups(self):
        result = dict(market=dict(new_sessions=0), news=dict(new_articles=0,errors_by_source={"TCBS":51}))
        job = dict(job_type="async_catchup",status="SUCCESS",summary=result)
        msg=feedback(job)["message"]
        self.assertIn("Không có phiên giá mới",msg)
        self.assertIn("thiếu tin từ TCBS",msg)
        result["news"]=dict(new_articles=3)
        result["market"]=dict(new_sessions=2,tickers_with_new_prices=50)
        self.assertIn("2 phiên giá · 50 mã có giá mới · 3 tin mới",feedback(job)["message"])
        result["market"]=dict(status="reverified",revised_tickers=["ABC"])
        result["backup_path"]="path/to/backup"
        self.assertIn("1 mã (ABC)",feedback(job)["message"])
        self.assertIn("đã sao lưu",feedback(job)["message"])
        self.assertNotIn(result["backup_path"],feedback(job)["message"])

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory=Path(tmp.name)/"rolling"
        directory.mkdir()
        (directory/"rolling.enabled").touch()
        self.s=LiveRadarStore(get_radar_config(live_dir=directory))
        self.s.ensure_schema()
        self.sectors={f"S{i}":"A" if i<7 else "B" for i in range(14)}
        self.days=pd.bdate_range("2025-01-02","2026-12-31").strftime("%Y-%m-%d")
        self.df=pd.concat([pd.DataFrame(dict(trading_date=self.days,ticker=t,close=10,high=11,
                            low=9,open=10,volume=100+i,is_imputed=False)) for i,t in enumerate(self.sectors)])
        self.u=snapshot(self.s,self.df,self.sectors)

    def test_manual_exclusion_and_restore(self):
        def remove(repl):
            return edit(self.s,"2027-01-04",self.u["revision"],0,"S6","REMOVE",repl,"test")
        with self.assertRaises(ValueError):
            remove("S7")
        remove("S0")
        changed=snapshot(self.s,self.df,self.sectors)
        self.assertEqual(changed["members"]["S0"]["role"],"CORE")
        self.assertEqual(changed["members"]["S6"]["status"],"EXCLUDED")
        self.assertEqual(len(changed["active"]),10)
        with self.assertRaises(ValueError):
            remove("S1")
        edit(self.s,"2027-01-04",changed["revision"],1,"S6","RESTORE",None,"back")
        self.assertEqual(snapshot(self.s,self.df,self.sectors)["active"],self.u["active"])

    def test_manual_edits_after_seal_apply_from_next_day(self):
        d="2027-01-04"
        preds={"first":np.full(14,.02),"second":np.full(14,.03)}
        panel=dict(tickers=list(self.sectors),next_trading_date=d,last_closed_date="2026-12-31",universe=self.u)
        self.assertTrue(issue_forecasts(self.s,panel,preds,now=datetime(2027,1,4,8,20,tzinfo=ICT)))
        result=edit(self.s,d,self.u["revision"],0,"S6","PAUSE","S1","test")
        self.assertEqual(result["effective"],"2027-01-05")
        self.assertEqual(snapshot(self.s,self.df,self.sectors),self.u)
        extra=self.df.loc[self.df.trading_date.eq("2026-12-31")].assign(trading_date=d)
        u=snapshot(self.s,pd.concat([self.df,extra]),self.sectors)
        self.assertNotIn("S6",u["active"])
        self.assertEqual(u["members"]["S1"]["role"],"CORE")

    def test_catalog_filter_ambiguity_and_quality(self):
        sample=dict(board="HSX",type="STOCK",symbol="AAA",icbCode2="2300",organName="Test")
        items=catalog([sample,dict(sample,symbol="BBB",board="HNX",organName="Công ty Thép AB"),
                       dict(sample,symbol="CCC",type="ETF"),dict(sample,symbol="DDD",board="DELISTED")],
                      pd.DataFrame(columns=["ticker","sector"]))
        self.assertEqual(set(items),{"AAA","BBB"})
        self.assertEqual(items["AAA"]["status"],"REVIEW")
        self.assertEqual(items["BBB"]["sector"],"Thép & Vật liệu")
        with self.assertRaises(ValueError):
            catalog([sample,sample],pd.DataFrame(columns=["ticker","sector"]))
        frame=self.df[self.df.ticker.eq("S6")]
        self.assertTrue(eligible(quality(frame,list(self.days))))
        self.assertFalse(eligible(quality(frame.tail(20),list(self.days))))
        with self.assertRaises(ValueError):
            proposal(SimpleNamespace(load_tickers=lambda:pd.DataFrame([dict(ticker="ABC",sector="A",icbCode2="2300")])),{},{})

    def test_preflight_diagnoses_bad_data_without_replacing_members(self):
        meta = pd.DataFrame([dict(ticker=t, sector=s, exchange="HOSE", icbCode2="2300")
                             for t,s in self.sectors.items()])
        meta.to_csv(self.s.tickers_path, index=False)
        pd.DataFrame(dict(trading_date=self.days)).to_parquet(self.s.vnindex_path)
        item = dict(ticker="XYZ", current=False, sector="A", exchange="HOSE", icbCode2="2300")
        report = dict(version=pool_version(meta), source_date=self.days[-1], items=[item],
                      exchange_changes={}, proposed=["XYZ"])
        save_json(self.s.live_dir / "discovery.json", report)
        service=SimpleNamespace(config=self.s.config, store=self.s, research_mode=False,
                                ensure_ready=lambda:{"status":"ready"})
        url="/api/v1/admin/check"
        body=dict(ticker="XYZ", sector="A")
        frame = self.df.loc[self.df.ticker=="S0"]
        with patch.dict(app.dependency_overrides,{get_service:lambda:service}), TestClient(app) as c, \
                patch("src.radar.discovery.fetch_vietcap_ohlcv") as fetch:
            self.assertEqual(c.post(url,json=body).status_code,401)
            c.headers.update({"X-Radar-Token":admin_key(service)})
            self.assertEqual(c.post(url,json=dict(body,ticker="BAD")).status_code,409)
            fetch.assert_not_called()
            fetch.return_value = frame.iloc[:-175]
            result = c.post(url,json=body).json()
            self.assertEqual(result["item"]["status"],"WAIT")
            self.assertEqual(len(result["issues"]),3)
            with patch("src.radar.management.subprocess.run") as child:
                with self.assertRaisesRegex(ValueError, "XYZ.*độ phủ.*hoạt động.*31/12/2026"):
                    build(self.s, {"XYZ":"A"})
                child.assert_not_called()
            fetch.return_value = frame
            result = c.post(url,json=body).json()
            self.assertEqual(result["issues"],[])
            self.assertEqual(result["item"]["status"],"ELIGIBLE")
        self.assertFalse((self.s.live_dir/"staging.json").exists())
        self.assertEqual(pool_version(self.s.load_tickers()),report["version"])
        self.df.to_parquet(self.s.ohlcv_path)
        with patch("src.radar.management.verify_pair", return_value=None):
            self.assertEqual(preview_members(self.s.live_dir)["active"],self.u["active"])

    def test_admin_key_gates_mutations(self):
        service=SimpleNamespace(config=self.s.config,store=self.s,research_mode=False,
                                ensure_ready=lambda:{"status":"ready"})
        with patch.dict(app.dependency_overrides,{get_service:lambda:service}),TestClient(app) as c:
            self.assertEqual(c.get("/admin").status_code,200)
            self.assertEqual(c.get("/api/v1/admin/guide").status_code,401)
            self.assertNotIn("Tạo bản thử",c.get("/static/guide.html").text)
            self.assertEqual(c.get("/static/admin-guide.html").status_code,404)
            self.assertIn('role="tablist"',c.get("/").text)
            self.assertEqual(c.get("/").text,c.get("/details").text)
            self.assertEqual(c.get("/api/v1/admin/state").status_code,401)
            self.assertEqual(c.post("/api/v1/jobs/catchup",json={}).status_code,401)
            path="/api/v1/admin/settings"
            settings={"target":9,"auto_build":False}
            self.assertEqual(c.post(path,json=settings).status_code,401)
            c.headers.update({"X-Radar-Token":admin_key(service)})
            self.assertIn("Tạo bản thử",c.get("/api/v1/admin/guide").json()["html"])
            self.assertEqual(c.post(path,json=dict(settings,target=20)).status_code,422)
            self.assertEqual(c.post(path,json=settings).status_code,200)
            self.assertEqual(json.loads((self.s.live_dir/"control.json").read_text()),settings)
            service.research_mode=True
            self.assertEqual(c.get("/admin").status_code,404)

    def test_reader_snapshot_consistency_and_shared_sync_shell(self):
        version = ["snap-1"]
        service = SimpleNamespace(
            config=self.s.config,
            store=self.s,
            research_mode=False,
            ensure_ready=lambda: {"status": "ready"},
            reader_version=lambda: version[0],
            get_health=lambda: {"status": "ok", "snapshot_id": version[0]},
            get_pre_market_radar=lambda: {"target_date": "2027-01-04", "universe": self.u, "forecasts": []},
            get_ticker_detail=lambda ticker, lookback=90: {"ticker": ticker, "lookback": lookback},
            get_spillover_network=lambda target_date=None: {"target_date": target_date or "2027-01-04"},
            run_backtest_comparison=lambda **kw: {"metrics": [], "parameters": kw},
            get_paper_trading_summary=lambda: {"summary": {}, "positions": [], "orders": [], "nav_history": []},
            get_monitoring_overview=lambda rolling_window=20: {"rolling_window": rolling_window},
        )
        with patch.dict(app.dependency_overrides, {get_service: lambda: service}), TestClient(app) as c:
            root = c.get("/")
            self.assertEqual(root.status_code, 200)
            self.assertEqual(root.headers.get("cache-control"), "no-store")
            self.assertIn('id="sync-all"', root.text)
            self.assertIn('id="sync-bar"', root.text)
            self.assertNotIn('id="reload"', root.text)
            self.assertLess(root.text.index('id="sync-all"'), root.text.index('<main id="brief"'))
            self.assertLess(root.text.index('id="sync-bar"'), root.text.index('<main id="brief"'))
            self.assertEqual(c.get("/details").headers.get("cache-control"), "no-store")

            health = c.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.headers.get("cache-control"), "no-store")
            latest = c.get("/api/v1/radar/latest")
            self.assertEqual(latest.status_code, 200)
            self.assertEqual(latest.headers.get("cache-control"), "no-store")
            snap = latest.json()["snapshot_id"]
            self.assertEqual(snap, "snap-1")
            self.assertEqual(health.json()["snapshot_id"], snap)

            endpoints = [
                "/api/v1/radar/latest",
                "/api/v1/radar/ticker/S0?lookback=60",
                "/api/v1/spillover/network",
                "/api/v1/portfolio/backtest",
                "/api/v1/portfolio/paper-trading",
                "/api/v1/monitoring/overview",
            ]
            for url in endpoints:
                sep = "&" if "?" in url else "?"
                ok = c.get(f"{url}{sep}snapshot={snap}")
                self.assertEqual(ok.status_code, 200, url)
                self.assertEqual(ok.headers.get("cache-control"), "no-store", url)

            # Once the live snapshot changes, every reader endpoint rejects the stale snapshot with 409.
            version[0] = "snap-2"
            for url in endpoints:
                sep = "&" if "?" in url else "?"
                conflict = c.get(f"{url}{sep}snapshot={snap}")
                self.assertEqual(conflict.status_code, 409, url)

            # A transient mid-request version change during /radar/latest retries cleanly when no snapshot is pinned.
            calls = [0]
            def flaky_radar():
                calls[0] += 1
                if calls[0] == 1:
                    version[0] = "snap-3"
                return {"target_date": "2027-01-04", "universe": self.u, "forecasts": []}
            service.get_pre_market_radar = flaky_radar
            retried = c.get("/api/v1/radar/latest")
            self.assertEqual(retried.status_code, 200)
            self.assertEqual(retried.json()["snapshot_id"], "snap-3")
            self.assertEqual(calls[0], 2)

            # Mid-request change on a pinned endpoint must return 409 rather than mixing snapshots.
            def mutating_spillover(target_date=None):
                version[0] = "snap-4"
                return {"target_date": "2027-01-04"}
            service.get_spillover_network = mutating_spillover
            self.assertEqual(c.get("/api/v1/spillover/network?snapshot=snap-3").status_code, 409)

    def test_reader_version_detects_edits_news_and_replay_changes(self):
        from src.radar.service import RadarService
        svc = RadarService(self.s.config)
        v0 = svc.reader_version()
        edit(self.s, "2027-01-04", self.u["revision"], 0, "S6", "PAUSE", "S0", "test")
        v1 = svc.reader_version()
        self.assertNotEqual(v0, v1)
        self.s.log_audit(category="DAILY_NEWS_SYNC", severity="INFO", message="ok", details={"scrape_errors": 0})
        v2 = svc.reader_version()
        self.assertNotEqual(v1, v2)
        (self.s.live_dir / "membership_replay.json").write_text('{"summary":{}}', encoding="utf-8")
        v3 = svc.reader_version()
        self.assertNotEqual(v2, v3)
