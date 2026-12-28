"""Kiểm thử tải danh sách ứng viên từ tệp tham chiếu ngoài và tính tương thích gói phát lại."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pandas as pd

from src.data_collection.universe import (
    CANDIDATE_POOL,
    UNIVERSE_PATH,
    load_candidate_metadata,
    load_candidate_pool,
)
from src.radar.research import export_zip
from src.settings import PROJECT

EXPECTED_POOL = {
    "Ngân hàng": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "ACB", "STB"],
    "Bất động sản": ["VHM", "VIC", "NVL", "KDH", "NLG", "PDR", "DIG", "DXG"],
    "Chứng khoán": ["SSI", "VND", "VCI", "HCM", "SHS", "MBS", "FTS", "VIX"],
    "Thép & Vật liệu": ["HPG", "HSG", "NKG", "HT1", "BCC", "KSB", "PLC"],
    "Bán lẻ": ["MWG", "PNJ", "FRT", "DGW", "PET", "HAX", "MSN", "AST"],
    "Công nghệ": ["FPT", "CMG", "ELC", "CTR", "ITD", "SGT", "VGI", "ICT"],
}


class UniverseConfigTest(unittest.TestCase):
    def test_candidate_pool_matches_frozen_reference(self):
        self.assertTrue(UNIVERSE_PATH.is_file())
        self.assertEqual(CANDIDATE_POOL, EXPECTED_POOL)
        all_tickers = [t for members in CANDIDATE_POOL.values() for t in members]
        self.assertEqual(len(all_tickers), 47)
        self.assertEqual(len(set(all_tickers)), 47)

    def test_metadata_matches_icb_and_selected_cohorts(self):
        rows = load_candidate_metadata()
        self.assertEqual(len(rows), 47)
        meta = pd.DataFrame(rows).set_index("ticker", verify_integrity=True)
        icb = pd.read_csv(PROJECT / "data/reference/icb.csv", dtype=str).set_index("ticker")
        self.assertEqual(set(meta.index), set(icb.index))
        self.assertTrue(meta["icb_code2"].equals(icb.loc[meta.index, "icbCode2"]))
        self.assertTrue(meta["exchange_2019"].isin({"HOSE", "HNX", "UPCoM", "NOT_LISTED"}).all())
        self.assertTrue(meta["listed_before_2020"].isin({"true", "false"}).all())
        self.assertEqual(meta.loc[meta["listed_before_2020"] == "false"].index.tolist(), ["ICT"])

        for path in (
            PROJECT / "data/reference/study_tickers.csv",
            PROJECT / "data/preperiod/processed/selected_30_tickers.csv",
        ):
            selected = pd.read_csv(path)
            self.assertTrue(selected["ticker"].isin(meta.index).all())
            self.assertTrue(selected["sector"].eq(selected["ticker"].map(meta["sector"])).all())

    def test_custom_csv_and_validation_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "custom.csv"
            good.write_text("ticker,sector,note\nfpt,Công nghệ,HOSE\nvcb,Ngân hàng,HOSE\n", encoding="utf-8")
            self.assertEqual(load_candidate_pool(good), {"Công nghệ": ["FPT"], "Ngân hàng": ["VCB"]})

            dup = root / "dup.csv"
            dup.write_text("ticker,sector\nFPT,Công nghệ\nfpt,Bán lẻ\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Trùng mã"):
                load_candidate_pool(dup)

            bad_cols = root / "bad_cols.csv"
            bad_cols.write_text("symbol,group\nFPT,Tech\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "thiếu cột"):
                load_candidate_pool(bad_cols)

            empty = root / "empty.csv"
            empty.write_text("ticker,sector\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rỗng"):
                load_candidate_pool(empty)

    def test_release_zip_includes_candidate_universe(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "release.zip"
            export_zip(archive)
            with ZipFile(archive) as zf:
                names = set(zf.namelist())
            self.assertIn("VieVolatility/data/reference/candidate_universe.csv", names)
            self.assertIn("VieVolatility/pipeline.toml", names)
            self.assertIn("VieVolatility/requirements/demo.txt", names)
            self.assertNotIn("VieVolatility/.env", names)
            self.assertFalse(any("/data/live/" in name for name in names))
            self.assertNotIn("VieVolatility/src/radar/cli.py", names)
