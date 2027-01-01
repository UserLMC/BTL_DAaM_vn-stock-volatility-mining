"""Offline checks for the HTTP boundary used by the post-market workflow."""
from datetime import datetime
import json
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

from src.radar import ingestion as market


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result.url = "https://provider.example/history"
    result._content = json.dumps(payload).encode()
    return result


def candles(price):
    return {
        "t": [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in ("2025-12-31", "2026-01-05")],
        "o": [price, price], "h": [price, price + 1], "l": [price, price - 1],
        "c": [price, price + .5], "v": [100, 250],
    }


class RadarMarketSourceTests(unittest.TestCase):
    end = datetime(2026, 1, 5, 16, tzinfo=market.ICT)

    @patch("src.radar.ingestion.atomic_write_parquet")
    def test_reject_missing_index_session_and_unobserved_day(self, write):
        store = Mock()
        store.is_bootstrapped.return_value = True
        day = "2026-12-29"
        base = pd.DataFrame([dict(trading_date=day, ticker="FPT", sector="IT", open=10, high=10,
                                  low=10, close=10, volume=100, is_imputed=False)])
        store.load_tickers.return_value = base[["ticker", "sector"]]
        store.load_ohlcv.return_value = store.load_vnindex.return_value = base
        for next_day, expected in [("2026-12-31", "thiếu phiên 2026-12-30"), ("2026-12-30", "giá thật")]:
            index = pd.concat([base, base.assign(trading_date=next_day)], ignore_index=True)
            with self.assertRaisesRegex(RuntimeError, expected):
                market.sync_market_data_incremental(
                    store, custom_fetcher=lambda tk, count: index if tk == "VNINDEX" else base)
            write.assert_not_called()

    @patch("src.radar.ingestion.sleep")
    @patch("src.radar.ingestion.requests.get")
    def test_total_news_outage_is_not_an_empty_news_day(self, get, sleep):
        store = Mock()
        store.load_tickers.return_value = pd.DataFrame([dict(ticker="FPT", sector="IT")])
        store.load_news.return_value = pd.DataFrame(columns=["ticker", "url"])
        get.return_value = response({}, 403)
        with self.assertRaisesRegex(RuntimeError, "TCBS và CafeF"):
            market.sync_news_incremental(store, max_pages_per_ticker=1)
        get.side_effect = [requests.Timeout(), response({"listActivityNews": []}), response({}, 403)]
        result = market.sync_news_incremental(store, max_pages_per_ticker=1)
        self.assertEqual(result["errors_by_source"], {"CafeF": 1})

    def test_vietcap_primary_preserves_vnd_and_sends_seconds(self):
        session = Mock()
        session.post.return_value = response([dict(candles(47000), symbol="FPT")])
        frame = market.fetch_vietcap_ohlcv(" fpt ", 35, self.end, session)
        self.assertEqual(session.post.call_args.kwargs["json"], {
            "symbols": ["FPT"], "to": int(self.end.timestamp()), "countBack": 35, "timeFrame": "ONE_DAY",
        })
        self.assertEqual(frame.iloc[0].close, 47000)
        self.assertEqual(frame.attrs["provider"], "vietcap")
        session.get.assert_not_called()

    def test_400_routes_index_and_stock_separately(self):
        for symbol, endpoint, price, expected in (
            ("VNINDEX", market.DNSE_INDEX_URL, 1600, 1600.5),
            ("FPT", market.DNSE_HISTORY_URL, 47, 47500),
        ):
            with self.subTest(symbol=symbol):
                session = Mock()
                session.post.return_value = response({"message": "Bad Request"}, 400)
                session.get.return_value = response(candles(price))
                with self.assertLogs(market.LOGGER, level="WARNING") as log:
                    frame = market.fetch_vietcap_ohlcv(symbol, 1, self.end, session)
                self.assertIn("HTTP 400", log.output[0])
                session.post.assert_called_once()
                self.assertEqual(session.get.call_args.args[0], endpoint)
                self.assertEqual(frame.trading_date.tolist(), ["2026-01-05"])
                self.assertEqual(frame.iloc[0].close, expected)
                self.assertEqual(frame.iloc[0].volume, 250)
                self.assertEqual(frame.attrs["provider"], "dnse")

    def test_timeout_or_broken_primary_uses_the_same_fallback(self):
        for bad in (requests.Timeout(), response([]), response([dict(candles(47), symbol="OTHER")]),
                    response([dict(candles(47), c=[1])])):
            session = Mock()
            session.post.side_effect = [bad]
            session.get.return_value = response(candles(47))
            with self.assertLogs(market.LOGGER, level="WARNING"):
                frame = market.fetch_vietcap_ohlcv("FPT", 40, self.end, session)
            self.assertEqual(frame.attrs["provider"], "dnse")

    def test_both_providers_fail_or_return_unusable_data(self):
        for bad in (response({}, 503), response({}), response(dict(candles(47), h=[1, 1]))):
            session = Mock()
            session.post.return_value = response({}, 400)
            session.get.return_value = bad
            with self.assertLogs(market.LOGGER, level="WARNING"), self.assertRaisesRegex(
                RuntimeError, "FPT.*Vietcap HTTP 400.*DNSE"
            ):
                market.fetch_vietcap_ohlcv("FPT", 35, self.end, session)

    @patch("src.radar.ingestion.atomic_write_parquet")
    @patch("src.radar.ingestion._build_http_session")
    def test_sync_marks_source_and_rejects_truncated_history_before_writing(self, factory, write):
        def history(ticker, price):
            return pd.DataFrame([dict(ticker=ticker, sector="sector", trading_date="2025-12-31",
                                      open=price, high=price, low=price, close=price, volume=100,
                                      is_imputed=False, data_source="vietcap")])

        store = Mock()
        store.is_bootstrapped.return_value = True
        store.load_vnindex.return_value = history("VNINDEX", 1600)
        store.load_ohlcv.return_value = history("FPT", 47000)
        store.load_tickers.return_value = pd.DataFrame([dict(ticker="FPT", sector="sector")])
        session = factory.return_value
        session.post.return_value = response({}, 400)
        session.get.side_effect = [response(candles(1600)), response(candles(47))]
        with self.assertLogs(market.LOGGER, level="WARNING"):
            result = market.sync_market_data_incremental(store)
        self.assertEqual(result["fallback_symbols"], ["FPT", "VNINDEX"])
        self.assertEqual(result["new_sessions"], 1)
        self.assertEqual(write.call_count, 2)
        for call in write.call_args_list:
            self.assertEqual(call.args[0].iloc[-1].data_source, "dnse_live")
        write.reset_mock()
        session.get.side_effect = [response(candles(1600)),
                                   response({k: v[-1:] for k, v in candles(47).items()})]
        with self.assertLogs(market.LOGGER, level="WARNING"), self.assertRaisesRegex(RuntimeError, "DNSE.*FPT"):
            market.sync_market_data_incremental(store)
        write.assert_not_called()
