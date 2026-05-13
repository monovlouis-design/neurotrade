"""
NeuroTrade Pro - Market Data Engine
Binance WebSocket + REST API
"""

import asyncio
import aiohttp
import json
import time
from collections import deque
from typing import Dict, List, Optional, Callable
import numpy as np


BINANCE_WS_URL  = "wss://stream.binance.com:9443/stream"
BINANCE_REST_URL = "https://api.binance.com"


class Candle:
    def __init__(self, data: dict):
        self.symbol     = data["symbol"]
        self.open_time  = data["open_time"]
        self.open       = float(data["open"])
        self.high       = float(data["high"])
        self.low        = float(data["low"])
        self.close      = float(data["close"])
        self.volume     = float(data["volume"])
        self.close_time = data["close_time"]
        self.is_closed  = data.get("is_closed", True)

    def to_array(self):
        return np.array([self.open, self.high, self.low, self.close, self.volume])


class OrderBook:
    def __init__(self, depth: int = 20):
        self.bids: List = []
        self.asks: List = []
        self.depth = depth
        self.last_update = 0

    def update(self, bids: List, asks: List):
        self.bids = sorted(bids, key=lambda x: float(x[0]), reverse=True)[:self.depth]
        self.asks = sorted(asks, key=lambda x: float(x[0]))[:self.depth]
        self.last_update = time.time()

    def mid_price(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return (float(self.bids[0][0]) + float(self.asks[0][0])) / 2

    def spread(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return float(self.asks[0][0]) - float(self.bids[0][0])

    def imbalance(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        bid_vol = sum(float(b[1]) for b in self.bids[:5])
        ask_vol = sum(float(a[1]) for a in self.asks[:5])
        total   = bid_vol + ask_vol
        return (bid_vol - ask_vol) / total if total > 0 else 0.0

    def weighted_mid(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        bbq = float(self.bids[0][1])
        abq = float(self.asks[0][1])
        total = bbq + abq
        if total == 0:
            return self.mid_price()
        return (float(self.bids[0][0]) * abq + float(self.asks[0][0]) * bbq) / total


class CandleBuffer:
    def __init__(self, maxlen: int = 500):
        self.candles: deque = deque(maxlen=maxlen)

    def add(self, candle: Candle):
        self.candles.append(candle)

    def to_numpy(self) -> np.ndarray:
        if not self.candles:
            return np.empty((0, 5))
        return np.array([c.to_array() for c in self.candles])

    def closes(self)  -> np.ndarray: return self.to_numpy()[:, 3]
    def volumes(self) -> np.ndarray: return self.to_numpy()[:, 4]
    def highs(self)   -> np.ndarray: return self.to_numpy()[:, 1]
    def lows(self)    -> np.ndarray: return self.to_numpy()[:, 2]

    def __len__(self): return len(self.candles)


class MarketDataEngine:
    def __init__(self, symbols: List[str], timeframes: List[str]):
        self.symbols   = [s.lower() for s in symbols]
        self.timeframes = timeframes
        self.candle_buffers: Dict[str, Dict[str, CandleBuffer]] = {
            s: {tf: CandleBuffer() for tf in timeframes}
            for s in self.symbols
        }
        self.order_books: Dict[str, OrderBook] = {s: OrderBook() for s in self.symbols}
        self.callbacks: List[Callable] = []
        self._running = False
        self._session: Optional[aiohttp.ClientSession] = None

    def on_candle(self, callback: Callable):
        self.callbacks.append(callback)

    async def _fetch_historical(self, symbol: str, interval: str, limit: int = 500):
        url    = f"{BINANCE_REST_URL}/api/v3/klines"
        params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        async with self._session.get(url, params=params) as resp:
            data = await resp.json()
            buf  = self.candle_buffers[symbol.lower()][interval]
            for k in data:
                candle = Candle({
                    "symbol": symbol, "open_time": k[0],
                    "open": k[1], "high": k[2], "low": k[3],
                    "close": k[4], "volume": k[5],
                    "close_time": k[6], "is_closed": True
                })
                buf.add(candle)
        print(f"[MarketData] Loaded {limit} candles for {symbol} {interval}")

    async def _fetch_orderbook(self, symbol: str):
        url    = f"{BINANCE_REST_URL}/api/v3/depth"
        params = {"symbol": symbol.upper(), "limit": 20}
        async with self._session.get(url, params=params) as resp:
            data = await resp.json()
            self.order_books[symbol.lower()].update(data["bids"], data["asks"])

    async def initialize(self):
        self._session = aiohttp.ClientSession()
        tasks = []
        for symbol in self.symbols:
            for tf in self.timeframes:
                tasks.append(self._fetch_historical(symbol, tf))
            tasks.append(self._fetch_orderbook(symbol))
        await asyncio.gather(*tasks)
        print(f"[MarketData] Ready: {len(self.symbols)} symbols x {len(self.timeframes)} timeframes")

    async def _handle_kline(self, msg: dict):
        k        = msg["data"]["k"]
        symbol   = msg["data"]["s"].lower()
        interval = k["i"]
        candle   = Candle({
            "symbol": symbol, "open_time": k["t"],
            "open": k["o"], "high": k["h"], "low": k["l"],
            "close": k["c"], "volume": k["v"],
            "close_time": k["T"], "is_closed": k["x"]
        })
        if interval in self.candle_buffers.get(symbol, {}):
            self.candle_buffers[symbol][interval].add(candle)
            if candle.is_closed:
                for cb in self.callbacks:
                    await cb(symbol, interval, candle, self.candle_buffers[symbol][interval])

    async def _handle_depth(self, msg: dict):
        symbol = msg["stream"].split("@")[0]
        data   = msg["data"]
        self.order_books[symbol].update(data["bids"], data["asks"])

    async def stream(self):
        streams = []
        for s in self.symbols:
            for tf in self.timeframes:
                streams.append(f"{s}@kline_{tf}")
            streams.append(f"{s}@depth20@1000ms")

        url = f"{BINANCE_WS_URL}?streams={'/'.join(streams)}"
        self._running = True
        while self._running:
            try:
                async with self._session.ws_connect(url) as ws:
                    print(f"[MarketData] WebSocket connected ({len(streams)} streams)")
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data)
                            stream_name = data.get("stream", "")
                            if "kline" in stream_name:
                                await self._handle_kline(data)
                            elif "depth" in stream_name:
                                await self._handle_depth(data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
            except Exception as e:
                print(f"[MarketData] WS error: {e} — reconnecting in 3s")
                await asyncio.sleep(3)

    async def stop(self):
        self._running = False
        if self._session:
            await self._session.close()
