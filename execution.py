"""
NeuroTrade Pro - Execution Engine
Binance REST API + Paper Trading
"""

import asyncio
import aiohttp
import hmac
import hashlib
import time
import json
from typing import Optional, Dict
from urllib.parse import urlencode


BINANCE_REST    = "https://api.binance.com"
BINANCE_TESTNET = "https://testnet.binance.vision"


class OrderResult:
    def __init__(self, data: dict):
        self.order_id  = data.get("orderId", data.get("id", "paper"))
        self.symbol    = data.get("symbol", "")
        self.side      = data.get("side", "")
        self.qty       = float(data.get("executedQty", data.get("qty", 0)))
        self.price     = float(data.get("price", data.get("fill_price", 0)))
        self.status    = data.get("status", "FILLED")
        self.timestamp = data.get("transactTime", int(time.time() * 1000))
        self.paper     = data.get("paper", False)

    def __repr__(self):
        tag = "[PAPER] " if self.paper else ""
        return f"{tag}Order({self.symbol} {self.side} {self.qty:.6f} @ {self.price:.4f} [{self.status}])"


class PaperEngine:
    """Simule des ordres avec slippage réaliste."""

    def __init__(self):
        self._id = 1000

    def market_order(self, symbol: str, side: str, qty: float, price: float) -> OrderResult:
        slippage   = 0.0003
        fill_price = price * (1 + slippage) if side == "BUY" else price * (1 - slippage)
        fee        = fill_price * qty * 0.001
        self._id  += 1
        print(f"[Paper] {side} {qty:.6f} {symbol} @ {fill_price:.4f}  fee={fee:.4f}")
        return OrderResult({
            "id": self._id, "orderId": self._id,
            "symbol": symbol, "side": side, "type": "MARKET",
            "qty": qty, "executedQty": qty,
            "price": round(fill_price, 6), "fill_price": round(fill_price, 6),
            "fee": round(fee, 6), "status": "FILLED",
            "transactTime": int(time.time() * 1000), "paper": True,
        })


class BinanceEngine:
    """
    Moteur d'exécution Binance.
    paper_mode=True  → simulation locale (aucun ordre réel)
    paper_mode=False → ordres réels via REST API
    """

    def __init__(
        self,
        api_key:    str  = "",
        api_secret: str  = "",
        paper_mode: bool = True,
        testnet:    bool = False,
    ):
        self.api_key    = api_key
        self.api_secret = api_secret
        self.paper_mode = paper_mode
        self.base_url   = BINANCE_TESTNET if testnet else BINANCE_REST
        self._session: Optional[aiohttp.ClientSession] = None
        self._paper     = PaperEngine()

        if paper_mode:
            print("[Execution] 📄 PAPER MODE — aucun ordre réel")
        elif testnet:
            print("[Execution] 🧪 TESTNET MODE")
        else:
            print("[Execution] 🔴 LIVE MODE — ordres réels activés")

    async def start(self):
        self._session = aiohttp.ClientSession(headers={
            "X-MBX-APIKEY": self.api_key
        })

    async def stop(self):
        if self._session:
            await self._session.close()

    def _sign(self, params: dict) -> dict:
        params["timestamp"] = int(time.time() * 1000)
        query = urlencode(params)
        sig   = hmac.new(self.api_secret.encode(), query.encode(), hashlib.sha256).hexdigest()
        params["signature"] = sig
        return params

    async def _get(self, endpoint: str, params: dict = None, signed: bool = False) -> dict:
        params = params or {}
        if signed:
            params = self._sign(params)
        async with self._session.get(f"{self.base_url}{endpoint}", params=params) as r:
            return await r.json()

    async def _post(self, endpoint: str, params: dict) -> dict:
        params = self._sign(params)
        async with self._session.post(f"{self.base_url}{endpoint}", params=params) as r:
            data = await r.json()
            if isinstance(data, dict) and "code" in data and data["code"] < 0:
                print(f"[Execution] ⚠️  API Error: {data}")
            return data

    async def get_price(self, symbol: str) -> float:
        data = await self._get("/api/v3/ticker/price", {"symbol": symbol})
        return float(data.get("price", 0))

    async def get_balance(self) -> Dict[str, float]:
        data = await self._get("/api/v3/account", signed=True)
        return {b["asset"]: float(b["free"])
                for b in data.get("balances", [])
                if float(b["free"]) > 0}

    async def _lot_size(self, symbol: str) -> dict:
        data = await self._get("/api/v3/exchangeInfo", {"symbol": symbol})
        for f in data.get("symbols", [{}])[0].get("filters", []):
            if f["filterType"] == "LOT_SIZE":
                return {"min": float(f["minQty"]),
                        "max": float(f["maxQty"]),
                        "step": float(f["stepSize"])}
        return {"min": 0.0001, "max": 999999, "step": 0.0001}

    def _round_qty(self, qty: float, step: float) -> float:
        if step == 0:
            return qty
        prec = len(str(step).rstrip("0").split(".")[-1]) if "." in str(step) else 0
        return round(round(qty / step) * step, prec)

    async def market_buy(self, symbol: str, usdt_amount: float) -> Optional[OrderResult]:
        price = await self.get_price(symbol)
        lot   = await self._lot_size(symbol)
        qty   = self._round_qty(usdt_amount / price, lot["step"])

        if qty < lot["min"]:
            print(f"[Execution] {symbol}: qty {qty} < min {lot['min']}")
            return None

        if self.paper_mode:
            return self._paper.market_order(symbol, "BUY", qty, price)

        return OrderResult(await self._post("/api/v3/order", {
            "symbol": symbol, "side": "BUY",
            "type": "MARKET", "quantity": qty,
        }))

    async def market_sell(self, symbol: str, usdt_amount: float) -> Optional[OrderResult]:
        price = await self.get_price(symbol)
        lot   = await self._lot_size(symbol)
        qty   = self._round_qty(usdt_amount / price, lot["step"])

        if qty < lot["min"]:
            print(f"[Execution] {symbol}: qty {qty} < min {lot['min']}")
            return None

        if self.paper_mode:
            return self._paper.market_order(symbol, "SELL", qty, price)

        return OrderResult(await self._post("/api/v3/order", {
            "symbol": symbol, "side": "SELL",
            "type": "MARKET", "quantity": qty,
        }))

    async def get_open_orders(self, symbol: str = None) -> list:
        params = {"symbol": symbol} if symbol else {}
        data   = await self._get("/api/v3/openOrders", params, signed=True)
        return data if isinstance(data, list) else []
