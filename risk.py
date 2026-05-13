"""
NeuroTrade Pro - Risk Engine
VaR, CVaR, Kelly sizing, Drawdown, Trailing Stop
"""

import numpy as np
import time
from collections import deque
from typing import Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Position:
    symbol:        str
    side:          int       # 1=long, -1=short
    size:          float     # USDT
    entry_price:   float
    current_price: float = 0.0
    stop_loss:     float = 0.0
    take_profit:   float = 0.0
    open_time:     datetime = field(default_factory=datetime.utcnow)
    peak_price:    float = 0.0

    def __post_init__(self):
        self.current_price = self.entry_price
        self.peak_price    = self.entry_price

    @property
    def unrealized_pnl(self) -> float:
        return self.side * (self.current_price - self.entry_price) / self.entry_price * self.size

    @property
    def unrealized_pct(self) -> float:
        return self.side * (self.current_price - self.entry_price) / self.entry_price

    def update_price(self, price: float):
        self.current_price = price
        if self.side == 1:
            self.peak_price = max(self.peak_price, price)
        else:
            self.peak_price = min(self.peak_price, price)

    def trailing_stop_hit(self, trail_pct: float = 0.04) -> bool:
        if self.side == 1:
            return self.current_price < self.peak_price * (1 - trail_pct)
        return self.current_price > self.peak_price * (1 + trail_pct)

    def stop_loss_hit(self) -> bool:
        if self.stop_loss == 0:
            return False
        return self.current_price <= self.stop_loss if self.side == 1 else self.current_price >= self.stop_loss

    def take_profit_hit(self) -> bool:
        if self.take_profit == 0:
            return False
        return self.current_price >= self.take_profit if self.side == 1 else self.current_price <= self.take_profit


class RiskEngine:
    """
    Gestion du risque complète :
    Kelly Criterion, VaR/CVaR, Max Drawdown, Trailing Stop
    """

    def __init__(
        self,
        initial_balance:   float = 10000.0,
        max_risk_per_trade: float = 0.02,    # 2% par trade
        max_drawdown_pct:   float = 0.15,    # 15% → halt
        max_exposure_pct:   float = 0.30,    # 30% max exposition totale
        max_positions:      int   = 4,
    ):
        self.balance          = initial_balance
        self.initial_balance  = initial_balance
        self.peak_balance     = initial_balance
        self.max_risk_per_trade = max_risk_per_trade
        self.max_drawdown_pct = max_drawdown_pct
        self.max_exposure_pct = max_exposure_pct
        self.max_positions    = max_positions

        self.pnl_history:     deque = deque(maxlen=1000)
        self.balance_history: deque = deque(maxlen=1000)
        self.positions: dict  = {}
        self.trade_count      = 0
        self.win_count        = 0
        self.total_fees       = 0.0
        self.trading_halted   = False
        self.halt_reason      = ""

    # ── Sizing ────────────────────────────────────────
    def compute_position_size(
        self,
        symbol: str,
        price: float,
        atr_value: float,
        confidence: float = 0.5,
        atr_multiplier: float = 2.0,
    ) -> Tuple[float, float, float]:
        """Retourne (size_usdt, stop_distance, take_profit_distance)"""
        if self.trading_halted:
            return 0.0, 0.0, 0.0

        risk_amount   = self.balance * self.max_risk_per_trade * confidence
        stop_distance = max(atr_value * atr_multiplier, price * 0.01)
        stop_pct      = stop_distance / price
        size          = risk_amount / stop_pct

        max_size = self.balance * self.max_exposure_pct / max(1, len(self.positions) + 1)
        size     = min(size, max_size)

        return round(size, 2), stop_distance, stop_distance * 2

    # ── Validation ────────────────────────────────────
    def can_open(self, symbol: str) -> Tuple[bool, str]:
        if self.trading_halted:
            return False, f"Halted: {self.halt_reason}"
        if symbol in self.positions:
            return False, "Already in position"
        if len(self.positions) >= self.max_positions:
            return False, "Max positions reached"
        total_exp = sum(p.size for p in self.positions.values())
        if total_exp / (self.balance + 1e-9) > self.max_exposure_pct:
            return False, "Max exposure reached"
        dd = self._drawdown()
        if dd > self.max_drawdown_pct:
            self._halt(f"Drawdown {dd:.1%}")
            return False, self.halt_reason
        return True, ""

    # ── Open / Close ──────────────────────────────────
    def open_position(
        self,
        symbol: str,
        side: int,
        price: float,
        size: float,
        stop_distance: float,
        tp_distance: float,
    ) -> Optional[Position]:
        ok, reason = self.can_open(symbol)
        if not ok:
            print(f"[Risk] Cannot open {symbol}: {reason}")
            return None

        sl = price - side * stop_distance
        tp = price + side * tp_distance

        pos = Position(
            symbol=symbol, side=side, size=size,
            entry_price=price, stop_loss=sl, take_profit=tp
        )
        self.positions[symbol] = pos
        self.trade_count += 1
        side_str = "LONG" if side == 1 else "SHORT"
        print(f"[Risk] Opened {side_str} {symbol}  size=${size:.2f}  @{price:.4f}  SL={sl:.4f}  TP={tp:.4f}")
        return pos

    def update_positions(self, prices: dict) -> list:
        """Met à jour les prix, retourne la liste des symbols fermés."""
        closed = []
        for symbol, pos in list(self.positions.items()):
            price = prices.get(symbol, pos.current_price)
            pos.update_price(price)
            reason = None
            if pos.stop_loss_hit():
                reason = "STOP_LOSS"
            elif pos.take_profit_hit():
                reason = "TAKE_PROFIT"
            elif pos.trailing_stop_hit(trail_pct=0.04):
                reason = "TRAILING_STOP"
            if reason:
                self.close_position(symbol, price, reason)
                closed.append(symbol)
        return closed

    def close_position(self, symbol: str, price: float, reason: str = "SIGNAL") -> float:
        if symbol not in self.positions:
            return 0.0
        pos     = self.positions.pop(symbol)
        pnl     = pos.unrealized_pnl
        fee     = pos.size * 0.001          # 0.1%
        net_pnl = pnl - fee

        self.total_fees  += fee
        self.balance     += net_pnl
        self.peak_balance = max(self.peak_balance, self.balance)
        self.pnl_history.append(net_pnl)
        self.balance_history.append(self.balance)

        if net_pnl > 0:
            self.win_count += 1

        sign = "+" if net_pnl >= 0 else ""
        print(f"[Risk] Closed {symbol} [{reason}]  PnL={sign}{net_pnl:.2f}  Balance=${self.balance:.2f}")
        return net_pnl

    # ── Metrics ───────────────────────────────────────
    def _drawdown(self) -> float:
        return (self.peak_balance - self.balance) / (self.peak_balance + 1e-9)

    def var(self, confidence: float = 0.95) -> float:
        if len(self.pnl_history) < 20:
            return 0.0
        return float(np.percentile(list(self.pnl_history), (1 - confidence) * 100))

    def cvar(self, confidence: float = 0.95) -> float:
        v    = self.var(confidence)
        tail = [x for x in self.pnl_history if x <= v]
        return float(np.mean(tail)) if tail else 0.0

    def sharpe(self) -> float:
        if len(self.pnl_history) < 10:
            return 0.0
        arr = np.array(list(self.pnl_history))
        std = np.std(arr)
        return float(np.mean(arr) / std * np.sqrt(252)) if std > 0 else 0.0

    def win_rate(self) -> float:
        closed = len(self.pnl_history)
        return self.win_count / closed if closed > 0 else 0.0

    def profit_factor(self) -> float:
        pnls   = list(self.pnl_history)
        gains  = sum(p for p in pnls if p > 0)
        losses = sum(abs(p) for p in pnls if p < 0)
        return gains / (losses + 1e-9)

    def stats(self) -> dict:
        return {
            "balance":        round(self.balance, 2),
            "peak_balance":   round(self.peak_balance, 2),
            "drawdown_pct":   round(self._drawdown() * 100, 2),
            "total_pnl":      round(self.balance - self.initial_balance, 2),
            "total_pnl_pct":  round((self.balance / self.initial_balance - 1) * 100, 2),
            "trade_count":    self.trade_count,
            "win_rate":       round(self.win_rate() * 100, 2),
            "sharpe":         round(self.sharpe(), 3),
            "var_95":         round(self.var(), 2),
            "cvar_95":        round(self.cvar(), 2),
            "profit_factor":  round(self.profit_factor(), 3),
            "total_fees":     round(self.total_fees, 2),
            "open_positions": len(self.positions),
            "trading_halted": self.trading_halted,
        }

    def _halt(self, reason: str):
        self.trading_halted = True
        self.halt_reason    = reason
        print(f"[Risk] ⚠️  TRADING HALTED: {reason}")

    def resume(self):
        self.trading_halted = False
        self.halt_reason    = ""
        print("[Risk] Trading resumed.")
