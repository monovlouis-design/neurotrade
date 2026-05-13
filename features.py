"""
NeuroTrade Pro - Feature Engineering
RSI, MACD, Bollinger, ATR, OBV, VWAP, Stochastic
"""

import numpy as np
from typing import Optional

# ── import absolu (pas de point devant) ──────────────
from market_data import CandleBuffer, OrderBook


def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    alpha  = 2 / (period + 1)
    result = np.zeros_like(arr)
    result[0] = arr[0]
    for i in range(1, len(arr)):
        result[i] = alpha * arr[i] + (1 - alpha) * result[i - 1]
    return result


def rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas   = np.diff(closes[-(period + 1):])
    gains    = np.where(deltas > 0, deltas, 0)
    losses   = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)
    if avg_loss == 0:
        return 100.0
    return 100 - (100 / (1 + avg_gain / avg_loss))


def macd(closes: np.ndarray, fast=12, slow=26, signal=9):
    if len(closes) < slow + signal:
        return 0.0, 0.0, 0.0
    ema_fast    = _ema(closes, fast)
    ema_slow    = _ema(closes, slow)
    macd_line   = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram   = macd_line - signal_line
    return macd_line[-1], signal_line[-1], histogram[-1]


def bollinger(closes: np.ndarray, period: int = 20, std_dev: float = 2.0):
    if len(closes) < period:
        c = closes[-1] if len(closes) > 0 else 0.0
        return c, c, c, 0.5
    window = closes[-period:]
    mid    = np.mean(window)
    std    = np.std(window)
    upper  = mid + std_dev * std
    lower  = mid - std_dev * std
    pct_b  = (closes[-1] - lower) / (upper - lower + 1e-9)
    return upper, mid, lower, float(np.clip(pct_b, 0, 1))


def atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 0.0
    h  = highs[-(period + 1):]
    l  = lows[-(period + 1):]
    c  = closes[-(period + 1):]
    tr = np.maximum(h[1:] - l[1:],
         np.maximum(np.abs(h[1:] - c[:-1]),
                    np.abs(l[1:] - c[:-1])))
    return float(np.mean(tr))


def obv(closes: np.ndarray, volumes: np.ndarray) -> float:
    if len(closes) < 2:
        return 0.0
    direction = np.sign(np.diff(closes[-50:]))
    vol = volumes[-49:] if len(volumes) >= 49 else volumes[1:]
    n   = min(len(direction), len(vol))
    return float(np.sum(direction[-n:] * vol[-n:]))


def vwap(highs, lows, closes, volumes) -> float:
    if len(closes) == 0:
        return 0.0
    typical  = (highs + lows + closes) / 3
    total_vol = np.sum(volumes)
    if total_vol == 0:
        return float(closes[-1])
    return float(np.sum(typical * volumes) / total_vol)


def momentum(closes: np.ndarray, period: int = 10) -> float:
    if len(closes) < period + 1:
        return 0.0
    return float((closes[-1] / closes[-(period + 1)] - 1) * 100)


def stochastic(highs, lows, closes, period: int = 14):
    if len(closes) < period:
        return 50.0, 50.0
    h = np.max(highs[-period:])
    l = np.min(lows[-period:])
    k = (closes[-1] - l) / (h - l + 1e-9) * 100
    return float(np.clip(k, 0, 100)), float(np.clip(k, 0, 100))


class FeatureEngine:
    """
    Construit un vecteur de 32 features normalisées
    à partir d'un CandleBuffer + OrderBook optionnel.
    """

    FEATURE_DIM = 32

    def build(self, buf: CandleBuffer, ob: Optional[OrderBook] = None) -> Optional[np.ndarray]:
        if len(buf) < 30:
            return None

        closes  = buf.closes()
        highs   = buf.highs()
        lows    = buf.lows()
        volumes = buf.volumes()
        price   = closes[-1]

        # Returns
        r1  = (closes[-1] / closes[-2]  - 1) if len(closes) >= 2  else 0.0
        r5  = (closes[-1] / closes[-6]  - 1) if len(closes) >= 6  else 0.0
        r10 = (closes[-1] / closes[-11] - 1) if len(closes) >= 11 else 0.0

        # RSI
        rsi_14 = rsi(closes, 14) / 100.0
        rsi_7  = rsi(closes,  7) / 100.0

        # MACD
        _, _, macd_hist = macd(closes)
        macd_norm = np.tanh(macd_hist / (price * 0.001 + 1e-9))

        # Bollinger
        bb_upper, bb_mid, bb_lower, bb_pct = bollinger(closes)
        bb_width = (bb_upper - bb_lower) / (bb_mid + 1e-9)

        # ATR
        atr_val  = atr(highs, lows, closes)
        atr_norm = atr_val / (price + 1e-9)

        # OBV
        obv_val  = obv(closes, volumes)
        obv_norm = np.tanh(obv_val / (np.mean(volumes[-20:]) * 20 + 1e-9))

        # VWAP
        vwap_val  = vwap(highs[-20:], lows[-20:], closes[-20:], volumes[-20:])
        vwap_diff = (price - vwap_val) / (price + 1e-9)

        # Momentum
        mom_10 = np.tanh(momentum(closes, 10) / 5.0)
        mom_5  = np.tanh(momentum(closes,  5) / 5.0)

        # Stochastic
        stoch_k, stoch_d = stochastic(highs, lows, closes)
        stoch_k /= 100.0
        stoch_d /= 100.0

        # Volume
        vol_ratio = volumes[-1] / (np.mean(volumes[-20:]) + 1e-9)
        vol_norm  = np.tanh(vol_ratio - 1)

        # Moving averages
        ma_50 = np.mean(closes[-50:]) if len(closes) >= 50 else np.mean(closes)
        ma_20 = np.mean(closes[-20:]) if len(closes) >= 20 else np.mean(closes)
        ma_cross      = np.tanh((ma_20 - ma_50)  / (price * 0.01 + 1e-9))
        price_vs_ma20 = np.tanh((price   - ma_20) / (price * 0.01 + 1e-9))
        price_vs_ma50 = np.tanh((price   - ma_50) / (price * 0.01 + 1e-9))

        # Candle pattern
        body      = abs(closes[-1] - closes[-2]) if len(closes) >= 2 else 0.0
        wick      = highs[-1] - lows[-1]
        body_ratio = body / (wick + 1e-9)
        direction  = np.sign(closes[-1] - closes[-2]) if len(closes) >= 2 else 0.0

        # Order Book
        ob_imbalance = ob.imbalance()   if ob else 0.0
        ob_spread    = ob.spread() / (price + 1e-9) if ob else 0.0
        ob_wmid_diff = (ob.weighted_mid() - price) / (price + 1e-9) if ob else 0.0

        features = np.array([
            r1, r5, r10,
            rsi_14, rsi_7,
            macd_norm,
            bb_pct, bb_width,
            atr_norm,
            obv_norm,
            vwap_diff,
            mom_10, mom_5,
            stoch_k, stoch_d,
            vol_norm, vol_ratio,
            ma_cross, price_vs_ma20, price_vs_ma50,
            body_ratio, direction,
            ob_imbalance, ob_spread, ob_wmid_diff,
            bb_upper / price - 1,
            bb_lower / price - 1,
            np.tanh(r1 * 20),
            float(len(closes)) / 500.0,
            stoch_k - stoch_d,
            rsi_14 - 0.5,
            macd_norm * 2,
        ], dtype=np.float32)

        features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
        features = np.clip(features, -5.0, 5.0)
        return features
