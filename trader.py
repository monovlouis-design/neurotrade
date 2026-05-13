"""
NeuroTrade Pro - Main Trading Loop
Orchestre: MarketData → Features → Models → Risk → Execution

COMMENT LANCER:
    python trader.py
    python trader.py --live --api-key KEY --api-secret SECRET
    python trader.py --symbols BTCUSDT ETHUSDT --balance 5000
"""

import asyncio
import argparse
import os
import sys

# ── Ajoute le dossier courant au path pour que les imports marchent ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from market_data import MarketDataEngine, CandleBuffer, Candle
from features    import FeatureEngine, atr
from models      import DeepLOBModel, PPOAgent, SignalCombiner, Experience
from risk        import RiskEngine
from execution   import BinanceEngine


# ════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════
DEFAULT_SYMBOLS    = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
DEFAULT_TIMEFRAMES = ["1h", "4h", "1d"]
PRIMARY_TF         = "4h"     # timeframe principal pour les signaux


# ════════════════════════════════════════════════════
# NEUROTRADE PRO
# ════════════════════════════════════════════════════
class NeuroTrader:

    def __init__(
        self,
        symbols:         list  = None,
        paper_mode:      bool  = True,
        api_key:         str   = "",
        api_secret:      str   = "",
        initial_balance: float = 10000.0,
    ):
        self.symbols    = symbols or DEFAULT_SYMBOLS
        self.paper_mode = paper_mode

        # ── Composants core ──────────────────────────
        self.market    = MarketDataEngine(self.symbols, DEFAULT_TIMEFRAMES)
        self.feat_eng  = FeatureEngine()
        self.deeplob   = DeepLOBModel(input_dim=32)
        self.ppo       = PPOAgent(state_dim=32)
        self.combiner  = SignalCombiner(ppo_weight=0.5, deeplob_weight=0.5)
        self.risk      = RiskEngine(initial_balance=initial_balance)
        self.execution = BinanceEngine(
            api_key=api_key,
            api_secret=api_secret,
            paper_mode=paper_mode,
        )

        # ── État interne ──────────────────────────────
        self._prev_features: dict = {}
        self._prev_actions:  dict = {}
        self._bar_count:     int  = 0
        self._running:       bool = False

        # ── Charger modèles sauvegardés si disponibles ─
        os.makedirs("models", exist_ok=True)
        self.ppo.load("models/ppo.json")
        self.deeplob.load("models/deeplob.json")

        # ── Connecter le callback candle ─────────────
        self.market.on_candle(self._on_candle)

    # ─────────────────────────────────────────────────
    # CALLBACK PRINCIPAL : déclenché à chaque bougie fermée
    # ─────────────────────────────────────────────────
    async def _on_candle(
        self,
        symbol:   str,
        interval: str,
        candle:   Candle,
        buf:      CandleBuffer,
    ):
        # On n'agit que sur le timeframe principal
        if interval != PRIMARY_TF:
            return

        # 1. Construire les features
        ob       = self.market.order_books.get(symbol.lower())
        features = self.feat_eng.build(buf, ob)
        if features is None:
            return   # pas assez de données (< 30 bougies)

        price    = candle.close
        atr_val  = atr(buf.highs(), buf.lows(), buf.closes(), period=14)

        # 2. Générer les signaux
        ppo_action, ppo_conf = self.ppo.act(features)
        lob_action, lob_conf = self.deeplob.predict_signal(features)
        final_action, conf   = self.combiner.combine(
            ppo_action, ppo_conf,
            lob_action, lob_conf,
        )

        # 3. Fermer la position si le signal s'inverse
        if symbol in self.risk.positions:
            pos = self.risk.positions[symbol]
            if final_action != 0 and final_action != pos.side:
                pnl = self.risk.close_position(symbol, price, "SIGNAL_FLIP")
                # Contre-ordre sur l'exchange
                if pos.side == 1:
                    await self.execution.market_sell(symbol, pos.size)
                else:
                    await self.execution.market_buy(symbol, pos.size)

        # 4. Ouvrir une nouvelle position
        if symbol not in self.risk.positions and final_action != 0:
            size, sl_dist, tp_dist = self.risk.compute_position_size(
                symbol, price, atr_val, confidence=conf
            )
            if size > 0:
                pos = self.risk.open_position(
                    symbol, final_action, price, size, sl_dist, tp_dist
                )
                if pos:
                    if final_action == 1:
                        await self.execution.market_buy(symbol, size)
                    else:
                        await self.execution.market_sell(symbol, size)

        # 5. Mise à jour des stops sur toutes les positions
        live_prices = {
            s: self.market.order_books[s.lower()].mid_price()
            for s in self.symbols
            if self.market.order_books.get(s.lower())
            and self.market.order_books[s.lower()].mid_price() > 0
        }
        self.risk.update_positions(live_prices)

        # 6. Apprentissage RL (experience replay)
        if symbol in self._prev_features and self._bar_count > 1:
            reward = self._compute_reward(symbol)
            exp = Experience(
                state      = self._prev_features[symbol],
                action     = self._prev_actions.get(symbol, 0),
                reward     = reward,
                next_state = features,
                done       = False,
            )
            self.ppo.store(exp)
            self.deeplob.online_update(features, reward)
            self.ppo.update(batch_size=64)

        self._prev_features[symbol] = features
        self._prev_actions[symbol]  = final_action
        self._bar_count            += 1

        # 7. Log
        stats    = self.risk.stats()
        sign     = "▲" if final_action == 1 else ("▼" if final_action == -1 else "─")
        print(
            f"[{symbol}][{interval}]  "
            f"px={price:.2f}  {sign} conf={conf:.2f}  "
            f"bal=${stats['balance']:.2f}  "
            f"dd={stats['drawdown_pct']:.1f}%  "
            f"wr={stats['win_rate']:.1f}%  "
            f"sh={stats['sharpe']:.3f}  "
            f"pos={stats['open_positions']}"
        )

        # 8. Sauvegarde périodique des modèles (tous les 50 bars)
        if self._bar_count % 50 == 0:
            self.ppo.save("models/ppo.json")
            self.deeplob.save("models/deeplob.json")
            print(f"[Trader] Models saved  (bar #{self._bar_count})")

    # ─────────────────────────────────────────────────
    def _compute_reward(self, symbol: str) -> float:
        """Récompense = P&L non réalisé en % (× 100)"""
        if symbol in self.risk.positions:
            return float(self.risk.positions[symbol].unrealized_pct * 100)
        return 0.0

    # ─────────────────────────────────────────────────
    # RUN / STOP
    # ─────────────────────────────────────────────────
    async def run(self):
        print("\n" + "=" * 55)
        print("  ⚡  NEUROTRADE PRO")
        print(f"  Symbols    : {self.symbols}")
        print(f"  Timeframes : {DEFAULT_TIMEFRAMES}  →  Primary: {PRIMARY_TF}")
        print(f"  Mode       : {'📄 PAPER' if self.paper_mode else '🔴 LIVE'}")
        print(f"  PPO steps  : {self.ppo.step_count}")
        print(f"  LOB steps  : {self.deeplob.trained_steps}")
        print("=" * 55 + "\n")

        await self.execution.start()
        await self.market.initialize()

        self._running = True
        try:
            await self.market.stream()
        except KeyboardInterrupt:
            print("\n[Trader] Arrêt demandé...")
        finally:
            await self.stop()

    async def stop(self):
        self._running = False
        await self.market.stop()
        await self.execution.stop()

        self.ppo.save("models/ppo.json")
        self.deeplob.save("models/deeplob.json")

        print("\n[Trader] Système arrêté. Stats finales :")
        stats = self.risk.stats()
        for k, v in stats.items():
            print(f"  {k:22s}: {v}")


# ════════════════════════════════════════════════════
# POINT D'ENTRÉE
# ════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(description="NeuroTrade Pro")
    p.add_argument("--live",       action="store_true",
                   help="Active le trading réel (défaut: paper)")
    p.add_argument("--api-key",    default=os.getenv("BINANCE_API_KEY", ""),
                   help="Clé API Binance")
    p.add_argument("--api-secret", default=os.getenv("BINANCE_API_SECRET", ""),
                   help="Secret API Binance")
    p.add_argument("--balance",    type=float, default=10000.0,
                   help="Capital initial (défaut: 10000)")
    p.add_argument("--symbols",    nargs="+",  default=DEFAULT_SYMBOLS,
                   help="Paires à trader")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    trader = NeuroTrader(
        symbols         = args.symbols,
        paper_mode      = not args.live,
        api_key         = args.api_key,
        api_secret      = args.api_secret,
        initial_balance = args.balance,
    )

    asyncio.run(trader.run())
