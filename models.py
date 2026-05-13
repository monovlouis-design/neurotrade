"""
NeuroTrade Pro - ML Models
DeepLOB + PPO Agent + Signal Combiner
"""

import numpy as np
import json
import os
from collections import deque
from typing import Tuple, List, Optional


# ═══════════════════════════════════════════
# DEEP LOB
# ═══════════════════════════════════════════
class DeepLOBModel:
    """
    Réseau neuronal simplifié (3 couches).
    En production: remplacer par PyTorch + ONNX.
    """

    def __init__(self, input_dim: int = 32):
        self.input_dim    = input_dim
        self.trained_steps = 0
        np.random.seed(42)
        self.W1 = np.random.randn(input_dim, 64) * 0.1
        self.b1 = np.zeros(64)
        self.W2 = np.random.randn(64, 32) * 0.1
        self.b2 = np.zeros(32)
        self.W3 = np.random.randn(32, 3) * 0.1   # [short, neutral, long]
        self.b3 = np.zeros(3)

    def _relu(self, x):     return np.maximum(0, x)

    def _softmax(self, x):
        ex = np.exp(x - np.max(x))
        return ex / (ex.sum() + 1e-9)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h1 = self._relu(x @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        return self._softmax(h2 @ self.W3 + self.b3)

    def predict_signal(self, x: np.ndarray) -> Tuple[int, float]:
        """Retourne (action, confidence)  action ∈ {-1, 0, 1}"""
        probs      = self.forward(x)
        action_idx = int(np.argmax(probs))
        confidence = float(probs[action_idx])
        return action_idx - 1, confidence

    def online_update(self, x: np.ndarray, reward: float, lr: float = 0.001):
        probs      = self.forward(x)
        action_idx = int(np.argmax(probs))
        grad       = -reward * probs
        grad[action_idx] += reward
        h1 = self._relu(x @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        self.W3 -= lr * np.outer(h2, grad)
        self.trained_steps += 1

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "W1": self.W1.tolist(), "b1": self.b1.tolist(),
                "W2": self.W2.tolist(), "b2": self.b2.tolist(),
                "W3": self.W3.tolist(), "b3": self.b3.tolist(),
                "trained_steps": self.trained_steps
            }, f)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as f:
            d = json.load(f)
        self.W1 = np.array(d["W1"]); self.b1 = np.array(d["b1"])
        self.W2 = np.array(d["W2"]); self.b2 = np.array(d["b2"])
        self.W3 = np.array(d["W3"]); self.b3 = np.array(d["b3"])
        self.trained_steps = d.get("trained_steps", 0)
        return True


# ═══════════════════════════════════════════
# PPO AGENT
# ═══════════════════════════════════════════
class Experience:
    def __init__(self, state, action, reward, next_state, done=False):
        self.state      = state
        self.action     = action
        self.reward     = reward
        self.next_state = next_state
        self.done       = done


class PPOAgent:
    """
    PPO simplifié avec:
    - Replay buffer
    - Epsilon-greedy exploration
    - Value function baseline
    - Clipped policy gradient
    """

    def __init__(self, state_dim: int = 32, epsilon: float = 0.15):
        self.state_dim   = state_dim
        self.epsilon     = epsilon
        self.epsilon_min = 0.02
        self.epsilon_decay = 0.9995
        self.gamma       = 0.99
        self.clip_ratio  = 0.2
        self.lr          = 0.0003
        self.step_count  = 0

        np.random.seed(0)
        self.W_policy = np.random.randn(state_dim, 3) * 0.05
        self.b_policy = np.zeros(3)
        self.W_value  = np.random.randn(state_dim, 1) * 0.05
        self.b_value  = np.zeros(1)

        self.buffer: deque = deque(maxlen=2000)

    def _policy(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self.W_policy + self.b_policy
        ex     = np.exp(logits - np.max(logits))
        return ex / (ex.sum() + 1e-9)

    def _value(self, state: np.ndarray) -> float:
        return float(state @ self.W_value + self.b_value)

    def act(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float]:
        """Retourne (action, confidence)  action ∈ {-1, 0, 1}"""
        if not deterministic and np.random.rand() < self.epsilon:
            return int(np.random.choice([-1, 0, 1])), 0.33

        probs = self._policy(state)
        idx   = int(np.argmax(probs)) if deterministic else int(np.random.choice(3, p=probs))
        return idx - 1, float(probs[idx])

    def store(self, exp: Experience):
        self.buffer.append(exp)

    def update(self, batch_size: int = 64) -> Optional[float]:
        if len(self.buffer) < batch_size:
            return None

        indices    = np.random.choice(len(self.buffer), batch_size, replace=False)
        total_loss = 0.0

        for exp in [self.buffer[i] for i in indices]:
            s   = exp.state
            a   = exp.action + 1          # [0,1,2]
            r   = exp.reward
            ns  = exp.next_state
            done = exp.done

            v_next    = self._value(ns) if not done else 0.0
            target    = r + self.gamma * v_next
            advantage = target - self._value(s)

            # Policy gradient
            probs = self._policy(s)
            grad  = -advantage * probs
            grad[a] += advantage
            grad  = np.clip(grad, -self.clip_ratio, self.clip_ratio)

            self.W_policy -= self.lr * np.outer(s, grad)
            self.b_policy -= self.lr * grad

            # Value network
            err = target - self._value(s)
            self.W_value -= self.lr * (-2 * err * s.reshape(-1, 1))
            self.b_value -= self.lr * (-2 * err)

            total_loss += abs(err)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.step_count += 1
        return total_loss / batch_size

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "W_policy": self.W_policy.tolist(),
                "b_policy": self.b_policy.tolist(),
                "W_value":  self.W_value.tolist(),
                "b_value":  self.b_value.tolist(),
                "epsilon":  self.epsilon,
                "step_count": self.step_count,
            }, f)
        print(f"[PPO] Saved → {path}")

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as f:
            d = json.load(f)
        self.W_policy   = np.array(d["W_policy"])
        self.b_policy   = np.array(d["b_policy"])
        self.W_value    = np.array(d["W_value"])
        self.b_value    = np.array(d["b_value"])
        self.epsilon    = d.get("epsilon", self.epsilon)
        self.step_count = d.get("step_count", 0)
        print(f"[PPO] Loaded from {path} (step {self.step_count})")
        return True


# ═══════════════════════════════════════════
# SIGNAL COMBINER
# ═══════════════════════════════════════════
class SignalCombiner:
    """
    Combine les signaux PPO + DeepLOB par pondération.
    Si la confiance combinée est trop faible → neutre.
    """

    def __init__(self, ppo_weight: float = 0.5, deeplob_weight: float = 0.5,
                 min_confidence: float = 0.45):
        self.ppo_weight     = ppo_weight
        self.deeplob_weight = deeplob_weight
        self.min_confidence = min_confidence

    def combine(self, ppo_action: int, ppo_conf: float,
                lob_action: int, lob_conf: float) -> Tuple[int, float]:
        """Retourne (action_final, confiance_finale)"""
        ppo_score = ppo_action * ppo_conf * self.ppo_weight
        lob_score = lob_action * lob_conf * self.deeplob_weight
        combined  = ppo_score + lob_score

        final_conf = abs(combined) / (self.ppo_weight + self.deeplob_weight)

        if final_conf < self.min_confidence:
            return 0, final_conf

        return (1 if combined > 0 else -1), final_conf
