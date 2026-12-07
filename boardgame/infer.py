"""학습된 정책을 PyTorch 없이 numpy로 돌린다 (시연 앱용).

policy.AgentPolicy.forward와 같은 계산이다. 가중치는 AgentPolicy.save()가 함께 쓰는 .npz를 읽는다.
배포 환경에 PyTorch(수백 MB)를 깔지 않아도 되도록 따로 둔다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import N_SECTORS, N_STOCKS, SECTOR_OF
from .engine import Game
from .obs import MOVE_PHASE, OBS_DIM, REBALANCE_PHASE, SQUARE_BASE, build_obs

_SECTOR = np.eye(N_SECTORS, dtype=np.float32)[SECTOR_OF]  # [N, 업종] 업종 표시


class NumpyPolicy:
    def __init__(self, w1, b1, w2, b2, z_bound: float = 3.0, u_bound: float = 4.0):
        self.w1, self.b1, self.w2, self.b2 = (np.asarray(a, dtype=np.float32) for a in (w1, b1, w2, b2))
        self.z_bound, self.u_bound = float(z_bound), float(u_bound)

    @staticmethod
    def load(path) -> "NumpyPolicy":
        d = np.load(Path(path))
        return NumpyPolicy(d["w1"], d["b1"], d["w2"], d["b2"], d["z_bound"], d["u_bound"])

    @staticmethod
    def untrained(hidden: int = 32) -> "NumpyPolicy":
        """학습 전 정책: 출력층이 0이라 조정은 동일 비중, 주식 칸은 10%."""
        d = OBS_DIM + N_SECTORS
        return NumpyPolicy(np.zeros((N_STOCKS, d, hidden)), np.zeros((N_STOCKS, hidden)),
                           np.zeros((N_STOCKS, hidden, 2)), np.zeros((N_STOCKS, 2)))

    def __call__(self, obs: np.ndarray):
        B = obs.shape[0]
        x = np.concatenate([np.broadcast_to(obs[:, None, :], (B, N_STOCKS, obs.shape[1])),
                            np.broadcast_to(_SECTOR, (B, N_STOCKS, N_SECTORS))], axis=-1)
        hid = np.tanh(np.einsum("bnd,ndh->bnh", x, self.w1) + self.b1)
        out = np.einsum("bnh,nho->bno", hid, self.w2) + self.b2
        return self.z_bound * np.tanh(out[..., 0]), self.u_bound * np.tanh(out[..., 1])


def _softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class NumpyAgent:
    """strategies.AgentStrategy(평가 모드)와 같은 행동을 numpy로."""

    def __init__(self, policy: NumpyPolicy, name: str = ""):
        self.policy, self.name = policy, name
        self.last_z: np.ndarray | None = None

    def square_target(self, game: Game, p: int, stock, mask):
        u = self.policy(build_obs(game, p, MOVE_PHASE))[1]
        u = u[np.arange(game.B), np.asarray(stock)].astype(np.float64)
        return 1.0 / (1.0 + np.exp(-(u + SQUARE_BASE)))

    def rebalance_weights(self, game: Game, p: int):
        z = self.policy(build_obs(game, p, REBALANCE_PHASE))[0].astype(np.float64)
        self.last_z = z
        return _softmax(z)
