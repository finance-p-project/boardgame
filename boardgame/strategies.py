"""세 전략과, 한 판을 진행하는 공통 루프."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .config import N_STOCKS, SQUARE_STOCK
from .engine import Game
from .obs import MOVE_PHASE, REBALANCE_PHASE, SQUARE_BASE, build_obs

if TYPE_CHECKING:  # PyTorch는 학습·평가 때만 필요하다 (시연 앱은 boardgame.infer를 쓴다)
    import torch

    from .policy import AgentPolicy


class EqualWeight:
    """① 동일 비중: 주식 칸에서는 그 종목을 10%로, 조정 기회에는 전 종목 10%씩."""
    name = "① 동일 비중"

    def square_target(self, game: Game, p: int, stock, mask):
        return np.full(game.B, 1.0 / N_STOCKS)

    def rebalance_weights(self, game: Game, p: int):
        return np.full((game.B, N_STOCKS), 1.0 / N_STOCKS)


class AgentStrategy:
    """②·③ 공통: 종목별 에이전트가 점수를 내고 softmax로 비중을 만든다.

    sample=True(학습)면 점수에 정규분포 탐색을 더하고 로그확률을 records에 쌓는다.
    평가·시연에서는 평균값을 그대로 쓴다.
    """

    def __init__(self, policy: AgentPolicy, name: str, sample: bool = False,
                 sigma: float = 0.5, generator: torch.Generator | None = None):
        import torch  # noqa: F401  (없으면 여기서 바로 알 수 있게)
        self.policy, self.name, self.sample, self.sigma, self.gen = policy, name, sample, sigma, generator
        self.records: list[tuple[int, torch.Tensor]] = []  # (보상 시점 k, 로그확률 [B, N])
        self.last_z: np.ndarray | None = None

    def _noisy(self, mu: torch.Tensor):
        import torch
        x = (mu + self.sigma * torch.randn(mu.shape, generator=self.gen)).detach()
        return x, -((x - mu) ** 2) / (2 * self.sigma**2)

    def square_target(self, game: Game, p: int, stock, mask):
        import torch
        obs = torch.from_numpy(build_obs(game, p, MOVE_PHASE))
        idx = torch.as_tensor(stock)[:, None]
        with torch.set_grad_enabled(self.sample):
            mu = self.policy(obs)[1].gather(1, idx)[:, 0]
            if self.sample:
                u, logp = self._noisy(mu)
                rec = torch.zeros(game.B, N_STOCKS).scatter(1, idx, (logp * torch.as_tensor(mask))[:, None])
                self.records.append((2 * game.year, rec))
            else:
                u = mu
        return torch.sigmoid(u + SQUARE_BASE).double().numpy()

    def rebalance_weights(self, game: Game, p: int):
        import torch
        obs = torch.from_numpy(build_obs(game, p, REBALANCE_PHASE))
        with torch.set_grad_enabled(self.sample):
            mu = self.policy(obs)[0]
            if self.sample:
                z, logp = self._noisy(mu)
                self.records.append((2 * game.year + 1, logp))
            else:
                z = mu
        self.last_z = z.double().numpy()
        return torch.softmax(z.double(), dim=1).numpy()


def ai_turn(game: Game, strat, roll: int, p: int) -> np.ndarray:
    """AI 한 명의 이동 한 번: 도착 → 사건 공개 → 주식 칸이면 매매. 공개된 카드 번호를 돌려준다."""
    card = game.reveal(roll, p)
    stock = SQUARE_STOCK[game.landing(roll, p)]
    mask = stock >= 0
    if mask.any():
        stock = np.maximum(stock, 0)
        game.trade_stock(p, stock, strat.square_target(game, p, stock, mask), mask)
    return card


def play_year(game: Game, strats, on_settle=None) -> None:
    for roll in range(game.cfg.rolls_per_year):
        for p, s in enumerate(strats):
            ai_turn(game, s, roll, p)
    for half in (0, 1):
        if half == 1:
            for p, s in enumerate(strats):
                game.rebalance(p, s.rebalance_weights(game, p))
        year, _ = game.settle()
        if on_settle is not None:
            on_settle(game, year, half)


def play(game: Game, strats, on_settle=None) -> Game:
    while not game.done:
        play_year(game, strats, on_settle)
    return game
