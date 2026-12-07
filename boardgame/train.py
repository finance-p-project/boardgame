"""REINFORCE 학습. ②와 ③은 reward_mode만 다르고 나머지는 전부 같다.

보상 (에이전트 i, 반기마다):
  individual : cᵢ = 자기 종목이 계좌에 기여한 순손익 (비용 차감, 자산 대비)
  joint      : log(1 + Σⱼ cⱼ) = 계좌 전체의 로그 수익률
  team       : (추가 비교안) 실제 로그 수익률 − 내 선택만 평범하게 바꿨을 때의 로그 수익률
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import N_STOCKS, GameConfig
from .engine import Game, rebalance_calc
from .policy import AgentPolicy
from .scenario import generate_batch
from .strategies import AgentStrategy, play

REWARD_MODES = ("individual", "joint", "team")


@dataclass(frozen=True)
class TrainConfig:
    updates: int = 300
    batch: int = 256          # 300 × 256 = 76,800판
    lr: float = 3e-3
    gamma: float = 0.8        # 반기 단위 할인
    hidden: int = 32
    sigma: float = 0.5
    baseline_beta: float = 0.9


def _softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def compute_reward(mode: str, game: Game, year: int, half: int, strat: AgentStrategy, p: int = 0) -> np.ndarray:
    """방금 정산한 반기에 대한 에이전트별 보상 [B, N]."""
    c = game.contrib[:, p]
    if mode == "individual":
        return c
    R = game.period_ret[:, p]
    joint = np.log1p(R)[:, None]
    if mode == "joint":
        return np.repeat(joint, N_STOCKS, axis=1)
    # team: 반사실(내 선택만 바꾼 경우)과의 차이
    r = game.scn.ret[:, year, half]
    if half == 0:
        # 상반기: 이동 단계에 내 종목을 건드리지 않았다면 (다른 종목과의 현금 경합은 무시한 근사)
        R_cf = R[:, None] - c + game.prev_h0[:, p] * r / game.prev_w0[:, p, None]
    else:
        # 하반기: 내 점수만 전체 평균으로 바꿔 다시 조정했다면
        h0, cash0, w0 = game.prev_h0[:, p], game.prev_cash0[:, p], game.prev_w0[:, p]
        z = strat.last_z
        R_cf = np.empty_like(c)
        for i in range(N_STOCKS):
            z_cf = z.copy()
            z_cf[:, i] = z.mean(1)
            h, cash, _ = rebalance_calc(h0, cash0, _softmax(z_cf), game.cfg.cost_rate)
            R_cf[:, i] = ((h * (1 + r)).sum(1) + cash) / w0 - 1.0
    return joint - np.log1p(np.maximum(R_cf, -0.99))


def train(reward_mode: str, seed: int, cfg: GameConfig | None = None,
          tc: TrainConfig | None = None, progress=None):
    """정책 하나를 학습한다. (policy, history)를 돌려준다."""
    assert reward_mode in REWARD_MODES
    cfg, tc = cfg or GameConfig(), tc or TrainConfig()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    policy = AgentPolicy(hidden=tc.hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=tc.lr)
    K = 2 * cfg.years
    baseline = None
    history = []

    for upd in range(tc.updates):
        # 학습용 판: (학습 시드, 업데이트 번호)에서 매번 새 난수. 평가용 판과 겹치지 않는다.
        scn = generate_batch(cfg, tc.batch, [777, seed, upd])
        game = Game(cfg, scn)
        strat = AgentStrategy(policy, reward_mode, sample=True, sigma=tc.sigma, generator=gen)
        rewards = np.zeros((K, tc.batch, N_STOCKS))

        def on_settle(g, year, half):
            rewards[2 * year + half] = compute_reward(reward_mode, g, year, half, strat)

        play(game, [strat], on_settle)

        # 할인된 앞으로의 보상 합
        G = np.zeros_like(rewards)
        acc = np.zeros((tc.batch, N_STOCKS))
        for k in reversed(range(K)):
            acc = rewards[k] + tc.gamma * acc
            G[k] = acc
        # 기준값: 최근 보상의 이동평균 (시점·에이전트별)
        mean_G = G.mean(1)
        baseline = mean_G if baseline is None else tc.baseline_beta * baseline + (1 - tc.baseline_beta) * mean_G
        adv = G - baseline[:, None, :]
        adv = adv / (adv.std(axis=(0, 1), keepdims=True) + 1e-8)
        adv_t = torch.from_numpy(adv).float()

        loss = torch.zeros(())
        for k, logp in strat.records:
            loss = loss - (logp * adv_t[k]).mean(0).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        final = game.wealth()[:, 0] / cfg.start_cash
        history.append({"update": upd, "mean_final": float(final.mean()),
                        "median_final": float(np.median(final)),
                        "mean_log_final": float(np.log(final).mean())})
        if progress and (upd % 25 == 0 or upd == tc.updates - 1):
            progress(f"[{reward_mode} s{seed}] {upd + 1}/{tc.updates} "
                     f"평균 {final.mean():.2f}배, 중앙값 {np.median(final):.2f}배")
    policy.eval()
    return policy, history
