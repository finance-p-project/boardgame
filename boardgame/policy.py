"""정책망: 종목마다 에이전트(작은 신경망) 하나. ②·③이 똑같은 구조와 관측값을 쓴다."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import N_SECTORS, N_STOCKS, SECTOR_OF
from .engine import Game

OBS_DIM = 2 * N_STOCKS + N_STOCKS + N_STOCKS + 3  # 수익률 20 + 사건 10 + 비중 10 + 현금·남은 연수·단계
MOVE_PHASE, REBALANCE_PHASE = 0.0, 1.0
SQUARE_BASE = math.log(0.1 / 0.9)  # 주식 칸 목표 비중의 출발점 = 10%


def build_obs(game: Game, p: int, phase: float) -> np.ndarray:
    """에이전트가 보는 정보 [B, OBS_DIM]. 미래 수익률은 들어가지 않는다."""
    B = game.B
    W = game.wealth()[:, p]
    return np.concatenate([
        game.ret_hist.reshape(B, -1) * 3.0,            # 종목별 최근 2개 반기 수익률
        game.revealed * 5.0,                           # 이번 해에 공개된 사건 카드의 종목별 효과
        game.h[:, p] / W[:, None],                     # 현재 비중
        (game.cash[:, p] / W)[:, None],                # 현금 비율
        np.full((B, 1), (game.cfg.years - game.year) / 10.0),  # 남은 연수
        np.full((B, 1), phase),                        # 이동 단계인지 조정 기회인지
    ], axis=1).astype(np.float32)


class AgentPolicy(nn.Module):
    """에이전트 10개를 한꺼번에 계산한다 (파라미터는 종목마다 따로).

    출력: z = 조정 기회의 점수(softmax로 비중이 된다), u = 주식 칸의 목표 비중(sigmoid).
    """

    def __init__(self, hidden: int = 32, z_bound: float = 3.0, u_bound: float = 4.0):
        super().__init__()
        self.hidden, self.z_bound, self.u_bound = hidden, z_bound, u_bound
        d = OBS_DIM + N_SECTORS  # 업종 표시(원-핫)를 덧붙인다
        g = torch.Generator().manual_seed(0)
        self.w1 = nn.Parameter(torch.randn(N_STOCKS, d, hidden, generator=g) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(N_STOCKS, hidden))
        self.w2 = nn.Parameter(torch.zeros(N_STOCKS, hidden, 2))  # 처음에는 동일 비중에서 출발
        self.b2 = nn.Parameter(torch.zeros(N_STOCKS, 2))
        self.register_buffer("sector", torch.eye(N_SECTORS)[torch.as_tensor(SECTOR_OF)])

    def forward(self, obs: torch.Tensor):
        B = obs.shape[0]
        x = torch.cat([obs[:, None, :].expand(B, N_STOCKS, -1), self.sector.expand(B, -1, -1)], dim=-1)
        hid = torch.tanh(torch.einsum("bnd,ndh->bnh", x, self.w1) + self.b1)
        out = torch.einsum("bnh,nho->bno", hid, self.w2) + self.b2
        z = self.z_bound * torch.tanh(out[..., 0])
        u = self.u_bound * torch.tanh(out[..., 1])
        return z, u

    def save(self, path, **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state_dict(), "hidden": self.hidden, "meta": meta}, path)

    @staticmethod
    def load(path) -> "AgentPolicy":
        d = torch.load(path, weights_only=True)
        pol = AgentPolicy(hidden=d["hidden"])
        pol.load_state_dict(d["state"])
        pol.eval()
        return pol
