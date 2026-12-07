"""정책망: 종목마다 에이전트(작은 신경망) 하나. ②·③이 똑같은 구조와 관측값을 쓴다."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import N_SECTORS, N_STOCKS, SECTOR_OF

from .obs import MOVE_PHASE, OBS_DIM, REBALANCE_PHASE, SQUARE_BASE, build_obs  # noqa: F401 (다른 모듈 호환)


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
        self.export_npz(Path(path).with_suffix(".npz"))

    def export_npz(self, path) -> None:
        """시연 앱용 가중치 파일. boardgame.infer가 PyTorch 없이 읽는다."""
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items() if k != "sector"}
        np.savez(path, z_bound=self.z_bound, u_bound=self.u_bound, **sd)

    @staticmethod
    def load(path) -> "AgentPolicy":
        d = torch.load(path, weights_only=True)
        pol = AgentPolicy(hidden=d["hidden"])
        pol.load_state_dict(d["state"])
        pol.eval()
        return pol
