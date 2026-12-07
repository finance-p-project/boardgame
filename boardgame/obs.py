"""에이전트가 보는 정보(관측값)와 행동 변환 상수. PyTorch 없이 쓸 수 있게 따로 둔다."""
from __future__ import annotations

import math

import numpy as np

from .config import N_STOCKS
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
