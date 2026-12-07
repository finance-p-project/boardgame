"""게임 설정: 종목·업종, 보드, 사건 카드, 시장/게임 파라미터.

기획안의 숫자는 모두 '시작용 제안값'이므로 여기 한 곳에서만 바꾸면 된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

# ── 종목과 업종 (가상 이름) ───────────────────────────────────────────────────
# 업종 구성은 실제 시장 모드의 코스피 10종목(boardgame/realdata.py)과 같게 맞췄다:
# 반도체 2, 자동차 2, 금융 2, 바이오 1, 소재·2차전지 2, 플랫폼 1. 같은 칸 번호 = 같은 업종.
SECTORS = ("반도체", "자동차", "금융", "바이오", "소재·2차전지", "플랫폼")
STOCKS = (
    ("한빛반도체", 0),
    ("누리칩스", 0),
    ("세림케미칼", 4),
    ("가온모터스", 1),
    ("다솜자동차", 1),
    ("미르금융", 2),
    ("한울은행", 2),
    ("새봄바이오", 3),
    ("아라에너지", 4),
    ("모아플랫폼", 5),
)
STOCK_NAMES = tuple(s[0] for s in STOCKS)
SECTOR_OF = np.array([s[1] for s in STOCKS])
N_STOCKS = len(STOCKS)
N_SECTORS = len(SECTORS)
# 업종 합계를 구할 때 쓰는 [종목, 업종] 원-핫 행렬
SECTOR_ONEHOT = np.eye(N_SECTORS)[SECTOR_OF]

# ── 보드 (24칸) ─────────────────────────────────────────────────────────────
START, STOCK, EVENT, ALLIN, BLANK = 0, 1, 2, 3, 4
SQUARE_LABEL = {START: "출발", STOCK: "주식", EVENT: "시장 사건", ALLIN: "올인 찬스", BLANK: "빈 칸"}
_LAYOUT = [
    START, STOCK, EVENT, STOCK, STOCK, EVENT, ALLIN, STOCK,
    EVENT, STOCK, BLANK, EVENT, BLANK, STOCK, EVENT, STOCK,
    STOCK, EVENT, ALLIN, STOCK, EVENT, STOCK, BLANK, EVENT,
]
SQUARE_TYPE = np.array(_LAYOUT)
N_SQUARES = len(_LAYOUT)
# 칸 → 종목 번호 (주식 칸이 아니면 -1). 보드 순서대로 종목 0~9.
SQUARE_STOCK = np.full(N_SQUARES, -1)
SQUARE_STOCK[SQUARE_TYPE == STOCK] = np.arange(N_STOCKS)

# ── 사건 카드: (이름, {업종 또는 "ALL": 효과}) ──────────────────────────────
EVENT_CARDS = (
    ("반도체 호황", {"반도체": 0.15}),
    ("반도체 공급 과잉", {"반도체": -0.20}),
    ("금리 인상", {"금융": 0.08, "플랫폼": -0.10, "바이오": -0.10}),
    ("금리 인하", {"금융": -0.05, "플랫폼": 0.10, "바이오": 0.10}),
    ("전기차 수요 둔화", {"자동차": -0.12, "소재·2차전지": -0.12}),
    ("전기차 보조금 확대", {"자동차": 0.12, "소재·2차전지": 0.12}),
    ("시장 전체 급락", {"ALL": -0.15}),
    ("시장 전체 랠리", {"ALL": 0.10}),
    ("신약 승인", {"바이오": 0.25}),
    ("임상 실패", {"바이오": -0.25}),
    ("플랫폼 규제", {"플랫폼": -0.12}),
)
EVENT_NAMES = tuple(c[0] for c in EVENT_CARDS)
N_CARDS = len(EVENT_CARDS)


def _event_matrix() -> np.ndarray:
    """[카드+1, 종목] 효과 행렬. 마지막 행은 0이라 카드 번호 -1(없음)로 바로 색인할 수 있다."""
    m = np.zeros((N_CARDS + 1, N_STOCKS))
    for k, (_, eff) in enumerate(EVENT_CARDS):
        for key, v in eff.items():
            if key == "ALL":
                m[k] += v
            else:
                m[k, SECTOR_OF == SECTORS.index(key)] += v
    return m


EVENT_MATRIX = _event_matrix()


def describe_card(k: int) -> str:
    name, eff = EVENT_CARDS[k]
    parts = [f"{'전 종목' if s == 'ALL' else s} {v:+.0%}" for s, v in eff.items()]
    return f"{name} ({', '.join(parts)})"


# ── 시장 파라미터 (반기 기준) ───────────────────────────────────────────────
@dataclass(frozen=True)
class MarketConfig:
    market_mean: float = 0.04
    market_sd: float = 0.12
    sector_sd: float = 0.10
    idio_sd: float = 0.12
    trend: float = 0.3  # 업종 움직임의 AR(1) 계수 (약한 추세)
    # 업종별 평균(시장 평균에 더해짐)과 변동 배율: 반도체, 자동차, 금융, 바이오, 소재·2차전지, 플랫폼
    sector_mean: tuple = (0.03, 0.0, -0.02, 0.01, 0.01, 0.0)
    vol_scale: tuple = (1.1, 1.0, 0.6, 1.8, 1.4, 1.0)
    events_enabled: bool = True
    min_return: float = -0.9

    def with_coupling(self, level: str) -> "MarketConfig":
        """업종 연동 강도 약·중·강. 업종+고유 분산의 합은 유지하고 비율만 바꾼다."""
        total = 0.10**2 + 0.12**2
        sd = {"weak": 0.05, "medium": 0.10, "strong": 0.15}[level]
        return replace(self, sector_sd=sd, idio_sd=math.sqrt(total - sd**2))


@dataclass(frozen=True)
class GameConfig:
    years: int = 10
    rolls_per_year: int = 3  # 주사위 2개 × 3번 ≈ 평균 21칸 ≈ 한 바퀴
    start_cash: float = 10_000_000.0
    cost_rate: float = 0.002
    max_events_per_year: int = 2
    market: MarketConfig = field(default_factory=MarketConfig)
