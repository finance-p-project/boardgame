"""게임 엔진: 계좌, 매매와 거래비용, 반기 정산, 보상 계산용 기여도.

모든 상태는 [판 B, 참가자 P, 종목 N] 배열이다. 연구용 실험은 B=1000판을 한꺼번에,
시연용 게임은 B=1로 같은 엔진을 쓴다.

한 해의 흐름:  이동(주식 칸 매매) → settle() 상반기 → rebalance() 조정 → settle() 하반기
"""
from __future__ import annotations

import numpy as np

from .config import EVENT_MATRIX, N_STOCKS, SECTOR_ONEHOT, SQUARE_STOCK, GameConfig
from .scenario import Scenario


def rebalance_calc(h, cash, w, rate):
    """목표 비중 w(합 ≤ 1)로 맞춘 뒤의 (보유액, 현금, 종목별 비용). 비용을 낸 뒤 자산 기준으로 맞춘다.

    W' = W − rate·Σ|w·W' − h| 를 반복으로 푼다 (축소율이 rate 이하라 금방 수렴).
    """
    W = cash + h.sum(-1)
    Wp = W
    for _ in range(6):
        Wp = W - rate * np.abs(w * Wp[..., None] - h).sum(-1)
    target = w * Wp[..., None]
    cost = rate * np.abs(target - h)
    new_cash = np.maximum(Wp - target.sum(-1), 0.0)
    return target, new_cash, cost


class Game:
    def __init__(self, cfg: GameConfig, scn: Scenario):
        self.cfg, self.scn = cfg, scn
        B, P = scn.n_games, scn.n_players
        self.B, self.P = B, P
        # 시작: 수수료 없이 이미 10종목을 똑같이(10%씩) 들고 있다. 현금 0.
        self.h = np.full((B, P, N_STOCKS), cfg.start_cash / N_STOCKS)  # 종목별 보유액
        self.cash = np.zeros((B, P))
        self.year, self.half = 0, 0
        self.ret_hist = np.zeros((B, 2, N_STOCKS))    # 최근 2개 반기 수익률 ([:,0]이 가장 최근)
        self.revealed = np.zeros((B, N_STOCKS))       # 올해 공개된 사건 효과 합계
        self.cost_total = np.zeros((B, P))
        self.wealth_hist = [self.wealth()]            # 반기마다의 자산 [B, P]
        self.alloc_hist = []                          # 반기마다 실제로 들고 있던 비중 [B, P, N]
        self.contrib = np.zeros((B, P, N_STOCKS))     # 직전 반기의 종목별 기여 cᵢ
        self.period_ret = np.zeros((B, P))            # 직전 반기의 계좌 수익률 (= Σcᵢ)
        self._begin_period()

    # ── 조회 ────────────────────────────────────────────────────────────────
    @property
    def done(self) -> bool:
        return self.year >= self.cfg.years

    def wealth(self) -> np.ndarray:
        return self.cash + self.h.sum(-1)

    def weights(self) -> np.ndarray:
        return self.h / self.wealth()[..., None]

    def sector_weights(self) -> np.ndarray:
        return self.weights() @ SECTOR_ONEHOT

    def landing(self, roll: int, p: int) -> np.ndarray:
        return self.scn.pos[:, self.year, roll, p]

    # ── 이동 단계 ───────────────────────────────────────────────────────────
    def reveal(self, roll: int, p: int) -> np.ndarray:
        """이 도착으로 공개된 사건 카드 번호(-1 = 없음). 효과는 상반기 정산에 반영된다."""
        card = self.scn.card[:, self.year, roll, p]
        self.revealed += EVENT_MATRIX[card]
        return card

    def trade_stock(self, p: int, stock, frac, mask=None) -> None:
        """주식 칸: 종목 하나를 자산의 frac 비중으로 맞춘다.

        살 때: 현금을 먼저 쓰고, 모자라면 나머지 종목을 지금 들고 있는 비율대로 조금씩 팔아 마련한다.
        팔 때: 판 돈으로 나머지 종목을 같은 비율대로 산다 (나머지 종목이 하나도 없으면 현금).
        그래서 나머지 종목끼리의 비중 관계는 그대로다. 사고판 모든 금액에 수수료가 붙는다.
        """
        b = np.arange(self.B)
        stock = np.asarray(stock)
        h, cash = self.h[:, p], self.cash[:, p]
        W = cash + h.sum(-1)
        w, c = h / W[:, None], cash / W
        wi = w[b, stock]
        others = w.copy()
        others[b, stock] = 0.0
        O = others.sum(-1)
        f = np.clip(np.asarray(frac, dtype=float), 0.0, 1.0)
        f = np.minimum(f, wi + c + O)
        need = np.maximum(f - wi, 0.0)                      # 더 사야 하는 비중
        free = np.maximum(wi - f, 0.0)                      # 팔아서 생기는 비중
        from_cash = np.minimum(c, need)
        from_others = need - from_cash
        has = O > 1e-12
        safe_O = np.where(has, O, 1.0)
        scale = np.where(has, 1.0 + (free - from_others) / safe_O, 1.0)
        target = others * scale[:, None]
        target[b, stock] = f
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            target = np.where(m[:, None], target, w)
        # 현금은 rebalance_calc가 (자산 − 목표 보유액)으로 정한다: 산 만큼 줄고, 나머지 종목이 없을 때 판 돈만 남는다
        new_h, new_cash, cost = rebalance_calc(h, cash, target, self.cfg.cost_rate)
        if mask is not None:
            new_h = np.where(m[:, None], new_h, h)
            new_cash = np.where(m, new_cash, cash)
            cost = np.where(m[:, None], cost, 0.0)
        self.h[:, p], self.cash[:, p] = new_h, new_cash
        self._period_cost[:, p] += cost
        self.cost_total[:, p] += cost.sum(-1)

    # ── 조정 기회 ───────────────────────────────────────────────────────────
    def rebalance(self, p: int, w) -> None:
        """전 종목 비중을 w(합 ≤ 1, 나머지는 현금)로 맞춘다. 풀매수·풀매도도 이 함수로 처리."""
        h, cash, cost = rebalance_calc(self.h[:, p], self.cash[:, p], np.asarray(w), self.cfg.cost_rate)
        self.h[:, p], self.cash[:, p] = h, cash
        self._period_cost[:, p] += cost
        self.cost_total[:, p] += cost.sum(-1)

    # ── 정산 ────────────────────────────────────────────────────────────────
    def settle(self) -> tuple[int, int]:
        """이번 반기 수익률을 적용한다. 정산한 (연도, 반기)를 돌려준다.

        cᵢ = (종목 i의 손익 − 이번 반기에 종목 i를 사고판 비용) / 반기 시작 자산
        이라서 Σcᵢ는 계좌 수익률과 정확히 같다 (현금 수익률은 0).
        """
        year, half = self.year, self.half
        r = self.scn.ret[:, year, half]
        self.alloc_hist.append(self.weights())
        gain = self.h * r[:, None, :]
        self.contrib = (gain - self._period_cost) / self.period_w0[..., None]
        self.h = self.h + gain
        self.period_ret = self.wealth() / self.period_w0 - 1.0
        self.last_ret = r
        self.ret_hist = np.stack([r, self.ret_hist[:, 0]], axis=1)
        self.wealth_hist.append(self.wealth())
        # 방금 정산한 반기의 시작 상태 (team 보상의 반사실 계산에 쓴다)
        self.prev_w0, self.prev_h0, self.prev_cash0 = self.period_w0, self.period_h0, self.period_cash0
        if half == 0:
            self.half = 1
        else:
            self.half, self.year = 0, year + 1
            self.revealed = np.zeros_like(self.revealed)
        self._begin_period()
        return year, half

    def _begin_period(self) -> None:
        self.period_w0 = self.wealth()
        self.period_h0 = self.h.copy()
        self.period_cash0 = self.cash.copy()
        self._period_cost = np.zeros((self.B, self.P, N_STOCKS))


def square_stock(pos) -> np.ndarray:
    return SQUARE_STOCK[pos]
