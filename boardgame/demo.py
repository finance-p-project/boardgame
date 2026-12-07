"""시연용 게임의 진행 로직 (화면과 분리). 사람 1명 + AI 3명이 한 판을 둔다.

엔진·전략·학습된 모델은 연구용 실험과 같은 것을 그대로 쓴다.
미래 수익률과 AI의 다음 선택은 사람이 확정하기 전에는 계산하지도, 내보내지도 않는다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import (
    ALLIN, EVENT, N_STOCKS, SQUARE_LABEL, SQUARE_STOCK, SQUARE_TYPE, STOCK, STOCK_NAMES,
    GameConfig, describe_card,
)
from .engine import Game
from .infer import NumpyAgent, NumpyPolicy
from .realdata import REAL_NAMES, real_scenario, real_years
from .scenario import generate
from .strategies import EqualWeight, ai_turn

MODELS = Path(__file__).resolve().parent.parent / "models" / "main"
PLAYERS = ("나", "① 동일 비중", "② 개별 보상 AI", "③ 공동 보상 AI")
HUMAN = 0


def square_name(sq: int) -> str:
    s = SQUARE_STOCK[sq]
    return STOCK_NAMES[s] if s >= 0 else SQUARE_LABEL[int(SQUARE_TYPE[sq])]


def load_policy(mode: str, model_seed: int, models_dir: Path = MODELS):
    """학습된 가중치(.npz)를 PyTorch 없이 읽는다. 없으면 학습 전 정책(= 동일 비중에서 출발)."""
    path = models_dir / f"{mode}_s{model_seed}.npz"
    return (NumpyPolicy.load(path), True) if path.exists() else (NumpyPolicy.untrained(), False)


class Demo:
    """phase: roll → (act) → ai(AI 3명이 한 명씩) → … → settle1 → rebalance → ai_rebalance → yearend → … → final"""

    def __init__(self, years: int = 5, seed: int = 1, model_seed: int = 0, models_dir: Path = MODELS,
                 real: bool = False):
        """real=True: 코스피 10종목의 실제 반기 수익률(2018~2025, 8년)로 진행한다. 사건 카드는 없다."""
        self.real = real
        if real:
            years = real_years()
        self.cfg = GameConfig(years=years)
        self.seed = seed
        self.names = REAL_NAMES if real else STOCK_NAMES
        if real:
            scn = real_scenario(self.cfg, seed, len(PLAYERS))
        else:
            scn = generate(self.cfg, [seed], n_players=len(PLAYERS), shared_dice=False)
        self.game = Game(self.cfg, scn)
        ind, ok1 = load_policy("individual", model_seed, models_dir)
        joint, ok2 = load_policy("joint", model_seed, models_dir)
        self.trained = ok1 and ok2
        self.strats = [None, EqualWeight(), NumpyAgent(ind), NumpyAgent(joint)]
        self.pos = [0] * len(PLAYERS)
        self.phase, self.roll = "roll", 0
        self.moves: list[dict] = []      # 올해 이동 기록 (사람·AI 모두)
        self.ai_next = 1                  # 다음에 움직일 AI
        self.rebal = None                 # 조정 기회의 전·후 비중
        self.events: list[int] = []      # 올해 공개된 사건 카드
        self.square = 0                   # 사람이 지금 서 있는 칸
        self.settlement = None

    # ── 조회 ────────────────────────────────────────────────────────────────
    @property
    def year(self) -> int:
        return self.game.year

    def wealth(self) -> np.ndarray:
        return self.game.wealth()[0]

    def weights(self, p: int) -> np.ndarray:
        return self.game.weights()[0, p]

    def max_stock_weight(self, stock: int) -> float:
        """그 종목을 최대 몇 %까지 담을 수 있나. 현금이 모자라면 다른 종목을 팔아 마련하므로 100%."""
        return 1.0

    # ── 이동 단계 ───────────────────────────────────────────────────────────
    def _arrive(self, p: int, card: int) -> dict:
        """도착을 기록한다. 화면이 그릴 수 있게 구조화된 이동 기록(move)을 돌려준다."""
        g = self.game
        d = g.scn.dice[0, g.year, self.roll, p]
        sq = int(g.landing(self.roll, p)[0])
        self.pos[p] = sq
        if card >= 0:
            self.events.append(card)
        mv = {"p": p, "roll": self.roll, "dice": (int(d[0]), int(d[1])), "square": sq, "card": card,
              "stock": int(SQUARE_STOCK[sq]), "before": None, "after": None, "amount": 0.0, "note": ""}
        self.moves.append(mv)
        return mv

    def _trade_result(self, mv: dict, p: int, before_w: np.ndarray, before_h: np.ndarray) -> None:
        s = mv["stock"]
        mv["before"], mv["after"] = float(before_w[s]), float(self.weights(p)[s])
        mv["amount"] = float(self.game.h[0, p, s] - before_h[s])  # +면 산 금액, -면 판 금액

    def roll_dice(self) -> None:
        assert self.phase == "roll"
        card = int(self.game.reveal(self.roll, HUMAN)[0])
        self._arrive(HUMAN, card)
        self.square = self.pos[HUMAN]
        if SQUARE_TYPE[self.square] in (STOCK, ALLIN):
            self.phase = "act"
        else:
            self._start_ai()

    def act_stock(self, frac: float | None) -> None:
        """frac = 목표 비중. None이면 사고팔지 않고 넘어간다."""
        assert self.phase == "act" and SQUARE_TYPE[self.square] == STOCK
        mv = self.moves[-1]
        bw, bh = self.weights(HUMAN).copy(), self.game.h[0, HUMAN].copy()
        if frac is not None:
            self.game.trade_stock(HUMAN, np.array([mv["stock"]]), np.array([frac]))
        self._trade_result(mv, HUMAN, bw, bh)
        self._start_ai()

    def act_allin(self, choice: str, stock: int | None = None) -> None:
        """choice: 'buy'(풀매수: 전 재산을 한 종목에) / 'sell'(풀매도: 전부 현금) / 'pass'"""
        assert self.phase == "act" and SQUARE_TYPE[self.square] == ALLIN
        mv = self.moves[-1]
        if choice == "buy":
            self.game.rebalance(HUMAN, np.eye(N_STOCKS)[[stock]])
            mv["note"] = f"🔥 전 재산을 {self.names[stock]}에 걸었어요"
        elif choice == "sell":
            self.game.rebalance(HUMAN, np.zeros((1, N_STOCKS)))
            mv["note"] = "🧊 전부 팔고 현금으로 바꿨어요"
        else:
            mv["note"] = "올인 찬스를 넘겼어요"
        self._start_ai()

    # ── AI 차례 (한 명씩) ───────────────────────────────────────────────────
    def _start_ai(self) -> None:
        self.ai_next = 1
        self.phase = "ai"

    def ai_step(self) -> dict:
        """다음 AI 한 명이 주사위를 굴리고 칸 효과를 받는다."""
        assert self.phase == "ai" and self.ai_next < len(PLAYERS)
        p = self.ai_next
        bw, bh = self.weights(p).copy(), self.game.h[0, p].copy()
        card = int(ai_turn(self.game, self.strats[p], self.roll, p)[0])
        mv = self._arrive(p, card)
        if mv["stock"] >= 0:
            self._trade_result(mv, p, bw, bh)
        elif SQUARE_TYPE[mv["square"]] == ALLIN:
            mv["note"] = "AI는 올인 찬스를 쓰지 않아요"
        self.ai_next += 1
        return mv

    def ai_all(self) -> None:
        while self.phase == "ai" and self.ai_next < len(PLAYERS):
            self.ai_step()

    def end_round(self) -> None:
        """AI 3명이 모두 움직인 뒤, 다음 이동(또는 상반기 정산)으로."""
        assert self.phase == "ai" and self.ai_next >= len(PLAYERS)
        self.roll += 1
        self.phase = "roll" if self.roll < self.cfg.rolls_per_year else "settle1"

    def round_moves(self) -> list[dict]:
        """지금 이동 순서(roll)의 기록."""
        r = self.roll if self.phase in ("act", "ai") else self.roll - 1
        return [m for m in self.moves if m["roll"] == r]

    # ── 정산과 조정 ─────────────────────────────────────────────────────────
    def _settle(self, label: str) -> None:
        g = self.game
        held = g.weights()[0].copy()
        year, _ = g.settle()
        self.settlement = {
            "label": f"{year + 1}년차 {label}", "returns": g.last_ret[0].copy(), "held": held,
            "account": g.period_ret[0].copy(), "wealth": self.wealth().copy(),
            "events": list(self.events) if label == "상반기" else [],
        }

    def settle_first(self) -> None:
        assert self.phase == "settle1"
        self._settle("상반기")
        self.phase = "rebalance"

    def confirm_rebalance(self, w) -> None:
        """사람이 비중을 확정하면 그때 AI들도 조정한다. 조정 전·후 비중을 남겨 화면에 보여 준다."""
        assert self.phase == "rebalance"
        w = np.asarray(w, dtype=float)
        assert (w >= -1e-9).all() and w.sum() <= 1 + 1e-9, "비중 합계는 100% 이하"
        before = self.game.weights()[0].copy()
        self.game.rebalance(HUMAN, w[None])
        for p in range(1, len(PLAYERS)):
            self.game.rebalance(p, self.strats[p].rebalance_weights(self.game, p))
        self.rebal = {"before": before, "after": self.game.weights()[0].copy()}
        self.phase = "ai_rebalance"

    def settle_second(self) -> None:
        assert self.phase == "ai_rebalance"
        self._settle("하반기")
        self.phase = "yearend"

    def next_year(self) -> None:
        assert self.phase == "yearend"
        self.roll, self.moves, self.events = 0, [], []
        self.phase = "final" if self.game.done else "roll"

    # ── 최종 리포트 ─────────────────────────────────────────────────────────
    def report(self) -> dict:
        g = self.game
        path = np.stack(g.wealth_hist)[:, 0, :]                      # [T+1, P]
        mdd = (1 - path / np.maximum.accumulate(path, axis=0)).max(0)
        return {"path": path, "mdd": mdd, "alloc": np.stack(g.alloc_hist)[:, 0], "cost": g.cost_total[0]}
