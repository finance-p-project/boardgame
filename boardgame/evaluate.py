"""연구용 평가: 미리 정한 판(판 번호 = 시드)에서 전략들을 같은 주사위·사건·주가로 비교한다."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SECTOR_ONEHOT, GameConfig
from .engine import Game
from .scenario import generate
from .strategies import play

EVAL_SEED_BASE = 10_000_000  # 평가용 판 번호. 학습은 다른 난수 흐름을 쓰므로 겹치지 않는다.


def run_eval(cfg: GameConfig, strategies, n_games: int = 1000) -> Game:
    seeds = EVAL_SEED_BASE + np.arange(n_games)
    scn = generate(cfg, seeds, n_players=len(strategies), shared_dice=True)
    return play(Game(cfg, scn), strategies)


def per_game_metrics(game: Game, names) -> pd.DataFrame:
    """(판, 전략)마다 한 줄. 자산은 시작 자금 대비 배수."""
    path = np.stack(game.wealth_hist) / game.cfg.start_cash        # [T+1, B, P]
    alloc = np.stack(game.alloc_hist)                               # [T, B, P, N]
    sector_max = (alloc @ SECTOR_ONEHOT).max(-1)                    # [T, B, P]
    mdd = (1.0 - path / np.maximum.accumulate(path, axis=0)).max(0)
    rows = []
    for p, name in enumerate(names):
        rows.append(pd.DataFrame({
            "game": np.arange(game.B),
            "strategy": name,
            "final": path[-1, :, p],
            "mdd": mdd[:, p],
            "halved": path[:, :, p].min(0) < 0.5,
            "sector_max": sector_max[:, :, p].mean(0),
            "cash": 1.0 - alloc[:, :, p].sum(-1).mean(0),
            "cost": game.cost_total[:, p] / game.cfg.start_cash,
        }))
    return pd.concat(rows, ignore_index=True)


def summarize(df: pd.DataFrame, group=("model_seed",)) -> pd.DataFrame:
    """전략별 지표 요약. 판별 승률은 같은 (모델 시드, 판) 안에서 최종 자산 1등의 비율."""
    keys = [k for k in group if k in df.columns] + ["game"]
    df = df.copy()
    df["win"] = df["final"] == df.groupby(keys)["final"].transform("max")
    g = df.groupby("strategy", sort=False)
    return pd.DataFrame({
        "최종 자산 평균(배)": g["final"].mean(),
        "최종 자산 중앙값(배)": g["final"].median(),
        "하위 10%(배)": g["final"].quantile(0.10),
        "최대낙폭 평균": g["mdd"].mean(),
        "반토막 비율": g["halved"].mean(),
        "판별 승률": g["win"].mean(),
        "업종 쏠림": g["sector_max"].mean(),
        "평균 현금 비율": g["cash"].mean(),
        "거래비용 합계(시작 자금 대비)": g["cost"].mean(),
    })


def pairwise_win(df: pd.DataFrame, a: str, b: str) -> float:
    """같은 판에서 a가 b보다 최종 자산이 큰 비율."""
    keys = [k for k in ("model_seed", "game") if k in df.columns]
    wide = df.pivot_table(index=keys, columns="strategy", values="final")
    return float((wide[a] > wide[b]).mean())
