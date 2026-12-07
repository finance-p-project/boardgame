"""실제 시장 모드: 코스피 10종목의 실제 반기 수익률로 한 판을 진행한다.

종목과 데이터 기준은 낭만추(finance-p-project/nangmanchu-)의 configs/default.yaml을 따른다.
- 2017년 마지막 거래일 코스피 보통주 시가총액 상위 10종목
- Yahoo Finance 수정주가(분할·배당 반영, auto_adjust=True)
- 2018-01-01 ~ 2025-12-31 → 반기 16개 = 게임 8년

반기 수익률 = 그 반기 마지막 거래일 종가 / 직전 반기 마지막 거래일 종가 − 1.
뉴스 카드 효과는 실제 수익률에 이미 들어 있으므로 실제 모드에서는 사건 카드를 쓰지 않는다.

데이터 다시 받기 (yfinance 필요):  python -m boardgame.realdata
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import N_STOCKS, SECTOR_OF, SECTORS, GameConfig
from .scenario import Scenario, generate

DATA = Path(__file__).resolve().parent.parent / "data" / "real_halfyear.csv"
START, END = "2018-01-01", "2025-12-31"
FIRST_YEAR = 2018

# 게임의 종목 칸 번호 순서. 업종은 config.SECTOR_OF와 같다 (아래 assert로 확인).
REAL_STOCKS = (
    ("005930", "삼성전자", "반도체"),
    ("000660", "SK하이닉스", "반도체"),
    ("051910", "LG화학", "소재·2차전지"),
    ("005380", "현대차", "자동차"),
    ("012330", "현대모비스", "자동차"),
    ("105560", "KB금융", "금융"),
    ("032830", "삼성생명", "금융"),
    ("207940", "삼성바이오로직스", "바이오"),
    ("005490", "POSCO홀딩스", "소재·2차전지"),
    ("035420", "NAVER", "플랫폼"),
)
TICKERS = tuple(t for t, _, _ in REAL_STOCKS)
REAL_NAMES = tuple(n for _, n, _ in REAL_STOCKS)
assert len(REAL_STOCKS) == N_STOCKS
assert [SECTORS.index(s) for _, _, s in REAL_STOCKS] == list(SECTOR_OF), "실제 종목 업종이 게임 칸 업종과 다르다"


def half_year_returns(close: pd.DataFrame) -> pd.DataFrame:
    """일별 종가 [날짜, 종목] → 반기 수익률 [반기, 종목]. 첫 행은 직전 반기 말 종가(기준점)로만 쓴다."""
    close = close.sort_index()
    period = close.index.year.astype(str) + np.where(close.index.month <= 6, "H1", "H2")
    last = close.groupby(period).last()
    ret = last.pct_change().iloc[1:]
    ret.index.name = "period"
    return ret


def download() -> pd.DataFrame:
    import yfinance as yf

    closes = {}
    for t in TICKERS:
        h = yf.Ticker(f"{t}.KS").history(start="2017-12-01", end="2026-01-01", auto_adjust=True, actions=False)
        if h.empty:
            raise ValueError(f"{t} 시세를 받지 못했다")
        closes[t] = h["Close"].tz_localize(None)
    close = pd.DataFrame(closes).loc[:END]
    if close.isna().any().any():
        raise ValueError("종가가 비어 있는 날이 있다")
    return half_year_returns(close)


def save(ret: pd.DataFrame, path: Path = DATA) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = ret.reset_index().melt(id_vars="period", var_name="ticker", value_name="ret")
    out["name"] = out["ticker"].map(dict(zip(TICKERS, REAL_NAMES)))
    out = out.sort_values(["period", "ticker"], key=lambda c: c.map({t: i for i, t in enumerate(TICKERS)})
                          if c.name == "ticker" else c)
    header = (f"# 출처: Yahoo Finance 수정주가(auto_adjust=True), 받은 날 {datetime.now():%Y-%m-%d}\n"
              "# 반기 수익률 = 반기 마지막 거래일 종가 / 직전 반기 마지막 거래일 종가 - 1\n")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        out[["period", "ticker", "name", "ret"]].to_csv(f, index=False, float_format="%.6f")


def load(path: Path = DATA) -> tuple[np.ndarray, list[str]]:
    """반기 수익률 [연도, 반기, 종목]과 반기 이름 목록."""
    df = pd.read_csv(path, comment="#", dtype={"ticker": str})
    wide = df.pivot(index="period", columns="ticker", values="ret").reindex(columns=list(TICKERS))
    if wide.isna().any().any() or len(wide) % 2:
        raise ValueError("실제 데이터가 비어 있거나 반기 수가 홀수다")
    return wide.to_numpy().reshape(-1, 2, N_STOCKS), list(wide.index)


def real_years(path: Path = DATA) -> int:
    return load(path)[0].shape[0]


def real_scenario(cfg: GameConfig, seed: int, n_players: int, path: Path = DATA) -> Scenario:
    """주사위는 시드로 뽑고, 주가는 실제 반기 수익률을 그대로 쓴다. 사건 카드는 없다."""
    ret, _ = load(path)
    if cfg.years != ret.shape[0]:
        raise ValueError(f"실제 데이터는 {ret.shape[0]}년치다 (설정 {cfg.years}년)")
    scn = generate(cfg, [seed], n_players=n_players, shared_dice=False)
    scn.ret = ret[None].copy()
    scn.base_ret = scn.ret.copy()
    scn.card = np.full_like(scn.card, -1)
    scn.event_effect = np.zeros_like(scn.event_effect)
    return scn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATA)
    a = ap.parse_args()
    ret = download()
    save(ret, a.out)
    print(f"{len(ret)}개 반기 ({ret.index[0]}~{ret.index[-1]}) → {a.out}")
    print((ret * 100).round(1).rename(columns=dict(zip(TICKERS, REAL_NAMES))).to_string())


if __name__ == "__main__":
    main()
