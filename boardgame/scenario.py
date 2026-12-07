"""판(시나리오) 생성기: 주사위, 사건 카드, 반기 수익률을 시드에서 미리 만든다.

게임에서 참가자의 선택은 시장에 영향을 주지 않으므로, 한 판의 운(주사위·사건·주가)은
시드만으로 전부 결정된다. 그래서 같은 시드를 쓰면 모든 전략이 정확히 같은 판을 겪는다.

수익률 = 시장 전체 + 업종(약한 추세 포함) + 종목 고유 + 사건 카드 효과(상반기에 반영)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    EVENT, EVENT_MATRIX, N_CARDS, N_SECTORS, N_SQUARES, N_STOCKS, SECTOR_OF,
    SQUARE_TYPE, GameConfig,
)


@dataclass
class Scenario:
    cfg: GameConfig
    dice: np.ndarray          # [B, Y, R, P, 2] 주사위 눈
    pos: np.ndarray           # [B, Y, R, P] 이동 후 도착 칸
    card: np.ndarray          # [B, Y, R, P] 그 도착으로 공개된 사건 카드 (-1 = 없음)
    ret: np.ndarray           # [B, Y, 2, N] 최종 반기 수익률 (사건 효과 포함)
    base_ret: np.ndarray      # [B, Y, 2, N] 사건 효과를 뺀 수익률
    event_effect: np.ndarray  # [B, Y, N] 그해 사건 효과 합계

    @property
    def n_games(self) -> int:
        return self.ret.shape[0]

    @property
    def n_players(self) -> int:
        return self.pos.shape[3]


def _draw(ss: np.random.SeedSequence, B: int, Y: int, R: int, Pd: int):
    """주가·주사위·카드를 서로 다른 난수 흐름에서 뽑는다 (참가자 수가 달라도 주가는 같다)."""
    s_price, s_dice, s_card = ss.spawn(3)
    g = np.random.default_rng(s_price)
    market = g.standard_normal((B, Y * 2))
    sector = g.standard_normal((B, Y * 2, N_SECTORS))
    idio = g.standard_normal((B, Y * 2, N_STOCKS))
    dice = np.random.default_rng(s_dice).integers(1, 7, size=(B, Y, R, Pd, 2))
    card = np.random.default_rng(s_card).integers(0, N_CARDS, size=(B, Y, R, Pd))
    return market, sector, idio, dice, card


def _build(cfg: GameConfig, raw, n_players: int, shared_dice: bool) -> Scenario:
    market, sector, idio, dice, card = raw
    m = cfg.market
    B, T = market.shape
    Y, R = cfg.years, cfg.rolls_per_year
    Pd = dice.shape[3]

    # 업종 움직임: 평균 0, 표준편차 sector_sd인 AR(1) → 지난 반기에 좋았던 업종이 조금 더 좋다
    dev = np.empty((B, T, N_SECTORS))
    dev[:, 0] = m.sector_sd * sector[:, 0]
    innov = np.sqrt(1.0 - m.trend**2) * m.sector_sd
    for t in range(1, T):
        dev[:, t] = m.trend * dev[:, t - 1] + innov * sector[:, t]
    vol = np.asarray(m.vol_scale)
    sec = (np.asarray(m.sector_mean) + dev * vol)[:, :, SECTOR_OF]
    base = m.market_mean + m.market_sd * market[:, :, None] + sec + m.idio_sd * vol[SECTOR_OF] * idio
    base = base.reshape(B, Y, 2, N_STOCKS)

    # 말 위치: 주사위 합을 누적 (위치는 해가 바뀌어도 이어진다)
    steps = dice.sum(-1).reshape(B, Y * R, Pd)
    pos = (np.cumsum(steps, axis=1) % N_SQUARES).reshape(B, Y, R, Pd)

    # 사건 카드: 사건 칸에 도착하면 공개. 한 해 최대 max_events_per_year장.
    is_evt = (SQUARE_TYPE[pos] == EVENT).reshape(B, Y, R * Pd)
    active = is_evt & (np.cumsum(is_evt, axis=2) <= cfg.max_events_per_year)
    if not m.events_enabled:
        active[:] = False
    card = np.where(active.reshape(B, Y, R, Pd), card, -1)
    effect = EVENT_MATRIX[card].sum(axis=(2, 3))  # 카드 -1은 0행

    ret = base.copy()
    ret[:, :, 0] += effect
    ret = np.maximum(ret, m.min_return)
    base = np.maximum(base, m.min_return)

    if shared_dice and n_players > 1:
        # 연구용: 모두 같은 주사위 → 같은 칸. 카드는 그 굴림에 한 장만(첫 참가자 자리에 기록).
        dice = np.repeat(dice, n_players, axis=3)
        pos = np.repeat(pos, n_players, axis=3)
        full = np.full((B, Y, R, n_players), -1)
        full[..., 0] = card[..., 0]
        card = full
    return Scenario(cfg, dice, pos, card, ret, base, effect)


def generate(cfg: GameConfig, seeds, n_players: int = 1, shared_dice: bool = True) -> Scenario:
    """판 번호(=시드)마다 한 판씩 만든다. 같은 시드면 항상 같은 판."""
    Pd = 1 if shared_dice else n_players
    raws = [_draw(np.random.SeedSequence(int(s)), 1, cfg.years, cfg.rolls_per_year, Pd)
            for s in np.atleast_1d(seeds)]
    raw = tuple(np.concatenate(parts, axis=0) for parts in zip(*raws))
    return _build(cfg, raw, n_players, shared_dice)


def generate_batch(cfg: GameConfig, n_games: int, entropy, n_players: int = 1,
                   shared_dice: bool = True) -> Scenario:
    """학습용: 난수 흐름 하나에서 여러 판을 한꺼번에 만든다 (빠름)."""
    Pd = 1 if shared_dice else n_players
    raw = _draw(np.random.SeedSequence(entropy), n_games, cfg.years, cfg.rolls_per_year, Pd)
    return _build(cfg, raw, n_players, shared_dice)
