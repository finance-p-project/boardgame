import numpy as np

from boardgame.config import (
    ALLIN, BLANK, EVENT, N_STOCKS, SECTOR_OF, SQUARE_STOCK, SQUARE_TYPE, START, STOCK,
    GameConfig, MarketConfig,
)
from boardgame.engine import Game
from boardgame.scenario import generate, generate_batch
from boardgame.strategies import EqualWeight, play


def test_board_layout():
    assert len(SQUARE_TYPE) == 24
    counts = {t: int((SQUARE_TYPE == t).sum()) for t in (START, STOCK, EVENT, ALLIN, BLANK)}
    assert counts == {START: 1, STOCK: 10, EVENT: 8, ALLIN: 2, BLANK: 3}
    assert sorted(SQUARE_STOCK[SQUARE_STOCK >= 0]) == list(range(N_STOCKS))


def test_same_seed_same_game():
    cfg = GameConfig()
    a, b = generate(cfg, [5, 6]), generate(cfg, [5, 6])
    assert np.array_equal(a.ret, b.ret) and np.array_equal(a.pos, b.pos) and np.array_equal(a.card, b.card)
    assert not np.array_equal(a.ret[0], a.ret[1])
    # 한 판씩 만들어도, 묶어서 만들어도 같은 판
    assert np.array_equal(generate(cfg, [6]).ret[0], a.ret[1])
    # 참가자 수가 달라도 주가(사건 제외)는 같다
    assert np.array_equal(generate(cfg, [5], n_players=4, shared_dice=False).base_ret[0], a.base_ret[0])
    ga = play(Game(cfg, a), [EqualWeight()])
    gb = play(Game(cfg, b), [EqualWeight()])
    assert np.array_equal(ga.wealth(), gb.wealth())


def test_shared_dice_same_squares_and_events():
    scn = generate(GameConfig(), range(20), n_players=3, shared_dice=True)
    assert (scn.pos == scn.pos[..., :1]).all()
    assert (scn.card[..., 1:] == -1).all()
    assert ((scn.card >= 0).sum(axis=(2, 3)) <= 2).all()
    # 카드는 사건 칸에서만 나온다
    assert (SQUARE_TYPE[scn.pos[scn.card >= 0]] == EVENT).all()


def test_contributions_sum_to_account_return():
    """검산: Σcᵢ가 계좌 수익률과 일치한다 (매매 비용 포함)."""
    cfg = GameConfig()
    rng = np.random.default_rng(0)
    game = Game(cfg, generate(cfg, range(50)))

    class Random:
        def square_target(self, g, p, stock, mask):
            return rng.uniform(0, 0.6, g.B)

        def rebalance_weights(self, g, p):
            w = rng.dirichlet(np.ones(N_STOCKS + 1), g.B)
            return w[:, :N_STOCKS]  # 나머지는 현금

    checks = []

    def on_settle(g, year, half):
        checks.append(np.abs(g.contrib.sum(-1) - g.period_ret).max())
        assert (g.cash >= -1e-6).all() and (g.h >= -1e-6).all()

    play(game, [Random()], on_settle)
    assert len(checks) == 20 and max(checks) < 1e-9
    # 자산 경로를 반기 수익률로 다시 곱해도 최종 자산이 나온다
    path = np.stack(game.wealth_hist)[:, :, 0]
    assert np.allclose(path[-1], game.wealth()[:, 0])


def test_cost_accounting():
    cfg = GameConfig()
    game = Game(cfg, generate(cfg, [1]))
    w = np.full((1, N_STOCKS), 0.1)
    # 시작: 수수료 없이 10%씩 들고 있고 현금 0
    assert np.allclose(game.weights()[0], 0.1) and np.allclose(game.cash, 0)
    assert np.isclose(game.wealth()[0, 0], cfg.start_cash) and game.cost_total.sum() == 0
    # 같은 비중으로 다시 조정하면 비용이 없다
    game.rebalance(0, w)
    assert game.cost_total[0, 0] == 0
    # 풀매도 → 전부 현금, 비용 = 0.2% × 매도액
    held = game.h[0, 0].sum()
    game.rebalance(0, np.zeros((1, N_STOCKS)))
    assert np.allclose(game.h[0, 0], 0) and np.isclose(game.cash[0, 0], game.wealth()[0, 0])
    assert np.isclose(game.cost_total[0, 0], 0.002 * held)
    # 현금에서 다시 10%씩 매수: 자산 = 매수 전 − 비용, 현금 0
    before, c0 = game.wealth()[0, 0], game.cost_total[0, 0]
    game.rebalance(0, w)
    cost = game.cost_total[0, 0] - c0
    assert np.isclose(cost, 0.002 * game.h[0, 0].sum())
    assert np.isclose(game.wealth()[0, 0], before - cost) and abs(game.cash[0, 0]) < 1e-3


def test_stock_square_trade_funds_from_other_stocks():
    """주식 칸: 현금이 모자라면 나머지 종목을 비율대로 팔아 사고, 팔면 나머지 종목을 비율대로 산다."""
    cfg = GameConfig()
    game = Game(cfg, generate(cfg, [1]))
    game.h[0, 0] = np.array([1, 1, 1, 2, 1, 1, 1, 1, 0.5, 0.5]) * 1e6  # 나머지 종목 비중이 서로 다르게
    rest = np.arange(N_STOCKS) != 4

    def ratios():
        o = game.h[0, 0, rest]
        return o / o.sum()

    before = ratios()
    game.trade_stock(0, np.array([4]), np.array([0.3]))     # 현금 0에서 30%로
    assert np.isclose(game.weights()[0, 0, 4], 0.3)
    assert np.allclose(ratios(), before) and abs(game.cash[0, 0]) < 1e-3
    bought = 0.3 * game.wealth()[0, 0] - 1e6
    # 수수료 = 0.2% × (산 금액 + 판 금액), 판 금액 = 산 금액 + 수수료
    cost = game.cost_total[0, 0]
    assert np.isclose(cost, 0.002 * (bought + bought + cost))
    assert np.isclose(game.wealth()[0, 0], cfg.start_cash - game.cost_total[0, 0])

    game.trade_stock(0, np.array([4]), np.array([0.0]))     # 모두 팔기 → 나머지 종목에 비율대로
    assert np.isclose(game.h[0, 0, 4], 0) and abs(game.cash[0, 0]) < 1e-3
    assert np.allclose(ratios(), before)

    # 현금이 있으면 현금을 먼저 쓴다
    game.rebalance(0, np.full((1, N_STOCKS), 0.08))         # 현금 20%
    held = game.h[0, 0].copy()
    game.trade_stock(0, np.array([4]), np.array([0.18]))    # +10%p는 현금으로 충분
    # 나머지 종목은 수수료만큼(0.2% × 산 금액)만 줄어든다
    assert np.allclose(game.h[0, 0, rest], held[rest], rtol=1e-3) and game.cash[0, 0] > 0
    # mask가 False인 판은 그대로
    h0, c0 = game.h.copy(), game.cash.copy()
    game.trade_stock(0, np.array([2]), np.array([0.5]), np.array([False]))
    assert np.array_equal(game.h, h0) and np.array_equal(game.cash, c0)


def test_return_statistics():
    """제안값의 상관 구조: 같은 업종 ≈ 0.6, 다른 업종 ≈ 0.4, 업종 추세는 양(+)."""
    cfg = GameConfig(market=MarketConfig(events_enabled=False))
    scn = generate_batch(cfg, 20000, 123)
    r = scn.ret.reshape(-1, N_STOCKS)
    corr = np.corrcoef(r.T)
    same = SECTOR_OF[:, None] == SECTOR_OF[None, :]
    off = ~np.eye(N_STOCKS, dtype=bool)
    assert 0.55 < corr[same & off].mean() < 0.75
    assert 0.25 < corr[~same].mean() < 0.45
    semi, fin = r[:, 0], r[:, 5]
    assert semi.mean() > fin.mean() and semi.std() > fin.std()
    assert abs(r.mean() - 0.045) < 0.01
    # 약한 추세: 업종 평균 수익률(시장 제거)의 반기 간 자기상관이 양수
    x = scn.ret[..., :3].mean(-1) - scn.ret[..., 5:7].mean(-1)  # 반도체 − 금융
    x = x.reshape(len(x), -1)
    ac = np.corrcoef(x[:, :-1].ravel(), x[:, 1:].ravel())[0, 1]
    assert 0.1 < ac < 0.4


def test_coupling_levels_keep_total_variance():
    base = MarketConfig()
    for level in ("weak", "medium", "strong"):
        m = base.with_coupling(level)
        assert np.isclose(m.sector_sd**2 + m.idio_sd**2, 0.10**2 + 0.12**2)
    assert base.with_coupling("medium") == base


def test_events_apply_to_first_half_only():
    cfg = GameConfig()
    scn = generate(cfg, range(200))
    diff = scn.ret - scn.base_ret
    assert np.abs(diff[:, :, 1]).max() == 0
    has = (scn.card >= 0).any(axis=(2, 3))
    assert has.any() and np.abs(diff[:, :, 0][~has]).max() == 0


def test_simplified_mode_without_board():
    """축소안: 이동 단계 없이 '조정 기회 + 정산'만."""
    cfg = GameConfig(rolls_per_year=0)
    game = play(Game(cfg, generate(cfg, range(5))), [EqualWeight()])
    assert len(game.wealth_hist) == 21
