import numpy as np
import torch

from boardgame.config import N_STOCKS, GameConfig
from boardgame.engine import Game
from boardgame.policy import OBS_DIM, AgentPolicy, build_obs
from boardgame.scenario import generate
from boardgame.strategies import AgentStrategy, EqualWeight, play
from boardgame.train import TrainConfig, compute_reward, train


def test_untrained_policy_starts_at_equal_weight():
    cfg = GameConfig()
    game = Game(cfg, generate(cfg, range(4)))
    assert build_obs(game, 0, 0.0).shape == (4, OBS_DIM)
    w = AgentStrategy(AgentPolicy(), "x").rebalance_weights(game, 0)
    assert np.allclose(w, 0.1)


def test_reward_definitions():
    cfg = GameConfig()
    game = Game(cfg, generate(cfg, range(8)))
    strat = AgentStrategy(AgentPolicy(), "x", sample=True, generator=torch.Generator().manual_seed(0))
    seen = []

    def on_settle(g, year, half):
        ind = compute_reward("individual", g, year, half, strat)
        joint = compute_reward("joint", g, year, half, strat)
        team = compute_reward("team", g, year, half, strat)
        # ③ = log(1 + Σcⱼ), 모든 에이전트가 같은 값
        assert np.allclose(joint, np.log1p(ind.sum(1))[:, None])
        assert team.shape == (8, N_STOCKS) and np.isfinite(team).all()
        seen.append(half)

    play(game, [strat], on_settle)
    assert len(seen) == 20
    assert len(strat.records) > 10


def test_training_is_reproducible_and_modes_share_setup():
    cfg = GameConfig(years=3)
    tc = TrainConfig(updates=3, batch=16)
    a, _ = train("joint", 1, cfg, tc)
    b, _ = train("joint", 1, cfg, tc)
    for x, y in zip(a.parameters(), b.parameters()):
        assert torch.equal(x, y)
    c, _ = train("individual", 1, cfg, tc)
    assert [p.shape for p in a.parameters()] == [p.shape for p in c.parameters()]


def test_save_load_roundtrip(tmp_path):
    cfg = GameConfig(years=2)
    pol, _ = train("individual", 0, cfg, TrainConfig(updates=2, batch=8))
    pol.save(tmp_path / "m.pt", mode="individual")
    pol2 = AgentPolicy.load(tmp_path / "m.pt")
    scn = generate(cfg, range(5), n_players=2)
    g = play(Game(cfg, scn), [AgentStrategy(pol, "a"), AgentStrategy(pol2, "b")])
    assert np.allclose(g.wealth()[:, 0], g.wealth()[:, 1])


def test_same_game_for_all_strategies():
    """세 전략이 한 판에 같이 앉아도, 혼자 앉아도 결과가 같다 (서로 영향을 주지 않는다)."""
    cfg = GameConfig()
    seeds = range(10)
    together = play(Game(cfg, generate(cfg, seeds, n_players=3)), [EqualWeight()] * 3)
    alone = play(Game(cfg, generate(cfg, seeds)), [EqualWeight()])
    assert np.allclose(together.wealth()[:, 2], alone.wealth()[:, 0])
