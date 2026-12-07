"""시연 앱의 numpy 정책이 학습에 쓴 PyTorch 정책과 같은 선택을 하는지."""
from pathlib import Path

import numpy as np
import pytest

from boardgame.config import GameConfig
from boardgame.engine import Game
from boardgame.infer import NumpyAgent, NumpyPolicy
from boardgame.scenario import generate

torch = pytest.importorskip("torch")
from boardgame.policy import AgentPolicy  # noqa: E402
from boardgame.strategies import AgentStrategy, play  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models" / "main"


@pytest.mark.parametrize("mode", ["individual", "joint"])
def test_numpy_matches_torch(mode):
    pt = MODELS / f"{mode}_s0.pt"
    if not pt.exists():
        pytest.skip("학습된 모델 없음")
    cfg = GameConfig()
    seeds = range(200)
    a = play(Game(cfg, generate(cfg, seeds)), [AgentStrategy(AgentPolicy.load(pt), mode)])
    b = play(Game(cfg, generate(cfg, seeds)), [NumpyAgent(NumpyPolicy.load(pt.with_suffix(".npz")))])
    assert np.allclose(a.wealth(), b.wealth(), rtol=1e-5)
    assert np.allclose(np.stack(a.alloc_hist), np.stack(b.alloc_hist), atol=1e-5)


def test_untrained_numpy_policy_is_equal_weight():
    cfg = GameConfig(years=2)
    g = Game(cfg, generate(cfg, range(3)))
    agent = NumpyAgent(NumpyPolicy.untrained())
    assert np.allclose(agent.rebalance_weights(g, 0), 0.1)
    assert np.allclose(agent.square_target(g, 0, np.zeros(3, int), None), 0.1)


def test_save_writes_npz(tmp_path):
    pol = AgentPolicy()
    pol.save(tmp_path / "m.pt")
    assert (tmp_path / "m.npz").exists()
    obs = np.random.default_rng(0).standard_normal((4, 43)).astype(np.float32)
    zt, ut = (x.detach().numpy() for x in pol(torch.from_numpy(obs)))
    zn, un = NumpyPolicy.load(tmp_path / "m.npz")(obs)
    assert np.allclose(zt, zn, atol=1e-5) and np.allclose(ut, un, atol=1e-5)
