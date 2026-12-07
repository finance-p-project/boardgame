"""실제 시장 모드: 반기 수익률 계산, 저장된 데이터, 실제 주가로 한 판 진행."""
from pathlib import Path

import numpy as np
import pandas as pd

from boardgame.config import N_STOCKS, SECTOR_OF, SECTORS
from boardgame.demo import Demo
from boardgame.engine import Game
from boardgame.realdata import REAL_STOCKS, half_year_returns, load, real_scenario
from boardgame.config import GameConfig
from tests.test_demo import play_out

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_half_year_returns_use_last_close_of_each_half():
    days = pd.to_datetime(["2017-12-28", "2018-03-02", "2018-06-29", "2018-07-02", "2018-12-28"])
    close = pd.DataFrame({"A": [100, 150, 120, 999, 90], "B": [10, 10, 11, 11, 22]}, index=days)
    r = half_year_returns(close)
    assert list(r.index) == ["2018H1", "2018H2"]
    assert np.allclose(r["A"], [0.2, -0.25]) and np.allclose(r["B"], [0.1, 1.0])


def test_saved_data_is_complete():
    ret, periods = load()
    assert ret.shape == (8, 2, N_STOCKS) and np.isfinite(ret).all()
    assert periods[0] == "2018H1" and periods[-1] == "2025H2"
    assert (ret > -1).all()
    # 실제 종목의 업종이 게임 칸의 업종과 같다
    assert [SECTORS.index(s) for _, _, s in REAL_STOCKS] == list(SECTOR_OF)


def test_real_scenario_uses_real_returns_and_no_events():
    ret, _ = load()
    cfg = GameConfig(years=8)
    scn = real_scenario(cfg, seed=3, n_players=4)
    assert np.array_equal(scn.ret[0], ret) and (scn.card == -1).all()
    # 아무것도 안 하고 들고만 있으면: 실제 수익률로 자산이 늘어난다
    g = Game(cfg, scn)
    while not g.done:
        g.settle()
    hold = (np.prod(1 + ret.reshape(-1, N_STOCKS), axis=0) * cfg.start_cash / N_STOCKS).sum()
    assert np.isclose(g.wealth()[0, 0], hold)


def test_real_demo_plays_to_the_end():
    d = Demo(seed=5, real=True)
    assert d.real and d.cfg.years == 8 and d.names[0] == "삼성전자"
    play_out(d)
    assert d.phase == "final" and not d.events


def test_app_real_mode_starts():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    next(r for r in at.radio if r.label == "시장").set_value("실제 시장 (코스피 10종목)").run()
    next(b for b in at.button if "게임 시작" in b.label).click().run()
    assert not at.exception
    d = at.session_state["demo"]
    assert d.real and d.cfg.years == 8
    assert any("실제 코스피" in m.value for m in at.markdown)
