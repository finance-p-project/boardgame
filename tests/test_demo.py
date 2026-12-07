from pathlib import Path

import numpy as np

from boardgame.config import ALLIN, SQUARE_STOCK, SQUARE_TYPE, STOCK
from boardgame.demo import HUMAN, Demo

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def play_out(d: Demo) -> None:
    while d.phase != "final":
        if d.phase == "roll":
            d.roll_dice()
        elif d.phase == "act":
            if SQUARE_TYPE[d.square] == STOCK:
                d.act_stock(min(0.3, d.max_stock_weight(int(SQUARE_STOCK[d.square]))))
            else:
                assert SQUARE_TYPE[d.square] == ALLIN
                d.act_allin("buy", 0)
        elif d.phase == "settle1":
            d.settle_first()
        elif d.phase == "ai":
            if d.ai_next < 4:
                d.ai_step()
            else:
                d.end_round()
        elif d.phase == "rebalance":
            d.confirm_rebalance(np.full(10, 0.08))
        elif d.phase == "ai_rebalance":
            d.settle_second()
        elif d.phase == "yearend":
            d.next_year()


def test_demo_plays_to_the_end(tmp_path):
    d = Demo(years=3, seed=7, models_dir=tmp_path)  # 모델이 없어도 끝까지 돈다
    assert not d.trained
    play_out(d)
    rep = d.report()
    assert rep["path"].shape == (7, 4)
    assert (d.wealth() > 0).all() and (d.game.cash >= -1e-6).all()
    # 사람이 조정 기회에 80%만 담았으므로 하반기에는 현금 20%
    assert np.isclose(d.game.alloc_hist[-1][0, HUMAN].sum(), 0.8, atol=1e-6)


def test_demo_same_seed_same_market():
    a, b = Demo(years=3, seed=11), Demo(years=3, seed=11)
    play_out(a)
    play_out(b)
    assert np.allclose(a.wealth(), b.wealth())
    assert np.array_equal(a.game.scn.ret, b.game.scn.ret)


def test_app_full_game():
    """화면을 실제로 눌러서 3년짜리 한 판을 끝까지 진행한다."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    next(r for r in at.radio if r.label == "게임 길이").set_value("3년 · 짧게")
    next(b for b in at.button if b.proto.type == "primary").click().run()
    for _ in range(200):
        assert not at.exception, at.exception
        d = at.session_state.demo
        if d.phase == "final":
            break
        primary = [b for b in at.main.button if b.proto.type == "primary"]
        assert len(primary) == 1, (d.phase, [b.label for b in at.main.button])
        primary[0].click().run()
    assert at.session_state.demo.phase == "final"
    assert not at.exception
    assert any("우승" in t.value or "1등" in t.value for t in at.title)


def test_app_choices_change_the_game():
    """'직접 정하기'로 비중을 바꾸면 그대로 반영되고, 합계가 100%를 넘으면 확정할 수 없다."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    next(r for r in at.radio if r.label == "게임 길이").set_value("3년 · 짧게")
    next(b for b in at.button if b.proto.type == "primary").click().run()
    for _ in range(20):
        if at.session_state.demo.phase == "rebalance":
            break
        next(b for b in at.main.button if b.proto.type == "primary").click().run()
    mode = next(r for r in at.radio if r.key == "rbm_0")
    mode.set_value("직접 정하기").run()
    sliders = [s for s in at.slider if s.key and s.key.startswith("rb_0_")]
    assert len(sliders) == 10
    for s in sliders:
        s.set_value(20)
    at.run()
    confirm = next(b for b in at.main.button if b.proto.type == "primary")
    assert confirm.disabled  # 합계 200%
    sliders = [s for s in at.slider if s.key and s.key.startswith("rb_0_")]  # 다시 그린 뒤의 위젯
    for s in sliders:
        s.set_value(50 if s.key == "rb_0_0" else 0)
    at.run()
    confirm = next(b for b in at.main.button if b.proto.type == "primary")
    assert not confirm.disabled
    confirm.click().run()
    d = at.session_state.demo
    assert d.phase == "ai_rebalance"  # 다음 화면: AI들이 어떻게 나눴나
    assert not at.exception
    held = d.rebal["after"][HUMAN]
    assert abs(held[0] - 0.5) < 1e-6 and abs(held[1:].sum()) < 1e-6
    assert any("AI들은 이렇게 나눴어요" in m.value for m in at.markdown)


def human_pass(d: Demo) -> None:
    d.roll_dice()
    if d.phase == "act":
        d.act_stock(None) if SQUARE_TYPE[d.square] == STOCK else d.act_allin("pass")


def test_ai_turns_are_recorded_one_by_one():
    d = Demo(years=2, seed=3)
    human_pass(d)
    assert d.phase == "ai" and [m["p"] for m in d.round_moves()] == [HUMAN]
    for p in (1, 2, 3):
        mv = d.ai_step()
        assert mv["p"] == p and d.pos[p] == mv["square"]
        assert 1 <= min(mv["dice"]) and max(mv["dice"]) <= 6
        if mv["stock"] >= 0:
            assert mv["after"] is not None
    assert [m["p"] for m in d.round_moves()] == [0, 1, 2, 3]
    d.end_round()
    assert d.phase == "roll" and d.roll == 1
    # 같은 판이면 AI를 한 명씩 보든 한 번에 보든 결과가 같다
    e = Demo(years=2, seed=3)
    human_pass(e)
    e.ai_all()
    assert np.allclose(e.wealth(), d.wealth()) and e.pos == d.pos
