"""시연용 게임 화면.  실행:  streamlit run app.py

사람 1명 + AI 3명(① 동일 비중, ② 개별 보상, ③ 공동 보상)이 같은 판에서 한 판을 둔다.
발표·체험용이며, 연구 결론의 근거로 쓰지 않는다 (결론은 boardgame.experiments의 1,000판 비교).

화면 원칙: 지금 할 일은 한 곳에 하나만, 숫자 표보다 그림 막대, 직접 입력보다 고르기.
"""
import time

import numpy as np
import pandas as pd
import streamlit as st

from boardgame.config import (
    ALLIN, EVENT, EVENT_CARDS, N_SQUARES, N_STOCKS, SECTOR_OF, SECTOR_ONEHOT, SECTORS,
    SQUARE_STOCK, SQUARE_TYPE, START, STOCK, STOCK_NAMES, describe_card,
)
from boardgame.demo import HUMAN, PLAYERS, Demo, square_name

st.set_page_config(page_title="같은 시장, 다른 선택", page_icon="🎲", layout="wide")

PLAYER_COLOR = ("#6a4ce2", "#257de0", "#f47230", "#00b894")
PLAYER_TAG = ("나", "①", "②", "③")
PLAYER_NAME = ("나", "동일 비중", "개별 보상 AI", "공동 보상 AI")  # 번호는 말(토큰)이 보여 준다
PLAYER_DESC = (
    "직접 플레이",
    "언제나 10종목에 10%씩 골고루 담아요",
    "종목마다 AI가 하나씩. 각자 '내 종목이 번 돈'만 보고 배웠어요",
    "종목마다 AI가 하나씩. 다 같이 '계좌 전체가 번 돈'을 보고 배웠어요",
)
SECTOR_COLOR = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
CASH_COLOR = "#8a8a8a"
STEPS = ("🎲 내 차례", "🤖 AI 차례", "📊 상반기 결과", "🧺 비중 정하기", "🤖 AI 비중", "📊 하반기 결과")
STEP_OF = {"roll": 0, "act": 0, "ai": 1, "settle1": 2, "rebalance": 3, "ai_rebalance": 4, "yearend": 5}
# 주사위 눈 위치 (3×3 칸의 행, 열)
PIPS = {1: [(2, 2)], 2: [(1, 1), (3, 3)], 3: [(1, 1), (2, 2), (3, 3)], 4: [(1, 1), (1, 3), (3, 1), (3, 3)],
        5: [(1, 1), (1, 3), (2, 2), (3, 1), (3, 3)], 6: [(1, 1), (1, 3), (2, 1), (2, 3), (3, 1), (3, 3)]}
AUTO_DELAY = 1.4  # '자동으로 넘기기'에서 AI 한 명을 보여 주는 시간(초)
YEAR_OPTIONS = {"3년 · 짧게": 3, "5년 · 보통": 5, "10년 · 전체": 10}

CSS = """<style>
.steps{display:flex;gap:6px;margin:2px 0 12px}
.step{flex:1;padding:9px 6px;border-radius:8px;background:#f1f1f1;color:#8a8a8a;font-size:14px;text-align:center}
.step.on{background:#6a4ce2;color:#fff;font-weight:700}
.step.done{background:#e8e3fb;color:#4b3aa8}
.bar{display:flex;height:24px;border-radius:6px;overflow:hidden;background:#eee}
.seg{display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;white-space:nowrap;
     overflow:hidden;border-right:2px solid #fff}
.legend{margin-top:4px}.legend span{display:inline-block;margin-right:10px;font-size:12px;color:#666}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.rank{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.rk{flex:1;min-width:140px;border:1px solid #e3e3e3;border-radius:10px;padding:7px 12px;background:#fff;color:#191919}
.rk.me{border:2px solid #6a4ce2}
.rk .who{font-size:13px;color:#555}.rk .amt{font-size:17px;font-weight:700}
.up{color:#d32f2f;font-weight:600}.down{color:#1565c0;font-weight:600}
.prow{margin:8px 0 2px;font-size:14px}
.tok{display:inline-flex;align-items:center;justify-content:center;width:19px;height:19px;border-radius:50%;
     color:#fff;font-size:10px;font-weight:700;border:2px solid #fff;box-shadow:0 0 0 1px #0003;margin-right:1px}
.board{display:grid;grid-template-columns:repeat(7,1fr);grid-template-rows:repeat(7,62px);gap:4px;color:#191919}
.cell{background:#fff;border:1px solid #d8d8d8;border-radius:6px;padding:4px 5px;position:relative;overflow:hidden}
.cell.event{background:#fff6e0}.cell.allin{background:#fde8e8}.cell.blank{background:#f3f3f3}
.cell.here{outline:3px solid #6a4ce2;outline-offset:-2px}
.nm{font-size:12px;font-weight:600;line-height:1.2}.sub{font-size:11px;color:#666}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:3px}
.toks{position:absolute;left:3px;bottom:3px}
.center{grid-row:2/7;grid-column:2/7;background:#fafafa;border:1px dashed #d8d8d8;border-radius:8px;
        padding:12px 16px;overflow:auto;color:#191919}
.yr{font-size:24px;font-weight:700}.ev{font-size:13px;margin:3px 0}
.lgs{margin-top:10px;font-size:12px;line-height:2}
.turn{border-left:6px solid #ccc;background:#fafafa;border-radius:8px;padding:10px 14px;margin:6px 0;color:#191919}
.turn .dice{display:flex;gap:14px;padding:8px 4px 6px}
/* 🎲 이모지 색감의 평면 주사위: 흰 면에 보라 눈, 1은 빨간 눈. */
.dw{display:inline-flex;gap:var(--g,10px);vertical-align:middle}
.die{--s:40px;width:var(--s);height:var(--s);border-radius:22%;display:grid;
  grid-template:repeat(3,1fr)/repeat(3,1fr);padding:11%;box-sizing:border-box;
  background:linear-gradient(160deg,#ffffff 0%,#f4f1fb 70%,#e9e4f6 100%);
  box-shadow:0 0 0 1px #ddd6ef,0 2px 4px rgba(74,50,160,.18)}
.die i{width:100%;height:100%;border-radius:50%;place-self:center;
  background:radial-gradient(circle at 40% 35%,#8a6be0,#4a32a0)}
.die i.one{transform:scale(1.7);background:radial-gradient(circle at 40% 35%,#ff6f8e,#d8204f)}
.turn .arrive{display:inline-block;margin-top:4px;padding:3px 10px;border-radius:999px;font-size:15px;
  background:color-mix(in srgb,var(--c) 14%,#fff);border:2px solid var(--c);color:#191919}
.turn .res{font-size:15px;margin-top:6px}.turn .why{font-size:12px;color:#666;margin-top:4px}
.mrow{font-size:13px;padding:5px 0;border-bottom:1px solid #eee;color:#191919}
.mrow .dw{--g:4px;margin:0 2px}
.chips{display:flex;gap:6px;margin:4px 0 8px}
.chip{flex:1;text-align:center;font-size:12px;padding:4px;border-radius:14px;background:#f1f1f1;color:#999}
.chip.done{background:#e8e3fb;color:#4b3aa8}.chip.now{background:#6a4ce2;color:#fff;font-weight:700}
</style>"""


# ── 작은 도우미 ─────────────────────────────────────────────────────────────
# 이번 실행에서 쓰는 종목 이름과 시장 종류 (main()이 게임에 맞게 정한다)
NAMES = STOCK_NAMES
REAL = False


def won(x: float) -> str:
    return f"{x / 10_000:,.0f}만 원"


def pct(x: float) -> str:
    """오르면 빨강 ▲, 내리면 파랑 ▼ (국내 주식 화면 관례)."""
    cls = "up" if x > 0.0005 else "down" if x < -0.0005 else ""
    arrow = "▲" if x > 0.0005 else "▼" if x < -0.0005 else ""
    return f"<span class='{cls}'>{arrow}{abs(x):.1%}</span>"


def ranks(W) -> np.ndarray:
    return pd.Series(-np.asarray(W)).rank(method="min").astype(int).to_numpy()


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def sector_bar(w) -> str:
    """종목 비중 → 업종별 가로 막대 (남는 부분은 현금)."""
    sec = np.asarray(w) @ SECTOR_ONEHOT
    cash = max(0.0, 1.0 - sec.sum())
    parts = [(SECTORS[i], v, SECTOR_COLOR[i]) for i, v in enumerate(sec)] + [("현금", cash, CASH_COLOR)]
    segs = ""
    for name, v, c in parts:
        if v < 0.002:
            continue
        label = f"{name} {v:.0%}" if v >= 0.16 else f"{v:.0%}" if v >= 0.07 else ""
        ink = "#0b0b0b" if c == SECTOR_COLOR[3] else "#fff"
        segs += (f"<div class='seg' style='width:{v * 100:.2f}%;background:{c};color:{ink}' "
                 f"title='{name} {v:.0%}'>{label}</div>")
    return f"<div class='bar'>{segs}</div>"


def holdings_sidebar(d: Demo) -> str:
    """오른쪽 사이드바: 참가자마다 지금 들고 있는 종목 비중을 가로 막대로 (화면이 바뀔 때마다 새 값)."""
    focus = d.moves[-1]["p"] if d.phase == "ai" and d.moves else HUMAN
    W = d.wealth()
    seen: set[int] = set()
    shade = []
    for i in range(N_STOCKS):  # 같은 업종 두 번째 종목은 진한 색으로 구분
        sec = int(SECTOR_OF[i])
        shade.append(SECTOR_DARK[sec] if sec in seen else SECTOR_COLOR[sec])
        seen.add(sec)
    cards = ""
    for p in range(len(PLAYERS)):
        w = d.weights(p)
        cash = max(0.0, 1.0 - w.sum())
        idx = sorted(np.flatnonzero(w > 0.0005), key=lambda i: (SECTOR_OF[i], i))
        segs = "".join(f"<i style='width:{w[i] * 100:.2f}%;background:{shade[i]}' title='{NAMES[i]} {w[i]:.0%}'></i>"
                       for i in idx)
        if cash > 0.0005:
            segs += f"<i style='width:{cash * 100:.2f}%;background:{CASH_COLOR}' title='현금 {cash:.0%}'></i>"
        top = sorted(range(N_STOCKS), key=lambda i: -w[i])[:3]
        top_txt = " · ".join(f"<span style='color:{shade[i]}'>■</span> {NAMES[i]} {w[i]:.0%}" for i in top)
        if w.max() - w.min() < 0.01:
            top_txt = f"10종목 고르게 {w.mean():.0%}씩"
        if cash >= 0.005:
            top_txt += f" · 현금 {cash:.0%}"
        now = " now" if p == focus and d.phase in ("act", "ai") else ""
        cards += (f"<div class='sp{now}' style='--c:{PLAYER_COLOR[p]}'>"
                  f"<div class='hd'>{PLAYER_AVATAR[p]} {PLAYER_NAME[p]}"
                  f"<span class='v'>{won(W[p])} {pct(W[p] / d.cfg.start_cash - 1)}</span></div>"
                  f"<div class='hbar'>{segs}</div><div class='top'>{top_txt}</div></div>")
    legend = "".join(f"<span><i style='background:{c}'></i>{n}</span>"
                     for n, c in zip(list(SECTORS) + ["현금"], list(SECTOR_COLOR) + [CASH_COLOR]))
    return (f"<div class='side'><div class='st'>🧺 지금 들고 있는 비중</div>{cards}"
            f"<div class='slg'>{legend}</div>"
            "<div class='snote'>막대 = 총자산 중 각 종목 비중. 같은 업종은 같은 색, 두 번째 종목은 진한 색이에요.</div></div>")


def sector_legend() -> str:
    names = list(SECTORS) + ["현금"]
    colors = list(SECTOR_COLOR) + [CASH_COLOR]
    return "<div class='legend'>" + "".join(
        f"<span><i class='sw' style='background:{c}'></i>{n}</span>" for n, c in zip(names, colors)) + "</div>"


def tok(p: int) -> str:
    return f"<span class='tok' style='background:{PLAYER_COLOR[p]}'>{PLAYER_TAG[p]}</span>"


def who(p: int) -> str:
    """말 + 이름 (예: ①동일 비중)."""
    return f"{tok(p)} {PLAYER_NAME[p]}"


# ── 상단: 진행 단계와 순위 ──────────────────────────────────────────────────
def step_bar(d: Demo) -> str:
    cur = STEP_OF[d.phase]
    items = "".join(f"<div class='step {'on' if i == cur else 'done' if i < cur else ''}'>{s}</div>"
                    for i, s in enumerate(STEPS))
    return f"<div class='steps'>{items}</div>"


def rank_cards(W, start: float) -> str:
    r = ranks(W)
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}
    cards = ""
    for p in np.argsort(r, kind="stable"):
        cards += (f"<div class='rk {'me' if p == HUMAN else ''}'><div class='who'>{medal.get(r[p], '')} {r[p]}등 · "
                  f"{who(p)}</div><div class='amt'>{won(W[p])} "
                  f"<span style='font-size:13px'>{pct(W[p] / start - 1)}</span></div></div>")
    return f"<div class='rank'>{cards}</div>"


# ── 보드 ────────────────────────────────────────────────────────────────────
PLAYER_AVATAR = ("🧑", "⚖️", "🧩", "🤝")
CORNER = ("bl", "tl", "tr", "br")  # 나는 왼쪽 아래, AI는 시계 방향으로
SECTOR_DARK = ("#1b5fae", "#c4541c", "#00866b", "#b87d00", "#c25585", "#006611")

STAGE_CSS = """<style>
.stage{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);
  width:min(100vw,calc(100vh * 100 / 72));aspect-ratio:100/72;
  container-type:inline-size;overflow:hidden;font-family:system-ui,sans-serif}
.stage .grid{position:absolute;left:50%;top:53%;display:grid;grid-template-columns:repeat(7,7.6cqw);
  grid-template-rows:repeat(7,7.6cqw);gap:.35cqw;padding:.9cqw;border-radius:1cqw;background:#b07a5a;
  box-shadow:.5cqw .5cqw 0 #8a5a40,1cqw 1cqw 0 #74472f,1.6cqw 1.6cqw 2cqw #0004;
  transform:translate(-50%,-50%) rotateX(57deg) rotateZ(45deg)}
.tile{position:relative;border-radius:.4cqw;padding:.35cqw;overflow:hidden;color:#fff;font-weight:700;
  font-size:1.35cqw;line-height:1.15;box-shadow:.3cqw .3cqw 0 var(--edge,#0003)}
.tile .sec{font-size:1cqw;font-weight:500;opacity:.9}
.tile.stock{background:var(--c)}
.tile.event{background:#fff3cf;color:#6b4e00;--edge:#d9c17a}
.tile.allin{background:#ffd9d6;color:#9b1c1c;--edge:#d99a94}
.tile.blank{background:#eef1f4;color:#666;--edge:#c3c9cf}
.tile.start{background:#e9eef3;color:#334;--edge:#b7c0c9}
.tile .ic{font-size:2.3cqw;line-height:1}
.tile.focus{outline:.35cqw solid var(--fc);outline-offset:-.1cqw;z-index:2}
.tile .tk{position:absolute;right:.25cqw;bottom:.25cqw;display:flex;gap:.1cqw}
.tile .tk span{width:2cqw;height:2cqw;border-radius:50%;border:.2cqw solid #fff;color:#fff;font-size:.8cqw;
  display:flex;align-items:center;justify-content:center;box-shadow:0 0 0 .08cqw #0005}
.mid{grid-row:2/7;grid-column:2/7;border-radius:.6cqw;background:linear-gradient(135deg,#f7fbfe,#dde9f2)}
.info{position:absolute;left:50%;top:53%;transform:translate(-50%,-50%);width:27cqw;text-align:center;color:#1c2b3a}
.info .yr{font-size:3.2cqw;font-weight:800;line-height:1.1}.info .yr small{font-size:1.4cqw;color:#5a6b7b;font-weight:600}
.info .nw{font-size:1.15cqw;margin-top:.5cqw;background:#ffffffc0;border-radius:.6cqw;padding:.3cqw .6cqw}
.info .nw.none{color:#6b7b8b}
.pp{position:absolute;width:29cqw;color:#fff;--c:#6a4ce2}
.pp.tl{left:0;top:0}.pp.tr{right:0;top:0}.pp.bl{left:0;bottom:0}.pp.br{right:0;bottom:0}
.pp .band{background:var(--c);font-size:1.15cqw;font-weight:700;padding:.25cqw 1cqw}
.pp .body{display:flex;align-items:center;gap:.8cqw;background:linear-gradient(90deg,#27303d,#36414f);padding:.6cqw .9cqw}
.pp.tr .body,.pp.br .body{flex-direction:row-reverse;background:linear-gradient(270deg,#27303d,#36414f)}
.pp.tr .band,.pp.br .band{text-align:right}
.pp .ava{width:5.2cqw;height:5.2cqw;border-radius:.8cqw;background:#fff;border:.3cqw solid var(--c);
  display:flex;align-items:center;justify-content:center;font-size:3cqw;flex:none;position:relative}
.pp .ava b{position:absolute;left:-.4cqw;top:-.6cqw;font-size:1.8cqw;color:#fff;text-shadow:0 0 .4cqw #000}
.pp .nums{flex:1;min-width:0}
.pp .nm{font-size:1.6cqw;font-weight:800;white-space:nowrap}
.pp .row{display:flex;align-items:center;gap:.5cqw;font-size:1.45cqw;font-weight:700;white-space:nowrap}
.pp.tr .row,.pp.br .row,.pp.tr .nm,.pp.br .nm{justify-content:flex-end;text-align:right}
.pp .lbl{font-size:.85cqw;font-weight:600;background:#ffffff26;border-radius:.3cqw;padding:.05cqw .4cqw}
.pp .tot{color:#ffd8a8}.pp .up{color:#ff8a80}.pp .down{color:#82b1ff}
.pp .rank{position:absolute;width:6.4cqw;height:6.4cqw;border-radius:50%;background:#1e2530;border:.5cqw solid var(--c);
  display:flex;align-items:center;justify-content:center;font-size:2.4cqw;font-weight:900;color:#fff}
.pp.tl .rank,.pp.bl .rank{right:-3.4cqw}.pp.tr .rank,.pp.br .rank{left:-3.4cqw}
.pp.tl .rank,.pp.tr .rank{top:.4cqw}.pp.bl .rank,.pp.br .rank{bottom:.4cqw}
.pp.me .body{box-shadow:inset 0 0 0 .3cqw #ffd54f}
.pp.now .ava{box-shadow:0 0 0 .4cqw #ffd54f,0 0 1.5cqw .4cqw #ffd54f}
/* 이동: 말이 한 칸씩 뛰고, 지나온 칸에 발자국, 도착 칸은 반짝인다 */
.tile.trail::after{content:'';position:absolute;inset:0;background:var(--tc);opacity:.28}
.tile.trail.go::after{opacity:0;animation:trailIn .25s var(--d) forwards}
@keyframes trailIn{to{opacity:.28}}
.tile.land{z-index:3;animation:landPulse 1.1s ease-in-out var(--d,0s) infinite}
@keyframes landPulse{0%,100%{box-shadow:0 0 0 .35cqw var(--fc),.3cqw .3cqw 0 var(--edge,#0003)}
  50%{box-shadow:0 0 0 .35cqw var(--fc),0 0 2.2cqw 1cqw var(--fc)}}
.tile .flag{position:absolute;left:.25cqw;bottom:.25cqw;background:var(--fc);color:#fff;font-size:1.05cqw;
  font-weight:800;border-radius:.4cqw;padding:.05cqw .35cqw;box-shadow:0 0 0 .12cqw #fff}
.tile.go .flag{opacity:0;animation:appear .2s var(--d) forwards}
.hop{place-self:center;width:3.4cqw;height:3.4cqw;border-radius:50%;background:var(--c);border:.3cqw solid #fff;
  box-shadow:0 .4cqw .8cqw #0007;color:#fff;font-size:1.3cqw;font-weight:800;display:flex;align-items:center;
  justify-content:center;z-index:6;opacity:0;pointer-events:none;animation:hop var(--t) ease-out var(--d) forwards}
.hop.last{animation:hopLast var(--t) ease-out var(--d) forwards,fadeOut .4s ease-in calc(var(--d) + 1.4s) forwards}
@keyframes hop{0%{opacity:1;transform:scale(.7)}50%{opacity:1;transform:scale(1.45)}95%{opacity:1;transform:scale(1)}100%{opacity:0}}
@keyframes hopLast{0%{opacity:1;transform:scale(.7)}50%{opacity:1;transform:scale(1.7)}100%{opacity:1;transform:scale(1.15)}}
@keyframes fadeOut{to{opacity:0}}
@keyframes appear{to{opacity:1}}
.tile .tk span.late{opacity:0;animation:appear .2s var(--d) forwards}
</style>"""


def grid_cell(i: int) -> tuple[int, int]:
    """칸 번호 → 7×7 격자의 (행, 열). 기울이면 출발이 아래쪽 꼭짓점에 오도록 오른쪽 아래에서 시작한다."""
    if i <= 6:
        return 7 - i, 7
    if i <= 12:
        return 1, 13 - i
    if i <= 18:
        return i - 11, 1
    return 7, i - 17


HOP = 0.17  # 말이 한 칸 뛰는 시간(초)


def board_html(d: Demo, info: bool = True, anim: bool = False) -> str:
    """비스듬히 기울인 마름모 보드 + 네 모서리 참가자 판.

    방금 움직인 참가자가 있으면 지나온 칸(발자국)과 도착 칸을 표시한다.
    anim=True면 말이 출발 칸부터 한 칸씩 뛰어 도착하는 애니메이션을 한 번 보여준다.
    """
    focus = d.moves[-1]["p"] if d.phase == "ai" and d.moves else HUMAN  # 방금 움직인 참가자
    mv = d.moves[-1] if d.phase in ("act", "ai") and d.moves else None
    path, arrive = [], 0.0
    if mv is not None:
        steps = sum(mv["dice"])
        path = [(mv["square"] - steps + k) % N_SQUARES for k in range(1, steps + 1)]
        arrive = steps * HOP if anim else 0.0
    mover_color = PLAYER_COLOR[mv["p"]] if mv else ""
    tiles = []
    for i in range(N_SQUARES):
        r, c = grid_cell(i)
        t, s = SQUARE_TYPE[i], SQUARE_STOCK[i]
        if t == STOCK:
            sec = SECTOR_OF[s]
            cls, style = "stock", f"--c:{SECTOR_COLOR[sec]};--edge:{SECTOR_DARK[sec]}"
            body = f"{NAMES[s]}<div class='sec'>{SECTORS[sec]}</div>"
        else:
            cls = {EVENT: "event", ALLIN: "allin", START: "start"}.get(t, "blank")
            style = ""
            icon = {START: "🚩", EVENT: "📰", ALLIN: "🔥"}.get(t, "")
            label = {START: "출발", EVENT: "뉴스", ALLIN: "올인 찬스"}.get(t, "빈 칸")
            if REAL and t == EVENT:
                icon, label = "📰", "실제 뉴스"
            body = f"<div class='ic'>{icon}</div>{label}"
        toks = "".join(f"<span class='{'late' if anim and mv and p == mv['p'] else ''}' "
                       f"style='background:{PLAYER_COLOR[p]};--d:{arrive + 1.4:.2f}s'>{PLAYER_TAG[p]}</span>"
                       for p in range(len(PLAYERS)) if d.pos[p] == i)
        if mv is not None and i in path[:-1]:
            cls += " trail" + (" go" if anim else "")
            style += f";--tc:{mover_color};--d:{(path.index(i) + 1) * HOP:.2f}s"
        if d.pos[focus] == i:
            cls += " focus"
            style += f";--fc:{PLAYER_COLOR[focus]}"
            if mv is not None:
                cls += " land" + (" go" if anim else "")
                style += f";--d:{arrive:.2f}s"
                body = "<div class='flag'>📍 도착</div>" + body
        tiles.append(f"<div class='tile {cls}' style='grid-row:{r};grid-column:{c};{style}'>{body}"
                     f"<div class='tk'>{toks}</div></div>")
    if anim and mv is not None:  # 출발 칸부터 한 칸씩 뛰는 말
        for k, sq in enumerate(path):
            r, c = grid_cell(sq)
            last = " last" if k == len(path) - 1 else ""
            tiles.append(f"<div class='hop{last}' style='grid-row:{r};grid-column:{c};--c:{mover_color};"
                         f"--t:{HOP:.2f}s;--d:{k * HOP:.2f}s'>{PLAYER_TAG[mv['p']]}</div>")

    year = d.year if d.phase == "yearend" else min(d.year + 1, d.cfg.years)  # 결과 화면에서는 방금 끝난 해
    news = "".join(f"<div class='nw'>📰 {describe_card(k)}</div>" for k in d.events) \
        or "<div class='nw none'>올해 뉴스는 아직 없어요</div>"
    show_info = info
    info = f"<div class='info'><div class='yr'>{year}년차 <small>/ {d.cfg.years}년</small></div>{news}</div>"

    W = d.wealth()
    rk = ranks(W)
    cash = d.game.cash[0]
    panels = ""
    for p in range(len(PLAYERS)):
        cls = CORNER[p] + (" me" if p == HUMAN else "") + (" now" if p == focus and d.phase in ("act", "ai") else "")
        band = "직접 플레이" if p == HUMAN else PLAYER_NAME[p]
        panels += (f"<div class='pp {cls}' style='--c:{PLAYER_COLOR[p]}'><div class='band'>{band}</div>"
                   f"<div class='body'><div class='ava'><b>{PLAYER_TAG[p] if p else ''}</b>{PLAYER_AVATAR[p]}</div>"
                   f"<div class='nums'><div class='nm'>{PLAYER_NAME[p]}</div>"
                   f"<div class='row'><span class='lbl'>현금</span>{won(cash[p])}</div>"
                   f"<div class='row'><span class='lbl'>총자산</span><span class='tot'>{won(W[p])}</span>"
                   f"{pct(W[p] / d.cfg.start_cash - 1)}</div></div></div>"
                   f"<div class='rank'>{rk[p]}위</div></div>")
    return (STAGE_CSS + f"<div class='stage'><div class='grid'>{''.join(tiles)}<div class='mid'></div></div>"
            f"{info if show_info else ''}{panels}</div>")


# ── 이동 기록 (사람·AI 공통) ─────────────────────────────────────────────
def place_name(sq: int) -> str:
    t = SQUARE_TYPE[sq]
    if t == STOCK:
        s = SQUARE_STOCK[sq]
        return f"📈 {NAMES[s]} ({SECTORS[SECTOR_OF[s]]})"
    return {EVENT: "📰 뉴스 칸", ALLIN: "🔥 올인 찬스 칸", START: "🚩 출발 칸"}.get(t, "빈 칸")


def move_result(mv: dict) -> tuple[str, str]:
    """(무슨 일이 있었나, 왜) 두 문장."""
    p, sq = mv["p"], mv["square"]
    t = SQUARE_TYPE[sq]
    if t == STOCK:
        name = NAMES[mv["stock"]]
        if mv["after"] is None:
            return "어떻게 할지 고르는 중…", ""
        b, a, amt = mv["before"], mv["after"], mv["amount"]
        if abs(amt) < 5_000:
            what = f"{name}을(를) 그대로 뒀어요 (비중 {a:.0%})"
        elif amt > 0:
            what = f"{name}을(를) <span class='up'>샀어요</span> · 비중 {b:.0%} → <b>{a:.0%}</b> (약 {won(amt)}어치)"
        else:
            what = f"{name}을(를) <span class='down'>팔았어요</span> · 비중 {b:.0%} → <b>{a:.0%}</b> (약 {won(-amt)}어치)"
        why = {1: "동일 비중은 언제나 도착한 종목을 10%로 맞춰요.",
               2: "이 종목을 맡은 AI가 '내 종목이 벌 돈'을 생각해서 비중을 골랐어요.",
               3: "이 종목을 맡은 AI가 '계좌 전체가 벌 돈'을 생각해서 비중을 골랐어요."}.get(p, "")
        return what, why
    if t == EVENT:
        if REAL:
            return ("실제 시장에서는 뉴스 카드를 뽑지 않아요",
                    "그때 실제로 있었던 뉴스는 이미 실제 주가에 들어 있어요.")
        if mv["card"] >= 0:
            return (f"뉴스가 나왔어요: <b>{describe_card(mv['card'])}</b>",
                    "뉴스는 누가 뽑았든 모든 참가자에게 똑같이 적용돼요. 상반기 결과에 반영돼요.")
        return "올해 뉴스는 이미 다 나와서 아무 일도 없어요", ""
    if t == ALLIN:
        return mv["note"] or "올인 찬스 칸이에요", ""
    return "아무 일도 없는 칸이에요", ""


def die_html(n: int, size: int = 40) -> str:
    """평면 주사위 하나 (나온 눈만)."""
    pips = "".join(f"<i class='{'one' if n == 1 else ''}' style='grid-area:{r}/{c}'></i>" for r, c in PIPS[n])
    return f"<div class='die' style='--s:{size}px' title='{n}'>{pips}</div>"


def dice_html(a: int, b: int, size: int = 40) -> str:
    return f"<span class='dw'>{die_html(a, size)}{die_html(b, size)}</span>"


def move_html(mv: dict, big: bool = True) -> str:
    p = mv["p"]
    a, b = mv["dice"]
    what, why = move_result(mv)
    if not big:
        return (f"<div class='mrow'>{tok(p)} {dice_html(a, b, 16)} "
                f"→ {place_name(mv['square'])} · {what}</div>")
    return (f"<div class='turn' style='border-left-color:{PLAYER_COLOR[p]}'>"
            f"<div><b>{who(p)}</b> 주사위</div>"
            f"<div class='dice'>{dice_html(a, b, 40)}</div>"
            f"<div class='sub'>{a} + {b} = {a + b}칸 이동</div>"
            f"<div class='arrive' style='--c:{PLAYER_COLOR[p]}'>📍 <b>{place_name(mv['square'])}</b>에 도착</div>"
            f"<div class='res'>{what}</div>" + (f"<div class='why'>💡 {why}</div>" if why else "") + "</div>")


def turn_chips(d: Demo) -> str:
    """이번 이동에서 누가 움직였고 누가 남았나."""
    out = ""
    for p in range(len(PLAYERS)):
        if p == HUMAN:
            cls = "now" if d.phase in ("roll", "act") else "done"
        else:
            done = d.phase == "ai" and p < d.ai_next
            now = d.phase == "ai" and p == d.ai_next - 1
            cls = "now" if now else "done" if done else ""
        label = PLAYER_NAME[p] if p == HUMAN else f"{PLAYER_TAG[p]} {PLAYER_NAME[p]}"
        out += f"<div class='chip {cls}'>{label}</div>"
    return f"<div class='chips'>{out}</div>"


# ── 지금 할 일 ──────────────────────────────────────────────────────────────
def roll_panel(d: Demo) -> None:
    html(turn_chips(d))
    st.markdown("#### 🎲 주사위를 굴릴 차례예요")
    st.caption(f"올해 {d.cfg.rolls_per_year}번 중 {d.roll + 1}번째 이동이에요. "
               "주식 칸에 서면 그 종목을 사고팔 수 있어요.")
    st.button("🎲 주사위 굴리기", type="primary", on_click=d.roll_dice, width="stretch")


def stock_panel(d: Demo) -> None:
    g = d.game
    s = int(SQUARE_STOCK[d.square])
    cur, mx = d.weights(HUMAN)[s], d.max_stock_weight(s)
    html(turn_chips(d) + move_html(d.moves[-1]))
    st.markdown(f"#### 📈 {NAMES[s]} 칸에 도착했어요")
    st.caption(f"{SECTORS[SECTOR_OF[s]]} 업종이에요. 이 칸에서는 이 종목만 사고팔 수 있어요.")
    html(f"지금 이 종목: <b>{cur:.0%}</b> ({won(g.h[0, HUMAN, s])}) · 현금: <b>{won(g.cash[0, HUMAN])}</b>")

    options = {"그대로 두기": None}
    for t in (0.1, 0.2, 0.3):
        if t <= mx + 1e-9 and abs(t - cur) > 0.005:
            options[f"{t:.0%}로 맞추기"] = t
    if cur > 0.001:
        options["모두 팔기"] = 0.0
    choice = st.radio("어떻게 할까요?", list(options), horizontal=True, key=f"sq_{d.year}_{d.roll}")
    st.caption("% = 내 전체 자산 중 이 종목에 넣는 비율. 현금이 모자라면 나머지 종목을 들고 있는 비율대로 "
               "조금씩 팔아서 사고, 팔면 그 돈으로 나머지 종목을 같은 비율로 사요 (사고판 금액마다 수수료 0.2%).")
    target = options.get(choice)
    st.button("확정", type="primary", width="stretch",
              on_click=lambda: d.act_stock(None if target is None else min(target, mx)))


def allin_panel(d: Demo) -> None:
    html(turn_chips(d) + move_html(d.moves[-1]))
    st.markdown("#### 🔥 올인 찬스!")
    st.caption("사람만 쓸 수 있는 특별 칸이에요. 한 번에 크게 움직일 수 있어요. (AI는 쓰지 않아요)")
    choice = st.radio("어떻게 할까요?", ("넘어가기", "한 종목에 전 재산 걸기", "전부 팔고 현금으로"),
                      horizontal=True, key=f"ai_{d.year}_{d.roll}")
    stock = 0
    if choice == "한 종목에 전 재산 걸기":
        stock = st.selectbox("어떤 종목에?", range(N_STOCKS), key=f"ais_{d.year}_{d.roll}",
                             format_func=lambda i: f"{NAMES[i]} ({SECTORS[SECTOR_OF[i]]})")
    code = {"넘어가기": "pass", "한 종목에 전 재산 걸기": "buy", "전부 팔고 현금으로": "sell"}[choice]
    st.button("확정", type="primary", width="stretch", on_click=lambda: d.act_allin(code, stock))


def settle1_panel(d: Demo) -> None:
    st.markdown("#### ✅ 올해 이동이 끝났어요")
    st.caption("이제 상반기 6개월 동안 주가가 움직여요." + ("" if d.real else " 올해 나온 뉴스도 이때 반영돼요."))
    st.button("📊 상반기 결과 보기", type="primary", on_click=d.settle_first, width="stretch")


def settlement_card(d: Demo, compact: bool = False) -> None:
    """반기 결과. compact면 한 줄 요약만 보이고 나머지는 접어 둔다 (비중 정하기 화면용)."""
    s = d.settlement
    r = ranks(s["wealth"])
    ret = s["returns"]
    st.markdown(f"#### 📊 {s['label']} 결과")
    if s["events"]:
        st.caption("반영된 뉴스: " + ", ".join(EVENT_CARDS[k][0] for k in s["events"]))
    html(f"내 자산 {pct(s['account'][HUMAN])} → <b>{won(s['wealth'][HUMAN])}</b> · 지금 <b>{r[HUMAN]}등</b>")
    b, w = int(ret.argmax()), int(ret.argmin())
    html(f"<div class='sub' style='margin-top:4px'>가장 많이 오른 종목 {NAMES[b]} {pct(ret[b])} · "
         f"가장 많이 내린 종목 {NAMES[w]} {pct(ret[w])}</div>")
    rows = "".join(f"<div class='prow'>{who(p)} {pct(s['account'][p])}</div>{sector_bar(s['held'][p])}"
                   for p in range(len(PLAYERS)))
    if compact:
        with st.expander("누가 어떻게 담고 있었나"):
            html(rows + sector_legend())
    else:
        st.markdown("**누가 어떻게 담고 있었나**")
        html(rows + sector_legend())
    with st.expander("종목별 자세히 보기"):
        df = pd.DataFrame({"종목": list(NAMES), "업종": [SECTORS[i] for i in SECTOR_OF],
                           "수익률": [f"{x:+.1%}" for x in ret]})
        for p in range(len(PLAYERS)):
            df[f"{PLAYER_TAG[p]} 비중"] = [f"{x:.0%}" for x in s["held"][p]]
        st.dataframe(df, hide_index=True, width="stretch")


def rebalance_panel(d: Demo) -> None:
    st.markdown("#### 🧺 하반기에는 돈을 어떻게 나눌까요?")
    st.caption("10종목에 담을 비율을 정해요. 100%를 다 안 채우면 남는 만큼 현금으로 둬요. "
               "AI들은 내가 정한 뒤에 정해요.")
    cur = d.weights(HUMAN)
    mode = st.radio("방법", ("골고루 (모든 종목 10%씩)", "지금 그대로", "직접 정하기"),
                    horizontal=True, key=f"rbm_{d.year}")
    if mode == "직접 정하기":
        base = (np.floor(cur * 20 + 1e-6) * 5).astype(int)  # 5% 단위로 내림
        vals = np.zeros(N_STOCKS)
        cols = st.columns(2)
        for k, sec in enumerate(SECTORS):
            with cols[k % 2]:
                html(f"<div class='sub'><span class='dot' style='background:{SECTOR_COLOR[k]}'></span><b>{sec}</b></div>")
                for i in np.flatnonzero(SECTOR_OF == k):
                    vals[i] = st.slider(NAMES[i], 0, 100, int(base[i]), step=5, format="%d%%",
                                        key=f"rb_{d.year}_{i}")
        w = vals / 100
    elif mode == "지금 그대로":
        w = cur.copy()
    else:
        w = np.full(N_STOCKS, 1 / N_STOCKS)
    total = w.sum()
    over = total > 1 + 1e-6
    st.markdown("**미리 보기**")
    html(sector_bar(w / max(total, 1)) + sector_legend())
    if over:
        st.error(f"합계가 {total:.0%}예요. 100%를 넘을 수 없어요. 조금 줄여 주세요.")
    else:
        st.caption(f"주식 {total:.0%} · 현금 {max(0, 1 - total):.0%}")
    st.button("✅ 이대로 정하기 (그다음 AI 차례)", type="primary", disabled=over, width="stretch",
              on_click=lambda: d.confirm_rebalance(w))
    st.divider()
    settlement_card(d, compact=True)


def ai_panel(d: Demo) -> None:
    moves = d.round_moves()
    nxt = d.ai_next
    html(turn_chips(d))
    if nxt == 1:
        st.markdown("#### 🤖 이제 AI 3명이 차례로 주사위를 굴려요")
        st.caption("내 이동 결과")
        html(move_html(moves[-1]))
    else:
        st.markdown(f"#### 🤖 {PLAYER_TAG[nxt - 1]} {PLAYER_NAME[nxt - 1]}의 차례")
        html(move_html(moves[-1]))
    done = nxt >= len(PLAYERS)
    last_roll = d.roll + 1 >= d.cfg.rolls_per_year
    if not done:
        c1, c2 = st.columns([3, 2])
        c1.button(f"▶ {PLAYER_TAG[nxt]} {PLAYER_NAME[nxt]} 차례", type="primary", on_click=d.ai_step,
                  width="stretch")
        c2.button("⏩ 한 번에", on_click=d.ai_all, width="stretch")
    else:
        st.button("다음: 상반기 결과로 ▶" if last_roll else "다음: 내 차례 ▶", type="primary",
                  on_click=d.end_round, width="stretch")
    auto = st.toggle("AI 차례 자동으로 넘기기", key="auto_ai",
                     help=f"AI 한 명을 {AUTO_DELAY:g}초씩 보여 주고 저절로 넘어가요.")
    if auto:
        time.sleep(AUTO_DELAY)
        d.ai_step() if not done else d.end_round()
        st.rerun()


def change_sentence(before, after) -> str:
    diff = (after - before) @ SECTOR_ONEHOT
    sb, sa = before @ SECTOR_ONEHOT, after @ SECTOR_ONEHOT
    parts = []
    i, j = int(diff.argmax()), int(diff.argmin())
    if diff[i] > 0.02:
        parts.append(f"{SECTORS[i]} {sb[i]:.0%} → <b>{sa[i]:.0%}</b>로 늘렸어요")
    if diff[j] < -0.02:
        parts.append(f"{SECTORS[j]} {sb[j]:.0%} → <b>{sa[j]:.0%}</b>로 줄였어요")
    cash_b, cash_a = 1 - sb.sum(), 1 - sa.sum()
    if abs(cash_a - cash_b) > 0.05:
        parts.append(f"현금 {cash_b:.0%} → <b>{cash_a:.0%}</b>")
    return " · ".join(parts) or "거의 그대로 뒀어요"


def ai_rebalance_panel(d: Demo) -> None:
    st.markdown("#### 🤖 AI들은 이렇게 나눴어요")
    st.caption("내가 정한 뒤에 AI들도 하반기 비중을 정했어요. 위 막대가 정하기 전, 아래 막대가 정한 뒤예요.")
    before, after = d.rebal["before"], d.rebal["after"]
    out = ""
    for p in range(len(PLAYERS)):
        out += (f"<div class='turn' style='border-left-color:{PLAYER_COLOR[p]}'><b>{who(p)}</b> "
                f"<span class='sub'>{PLAYER_DESC[p]}</span>"
                f"<div class='sub' style='margin-top:6px'>정하기 전</div>{sector_bar(before[p])}"
                f"<div class='sub' style='margin-top:4px'>정한 뒤</div>{sector_bar(after[p])}"
                f"<div class='res'>{change_sentence(before[p], after[p])}</div></div>")
    html(out + sector_legend())
    st.button("📊 하반기 결과 보기", type="primary", on_click=d.settle_second, width="stretch")


def yearend_panel(d: Demo) -> None:
    settlement_card(d)
    st.button("🏁 최종 결과 보기" if d.game.done else f"➡️ {d.year + 1}년차 시작", type="primary",
              on_click=d.next_year, width="stretch")


def action_panel(d: Demo) -> None:
    if d.phase == "roll":
        roll_panel(d)
    elif d.phase == "act" and SQUARE_TYPE[d.square] == STOCK:
        stock_panel(d)
    elif d.phase == "act":
        allin_panel(d)
    elif d.phase == "ai":
        ai_panel(d)
    elif d.phase == "settle1":
        settle1_panel(d)
    elif d.phase == "rebalance":
        rebalance_panel(d)
    elif d.phase == "ai_rebalance":
        ai_rebalance_panel(d)
    elif d.phase == "yearend":
        yearend_panel(d)


def recent_moves(d: Demo) -> None:
    """이번 이동(사람 + AI 3명)의 기록을 짧게, 올해 전체는 접어서."""
    if not d.moves or d.phase not in ("roll", "act", "ai", "settle1"):
        return
    this = d.round_moves() if d.phase in ("act", "ai") else [m for m in d.moves if m["roll"] == d.roll - 1]
    st.markdown("**이번 이동 기록**")
    html("".join(move_html(m, big=False) for m in this))
    older = [m for m in d.moves if m not in this]
    if older:
        with st.expander(f"올해 이동 기록 전체 ({len(older) // len(PLAYERS)}번)"):
            html("".join(move_html(m, big=False) for m in older))


def my_account(d: Demo) -> None:
    g = d.game
    W = d.wealth()[HUMAN]
    st.markdown("#### 💼 내 계좌")
    a, b = st.columns(2)
    a.metric("자산", won(W), f"{W / d.cfg.start_cash - 1:+.1%} (시작 대비)")
    b.metric("현금", won(g.cash[0, HUMAN]))
    st.caption("업종별로 담은 비율")
    html(sector_bar(d.weights(HUMAN)) + sector_legend())
    with st.expander("종목별로 보기"):
        w = d.weights(HUMAN)
        st.dataframe(pd.DataFrame({"종목": list(NAMES), "업종": [SECTORS[s] for s in SECTOR_OF],
                                   "비중": [f"{x:.0%}" for x in w], "평가액": [won(x) for x in g.h[0, HUMAN]]}),
                     hide_index=True, width="stretch")


# ── 최종 결과 ───────────────────────────────────────────────────────────────
def final_report(d: Demo) -> None:
    rep = d.report()
    W = d.wealth()
    r = ranks(W)
    win = int(np.argmin(r))
    st.title("🎉 내가 1등이에요!" if win == HUMAN else f"🏆 {PLAYERS[win]} 우승!")
    html(f"<p style='font-size:17px'>나는 {d.cfg.years}년 동안 {won(d.cfg.start_cash)} → <b>{won(W[HUMAN])}</b> "
         f"({pct(W[HUMAN] / d.cfg.start_cash - 1)})로 <b>{r[HUMAN]}등</b>을 했어요.</p>")
    html(rank_cards(W, d.cfg.start_cash))

    if d.real:
        from boardgame.realdata import FIRST_YEAR
        st.success(f"이 게임의 주가는 **{FIRST_YEAR}년 1월 ~ {FIRST_YEAR + d.cfg.years - 1}년 12월**의 실제 코스피 "
                   f"주가였어요. 1년차 = {FIRST_YEAR}년, {d.cfg.years}년차 = {FIRST_YEAR + d.cfg.years - 1}년이에요.")
    st.markdown(f"#### 📈 {d.cfg.years}년 동안 자산이 이렇게 변했어요 (만 원)")
    t = np.arange(rep["path"].shape[0]) / 2
    st.line_chart(pd.DataFrame(rep["path"] / 10_000, index=pd.Index(t, name="연차"), columns=PLAYERS),
                  color=list(PLAYER_COLOR))

    st.markdown("#### 🧺 각자 평균적으로 이렇게 나눠 담았어요")
    rows = ""
    for p in range(len(PLAYERS)):
        rows += (f"<div class='prow'><b>{who(p)}</b> <span class='sub'>— {PLAYER_DESC[p]} · "
                 f"가장 크게 떨어졌을 때 {pct(-rep['mdd'][p])}</span></div>{sector_bar(rep['alloc'][:, p].mean(0))}")
    html(rows + sector_legend())

    with st.expander("해마다 비중이 어떻게 바뀌었나"):
        half = [f"{i // 2 + 1}년 {'상' if i % 2 == 0 else '하'}" for i in range(rep["alloc"].shape[0])]
        for tab, p in zip(st.tabs(list(PLAYERS)), range(len(PLAYERS))):
            sec = pd.DataFrame(rep["alloc"][:, p] @ SECTOR_ONEHOT * 100, index=half, columns=SECTORS)
            tab.bar_chart(sec, color=list(SECTOR_COLOR), stack=True, y_label="비중 (%)")
    if d.real:
        st.caption("실제 주가는 Yahoo Finance 수정주가(배당·분할 반영)를 반기마다 묶은 값이에요. "
                   "AI는 가상 시장에서 학습했고, 실제 주가는 이 게임에서 처음 봐요.")
    st.info("한 판의 결과는 운에 크게 좌우돼요. 전략의 진짜 비교는 같은 판 1,000번을 돌린 실험"
            "(results/REPORT.md)에서 해요.")
    st.button("🔁 새 게임", type="primary", on_click=lambda: st.session_state.pop("demo", None))


# ── 시작 화면 ───────────────────────────────────────────────────────────────
def setup() -> None:
    st.title("🎲 같은 시장, 다른 선택")
    st.markdown("주식 10종목으로 하는 투자 보드게임이에요. "
                "**AI 3명과 같은 시장에서** 누가 돈을 더 많이 불리는지 겨뤄요. 모두 1,000만 원어치를 10종목에 10%씩 똑같이 나눠 들고 시작해요.")

    st.markdown("#### 이렇게 해요")
    c = st.columns(3)
    with c[0].container(border=True):
        st.markdown("**1. 🎲 주사위 굴리기**")
        st.caption("말을 옮겨요. 주식 칸에 서면 그 종목을 사고팔 수 있어요. "
                   "📰 뉴스 칸에서는 모두에게 똑같이 적용되는 뉴스가 나와요.")
    with c[1].container(border=True):
        st.markdown("**2. 🧺 돈 나눠 담기**")
        st.caption("1년에 한 번, 10종목에 얼마씩 담을지 다시 정해요. "
                   "같은 업종(예: 반도체 2종목)은 함께 오르내리는 경향이 있어요.")
    with c[2].container(border=True):
        st.markdown("**3. 🏆 순위**")
        st.caption("마지막 해에 자산이 가장 많은 사람이 이겨요. 사고팔 때마다 수수료 0.2%가 붙어요.")

    st.markdown("#### 상대 AI")
    c = st.columns(3)
    for col, p in zip(c, (1, 2, 3)):
        with col.container(border=True):
            html(f"<b>{who(p)}</b>")
            st.caption(PLAYER_DESC[p])

    st.markdown("#### 시장")
    market = st.radio("시장", ("가상 시장", "실제 시장 (코스피 10종목)"), horizontal=True,
                      label_visibility="collapsed")
    real = market.startswith("실제")
    if real:
        st.caption("2017년 말 시가총액 상위 10종목(삼성전자, SK하이닉스 등)의 실제 주가로 8년을 둬요. "
                   "몇 년도인지는 게임이 끝나면 알려줘요. 뉴스는 실제 주가에 이미 들어 있어 카드를 뽑지 않아요.")
    else:
        st.caption("가상의 10종목과 가상의 주가로 둬요. 판 번호마다 주가와 뉴스가 달라요.")
    st.markdown("#### 게임 길이")
    years = st.radio("게임 길이", list(YEAR_OPTIONS), index=1, horizontal=True, label_visibility="collapsed",
                     disabled=real)
    if real:
        st.caption("실제 시장은 2018~2025년, 8년으로 정해져 있어요.")
    with st.expander("고급 설정"):
        seed = st.number_input("판 번호 (같은 번호 = 같은 주사위·뉴스·주가)", 0, 999_999, 2026)
        model_seed = st.number_input("AI 모델 번호", 0, 4, 0)

    def start():
        st.session_state.demo = Demo(YEAR_OPTIONS[years], int(seed), int(model_seed), real=real)

    st.button("게임 시작 ▶", type="primary", on_click=start, width="stretch")


# ── 게임 화면 ───────────────────────────────────────────────────────────────
FULLSCREEN_CSS = """<style>
/* 게임 화면: Streamlit 머리말·여백을 없애고 보드가 화면을 채운다 */
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none !important}
[data-testid="stMainBlockContainer"]{padding:0 !important;max-width:100% !important}
[data-testid="stAppViewContainer"],.stApp{background:radial-gradient(ellipse at 50% 45%,#f4fbff 0%,#d7ecfa 45%,#a9d3f0 100%)}
/* 화면 = 보드 80% + 오른쪽 비중 사이드바 20% */
.stApp .stage{left:40vw;width:min(80vw,calc(100vh * 100 / 72))}
.side{position:fixed;right:0;top:0;width:20vw;height:100vh;overflow-y:auto;box-sizing:border-box;z-index:40;
  padding:14px 12px;background:linear-gradient(180deg,#1e2530,#2b3442);color:#fff;font-family:system-ui,sans-serif;
  box-shadow:-6px 0 18px #0003}
.side .st{font-size:15px;font-weight:800;margin-bottom:10px}
.sp{background:#ffffff12;border-radius:10px;padding:8px 10px;margin-bottom:10px;border-left:5px solid var(--c)}
.sp.now{box-shadow:0 0 0 2px #ffd54f,0 0 12px #ffd54f66}
.sp .hd{display:flex;align-items:center;gap:5px;font-weight:800;font-size:14px;flex-wrap:wrap}
.sp .hd .v{margin-left:auto;font-size:12px;font-weight:700;color:#ffd8a8}
.sp .hbar{display:flex;height:20px;border-radius:6px;overflow:hidden;background:#ffffff22;margin:7px 0 5px}
.sp .hbar i{display:block;height:100%;box-shadow:inset -1px 0 0 #1e2530}
.sp .top{font-size:11.5px;color:#d5dde6;line-height:1.55}
.side .slg{font-size:11px;color:#c9d3dd;line-height:1.9;margin-top:4px}
.side .slg span{display:inline-block;margin-right:8px;white-space:nowrap}
.side .slg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:3px;vertical-align:-1px}
.side .snote{font-size:10.5px;color:#9fb0c0;margin-top:6px;line-height:1.45}
/* 지금 할 일: 보드 가운데 떠 있는 카드 */
.st-key-hud{position:fixed !important;left:40vw;top:53%;transform:translate(-50%,-50%);z-index:50;
  width:min(380px,29vw);max-height:46vh;overflow-y:auto;background:#ffffffe8;border-radius:14px;
  padding:10px 14px 4px;box-shadow:0 10px 28px #1c2b3a33;backdrop-filter:blur(4px)}
.st-key-hud:has(.wide-hud){width:min(600px,46vw);max-height:72vh}
/* 방금 도착한 칸을 가리지 않게: 도착 칸이 보드 위쪽이면 카드를 아래로, 아래쪽이면 위로 비킨다 */
.st-key-hud:has(.hud-low){top:63%;max-height:42vh}
.st-key-hud:has(.hud-high){top:42%;max-height:42vh}
.st-key-hud [data-testid="stVerticalBlock"]{gap:.45rem}
.st-key-hud h4{font-size:17px !important;padding:2px 0 !important}
.st-key-hud .chips{display:none}
.st-key-hud .turn{padding:6px 10px;margin:2px 0}
.st-key-hud .turn .dice{padding:4px 2px 2px}
.st-key-hud .turn .res{font-size:14px;margin-top:3px}
.st-key-hud [data-testid="stCaptionContainer"]{font-size:12px}
.hudtop{display:flex;justify-content:space-between;align-items:baseline;color:#1c2b3a}
.hudtop .y{font-size:18px;font-weight:800}.hudtop .y small{font-size:13px;color:#5a6b7b;font-weight:600}
.hudtop .s{font-size:13px;font-weight:700;color:#6a4ce2}
.hudnews{font-size:12px;color:#4a5a6a;margin:2px 0 6px}
</style>"""


def game(d: Demo) -> None:
    """보드가 화면을 채우고, 지금 할 일은 보드 가운데 카드 하나에만 나온다."""
    html(FULLSCREEN_CSS)
    key = (d.year, len(d.moves)) if d.phase in ("act", "ai") and d.moves else None
    anim = key is not None and st.session_state.get("_anim_key") != key  # 같은 이동은 한 번만 움직인다
    st.session_state["_anim_key"] = key
    html(board_html(d, info=False, anim=anim))
    html(holdings_sidebar(d))
    year = d.year if d.phase == "yearend" else min(d.year + 1, d.cfg.years)
    news = " · ".join(f"📰 {describe_card(k)}" for k in d.events) or "올해 뉴스는 아직 없어요"
    if d.real:
        news = "📈 실제 코스피 주가로 진행 중 (몇 년도인지는 게임이 끝나면 알려줘요)"
    with st.container(key="hud"):
        wide = "<span class='wide-hud'></span>" if d.phase in ("rebalance", "ai_rebalance") else ""
        if key is not None:
            r, c = grid_cell(d.moves[-1]["square"])
            wide += "<span class='hud-low'></span>" if r + c < 8 else "<span class='hud-high'></span>"
        html(f"<div class='hudtop'><span class='y'>{year}년차 <small>/ {d.cfg.years}년</small></span>"
             f"<span class='s'>{STEPS[STEP_OF[d.phase]]}</span></div><div class='hudnews'>{news}</div>{wide}")
        if not d.trained:
            st.caption("⚠️ 학습된 AI 모델이 없어 AI가 학습 전 상태로 둬요.")
        action_panel(d)
        st.button("처음으로", type="tertiary", on_click=lambda: st.session_state.pop("demo", None))


def main() -> None:
    global NAMES, REAL
    html(CSS)
    d = st.session_state.get("demo")
    NAMES, REAL = (d.names, d.real) if d is not None else (STOCK_NAMES, False)
    if d is None:
        setup()
    elif d.phase == "final":
        final_report(d)
    else:
        game(d)


main()
