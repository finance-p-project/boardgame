"""결과 그래프 (matplotlib, PNG). 색은 전략·업종마다 고정한다."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SECTORS

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STRATEGY_COLOR = {"① 동일 비중": "#257de0", "② 개별 보상": "#f47230", "③ 공동 보상": "#00b894",
                  "③′ 팀 기여 보상": "#6a4ce2"}
SECTOR_COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

from matplotlib import font_manager

_installed = {f.name for f in font_manager.fontManager.ttflist}
_FONT = next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in _installed), "DejaVu Sans")

plt.rcParams.update({
    "font.family": _FONT,
    "axes.unicode_minus": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def final_distribution(df: pd.DataFrame, names, path) -> None:
    """최종 자산 분포: 로그 축 위의 윤곽선 히스토그램."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lo, hi = df["final"].quantile(0.002), df["final"].quantile(0.998)
    bins = np.geomspace(lo, hi, 45)
    for n in names:
        x = df.loc[df["strategy"] == n, "final"]
        ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), histtype="step", linewidth=2,
                color=STRATEGY_COLOR[n], label=f"{n} (중앙값 {x.median():.2f}배)")
    ax.axvline(1.0, color=AXIS, linewidth=1)
    ax.text(1.0, ax.get_ylim()[1], " 원금", color=INK2, fontsize=8, va="top")
    ax.set_xscale("log")
    ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if lo <= t <= hi]
    ax.set_xticks(ticks, [f"{t:g}배" for t in ticks])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("10년 뒤 최종 자산 (시작 자금 대비, 로그 축)")
    ax.set_ylabel("판의 비율")
    ax.set_title("최종 자산 분포 — 같은 판에서 세 전략")
    ax.legend(loc="upper right")
    _save(fig, path)


def wealth_paths(paths: np.ndarray, names, path) -> None:
    """자산 경로: 전략별 작은 그림. 선 = 중앙값, 띠 = 하위 10% ~ 상위 10%."""
    T = paths.shape[0]
    t = np.arange(T) / 2
    fig, axes = plt.subplots(1, len(names), figsize=(10, 3.6), sharey=True)
    for p, (ax, n) in enumerate(zip(axes, names)):
        q10, q50, q90 = np.quantile(paths[:, :, p], [0.1, 0.5, 0.9], axis=1)
        c = STRATEGY_COLOR[n]
        ax.fill_between(t, q10, q90, color=c, alpha=0.15, linewidth=0)
        ax.plot(t, q50, color=c, linewidth=2)
        ax.axhline(1.0, color=AXIS, linewidth=1)
        ax.set_title(n)
        ax.set_xlabel("연차")
        ax.set_xticks(range(0, T // 2 + 1, 2))
        for q, lab in ((q90, "상위 10%"), (q50, "중앙값"), (q10, "하위 10%")):
            ax.annotate(f"{lab} {q[-1]:.2f}배", (t[-1], q[-1]), xytext=(-4, 4), textcoords="offset points",
                        ha="right", fontsize=8, color=INK)
    axes[0].set_ylabel("자산 (시작 자금 대비 배수)")
    fig.suptitle("10년 자산 경로 (띠: 하위 10% ~ 상위 10%)", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def sector_weights(sectors: np.ndarray, names, path) -> None:
    """전략별 평균 업종 비중 (가로 누적 막대, 나머지는 현금)."""
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(names) + 1.4))
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for s, sec in enumerate(SECTORS):
        v = sectors[:, s]
        ax.barh(y, v, left=left, height=0.55, color=SECTOR_COLOR[s], edgecolor="white", linewidth=2, label=sec)
        for yi, vi, li in zip(y, v, left):
            if vi >= 0.06:
                ax.text(li + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=8,
                        color="#0b0b0b" if s == 3 else "white")
        left += v
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(False)
    ax.set_title("평균 업종 비중 (100%에서 모자란 부분은 현금)")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), handlelength=1, columnspacing=1.2)
    _save(fig, path)


def coupling(extra: pd.DataFrame, path) -> None:
    """업종 연동 강도에 따른 변화: 지표마다 작은 그림 하나 (축을 섞지 않는다)."""
    metrics = [("최종 자산 중앙값(배)", "최종 자산 중앙값", "{:.2f}배"), ("최대낙폭 평균", "최대낙폭 평균", "{:.1%}"),
               ("업종 쏠림", "업종 쏠림 (한 업종 최대 비중)", "{:.1%}")]
    order = ["약", "중", "강"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (col, title, f) in zip(axes, metrics):
        for n in extra["strategy"].unique():
            d = extra[extra["strategy"] == n].set_index("실험").loc[order]
            ax.plot(order, d[col], color=STRATEGY_COLOR[n], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=n)
            ax.annotate(f.format(d[col].iloc[-1]), (2, d[col].iloc[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_title(title)
        ax.set_xlabel("업종 연동 강도")
        ax.set_xlim(-0.2, 2.5)
        ax.yaxis.set_major_formatter(lambda v, _, f=f: f.format(v))
    axes[0].legend(loc="best")
    fig.tight_layout()
    _save(fig, path)


def training_curves(hist: dict, path) -> None:
    """학습 곡선: 학습 중인 판(탐색 포함)의 평균 로그 수익. 시드 평균, 이동평균으로 다듬음."""
    from .experiments import NAMES
    fig, ax = plt.subplots(figsize=(8, 4))
    for mode, runs in hist.items():
        y = np.mean([[h["mean_log_final"] for h in r] for r in runs], axis=0)
        k = max(1, len(y) // 20)
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        x = (np.arange(len(ys)) + k) * 256 / 1000
        ax.plot(x, ys, color=STRATEGY_COLOR[NAMES[mode]], linewidth=2, label=NAMES[mode])
    ax.set_xlabel("학습한 판 수 (천 판)")
    ax.set_ylabel("평균 로그 최종 자산 (ln 배수)")
    ax.set_title("학습 곡선 (시드 평균)")
    ax.legend(loc="lower right")
    _save(fig, path)
