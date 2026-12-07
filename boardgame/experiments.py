"""연구용 실험 전체 실행: 학습(시드 반복) → 1,000판 비교 → 추가 실험 → 표·그래프·보고서.

    python -m boardgame.experiments            # 전체 (이미 학습된 모델은 건너뜀)
    python -m boardgame.experiments --quick    # 빠른 점검용 (작은 규모, 별도 폴더)

실험 묶음(tag):
  main    : 업종 연동 '중', 사건 카드 있음. ②·③·팀 기여 보상을 시드 5개로 학습
  weak    : 업종 연동 '약'      strong : 업종 연동 '강'      noevent : 사건 카드 없음
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SECTOR_ONEHOT, SECTORS, GameConfig, MarketConfig
from .evaluate import pairwise_win, per_game_metrics, run_eval, summarize
from .policy import AgentPolicy
from .strategies import AgentStrategy, EqualWeight
from .train import TrainConfig, train

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"equal": "① 동일 비중", "individual": "② 개별 보상", "joint": "③ 공동 보상", "team": "③′ 팀 기여 보상"}
TAG_LABEL = {"weak": "약", "main": "중", "strong": "강", "noevent": "사건 없음"}


def tag_config(tag: str) -> GameConfig:
    m = MarketConfig()
    if tag in ("weak", "strong"):
        m = m.with_coupling(tag)
    if tag == "noevent":
        m = replace(m, events_enabled=False)
    return GameConfig(market=m)


def model_path(models: Path, tag: str, mode: str, seed: int) -> Path:
    return models / tag / f"{mode}_s{seed}.pt"


def _train_job(job):
    import torch
    torch.set_num_threads(1)
    models, tag, mode, seed, updates = job
    path = model_path(Path(models), tag, mode, seed)
    policy, history = train(mode, seed, tag_config(tag), TrainConfig(updates=updates))
    policy.save(path, tag=tag, mode=mode, seed=seed, updates=updates)
    path.with_suffix(".json").write_text(json.dumps(history))
    return f"{tag}/{mode}_s{seed}"


def train_all(models: Path, plan: dict, updates: int, workers: int) -> None:
    jobs = [(str(models), tag, mode, seed, updates)
            for tag, (modes, seeds) in plan.items() for mode in modes for seed in range(seeds)
            if not model_path(models, tag, mode, seed).exists()]
    if not jobs:
        print("학습: 모든 모델이 이미 있음")
        return
    print(f"학습: {len(jobs)}개 실행 (동시에 {workers}개)")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, done in enumerate(ex.map(_train_job, jobs), 1):
            print(f"  [{i}/{len(jobs)}] {done} 완료", flush=True)


def evaluate_tag(models: Path, tag: str, modes, seeds: int, n_games: int):
    """모델 시드마다 [동일 비중, 학습된 전략들]을 같은 1,000판에 앉힌다."""
    cfg = tag_config(tag)
    dfs, paths, sectors = [], [], []
    for seed in range(seeds):
        strats = [EqualWeight()] + [AgentStrategy(AgentPolicy.load(model_path(models, tag, m, seed)), NAMES[m])
                                    for m in modes]
        names = [NAMES["equal"]] + [NAMES[m] for m in modes]
        game = run_eval(cfg, strats, n_games)
        df = per_game_metrics(game, names)
        df["model_seed"] = seed
        dfs.append(df)
        paths.append(np.stack(game.wealth_hist) / cfg.start_cash)
        sectors.append((np.stack(game.alloc_hist) @ SECTOR_ONEHOT).mean((0, 1)))
    names = [NAMES["equal"]] + [NAMES[m] for m in modes]
    return pd.concat(dfs, ignore_index=True), np.concatenate(paths, axis=1), np.mean(sectors, axis=0), names


# ── 표 ──────────────────────────────────────────────────────────────────────
PCT_COLS = ("최대낙폭 평균", "반토막 비율", "판별 승률", "업종 쏠림", "평균 현금 비율", "거래비용 합계(시작 자금 대비)",
            "③이 ②를 이긴 비율")


def md_table(df: pd.DataFrame, index_name: str = "") -> str:
    def fmt(col, v):
        if isinstance(v, str):
            return v
        return f"{v:.1%}" if col in PCT_COLS else f"{v:.2f}"
    head = "| " + " | ".join([index_name] + list(df.columns)) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    # 지표가 열에 있든(전략별 표) 행에 있든(뒤집은 표) 지표 이름으로 형식을 고른다
    rows = ["| " + " | ".join([str(i)] + [fmt(i if i in PCT_COLS else c, v) for c, v in row.items()]) + " |"
            for i, row in df.iterrows()]
    return "\n".join([head, sep] + rows)


def seed_spread(df: pd.DataFrame) -> pd.DataFrame:
    """학습 시드마다 따로 낸 지표의 평균 ± 표준편차 (학습이 얼마나 안정적인지)."""
    per = df.groupby(["strategy", "model_seed"], sort=False).agg(
        median=("final", "median"), mean=("final", "mean"), mdd=("mdd", "mean"), sector=("sector_max", "mean"))
    g = per.groupby("strategy", sort=False)
    out = pd.DataFrame({
        "최종 자산 중앙값(배)": g["median"].mean().map("{:.2f}".format) + " ± " + g["median"].std().map("{:.2f}".format),
        "최종 자산 평균(배)": g["mean"].mean().map("{:.2f}".format) + " ± " + g["mean"].std().map("{:.2f}".format),
        "최대낙폭 평균 ": g["mdd"].mean().map("{:.1%}".format) + " ± " + g["mdd"].std().map("{:.1%}".format),
        "업종 쏠림 ": g["sector"].mean().map("{:.1%}".format) + " ± " + g["sector"].std().map("{:.1%}".format),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--updates", type=int, default=400, help="학습 업데이트 수 (× 256판)")
    ap.add_argument("--seeds", type=int, default=5, help="main 실험의 학습 시드 수")
    ap.add_argument("--extra-seeds", type=int, default=3, help="추가 실험의 학습 시드 수")
    ap.add_argument("--games", type=int, default=1000, help="평가용 판 수")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--quick", action="store_true", help="빠른 점검 (작은 규모, models_quick/·results_quick/)")
    a = ap.parse_args()
    suffix = ""
    if a.quick:
        a.updates, a.seeds, a.extra_seeds, a.games, suffix = 20, 2, 1, 200, "_quick"
    models, results = ROOT / f"models{suffix}", ROOT / f"results{suffix}"
    results.mkdir(exist_ok=True)

    plan = {
        "main": (("individual", "joint", "team"), a.seeds),
        "weak": (("individual", "joint"), a.extra_seeds),
        "strong": (("individual", "joint"), a.extra_seeds),
        "noevent": (("individual", "joint"), a.extra_seeds),
    }
    train_all(models, plan, a.updates, a.workers)

    print("평가 중…")
    ev = {tag: evaluate_tag(models, tag, modes, seeds, a.games) for tag, (modes, seeds) in plan.items()}
    df, paths, sectors, names = ev["main"]
    df.to_csv(results / "main_per_game.csv", index=False, encoding="utf-8-sig")
    main_tbl = summarize(df)
    main_tbl.to_csv(results / "main_summary.csv", encoding="utf-8-sig")

    # 추가 실험: ②·③만 놓고 비교 (main도 같은 기준으로 다시 요약)
    rows = []
    for tag in ("weak", "main", "strong", "noevent"):
        d = ev[tag][0]
        d = d[d["strategy"].isin([NAMES["equal"], NAMES["individual"], NAMES["joint"]])]
        d = d[d["model_seed"] < plan[tag][1]]
        s = summarize(d)
        s.insert(0, "실험", TAG_LABEL[tag])
        s["③이 ②를 이긴 비율"] = pairwise_win(d, NAMES["joint"], NAMES["individual"])
        rows.append(s.reset_index())
    extra = pd.concat(rows, ignore_index=True)
    extra.to_csv(results / "extra_experiments.csv", index=False, encoding="utf-8-sig")

    from . import plots
    hist = {m: [json.loads(model_path(models, "main", m, s).with_suffix(".json").read_text())
                for s in range(a.seeds)] for m in plan["main"][0]}
    plots.final_distribution(df, names[:3], results / "fig1_final_wealth.png")
    plots.wealth_paths(paths[:, :, :3], names[:3], results / "fig2_wealth_path.png")
    plots.sector_weights(sectors, names, results / "fig3_sector_weights.png")
    plots.coupling(extra[extra["실험"] != "사건 없음"], results / "fig4_coupling.png")
    plots.training_curves(hist, results / "fig5_training.png")

    # 보고서
    j_vs_i = pairwise_win(df, NAMES["joint"], NAMES["individual"])
    j_vs_e = pairwise_win(df, NAMES["joint"], NAMES["equal"])
    i_vs_e = pairwise_win(df, NAMES["individual"], NAMES["equal"])
    cols = ["실험", "strategy", "최종 자산 중앙값(배)", "하위 10%(배)", "최대낙폭 평균", "반토막 비율", "업종 쏠림", "③이 ②를 이긴 비율"]
    coup = extra[extra["실험"] != "사건 없음"][cols].rename(columns={"실험": "업종 연동", "strategy": "전략"})
    evt = extra[extra["실험"].isin(["중", "사건 없음"])][cols].replace({"중": "사건 있음"}).rename(columns={"strategy": "전략"})
    report = f"""# 실험 결과 (자동 생성)

- 학습: 전략·시드마다 {a.updates} 업데이트 × 256판 = {a.updates * 256:,}판, 시드 main {a.seeds}개 / 추가 실험 {a.extra_seeds}개
- 평가: 학습에 쓰지 않은 {a.games:,}판. 모든 전략이 같은 주사위·사건·주가를 겪는다.
- 자산은 시작 자금(1,000만 원) 대비 배수. 학습된 전략의 수치는 학습 시드들을 합친 값이다.
- 가상 시장의 결과이므로 실제 시장에 그대로 적용된다고 주장하지 않는다.

## 1. 세 전략 비교 (업종 연동 '중', 사건 카드 있음)

{md_table(main_tbl.T, "지표")}

같은 판 맞대결: ③이 ②를 이긴 비율 {j_vs_i:.1%}, ③이 ①을 이긴 비율 {j_vs_e:.1%}, ②가 ①을 이긴 비율 {i_vs_e:.1%}

### 학습 시드 간 편차 (평균 ± 표준편차)

{md_table(seed_spread(df), "전략")}

![최종 자산 분포](fig1_final_wealth.png)
![자산 경로](fig2_wealth_path.png)
![업종별 평균 비중](fig3_sector_weights.png)

## 2. 업종 연동 강도 (약·중·강)

{md_table(coup.set_index("업종 연동"), "업종 연동")}

![업종 연동 강도](fig4_coupling.png)

## 3. 사건 카드 유무

{md_table(evt.set_index("실험"), "실험")}

## 4. 학습 곡선

![학습 곡선](fig5_training.png)
"""
    (results / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"완료 → {results / 'REPORT.md'}")


if __name__ == "__main__":
    main()
