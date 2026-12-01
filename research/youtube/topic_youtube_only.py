#!/usr/bin/env python3
"""유튜브 단독 토픽모델 (2024, 6개 채널) — KBS 단독(kbs/topic_*.py)과 짝을 이루는 매체별 토픽.

- 문서: 유튜브 2024 청크 1,240개(KBS 기사 길이 ≈3,500자, chunks.parquet). 토큰은 합동 토픽 캐시(_joint2024_tokens.parquet) 재사용
- 전처리·벡터화: topic_joint_2024.vectorizer() — 같은 STOP·구어 상투어·합동 토픽 불용어(TOPIC_STOP 16개), min_df=5, max_df=0.35
- K 선택: K ∈ {6, 8, 10, 12} — UMass 응집도와 시드 안정성(5개 시드 헝가리안 매칭 코사인), 둘 다 최고인 K (불일치 시 UMass 우선)
- 라벨 근거: 토픽별 UMass·안정성·relevance(λ=0.6)·FREX·대표 영상 — topic_label_metrics.py 와 같은 식
- 출력: master/yt_only_select_k.csv, yt_only_topics_K{K}.csv(라벨·지표·상위어·장르/채널 비중)
사용: python3 topic_youtube_only.py [K]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import LatentDirichletAllocation

from topic_joint_2024 import umass, vectorizer
from topic_select_k_joint import stability
from topic_label_metrics import per_topic_umass, stability as topic_stability

BASE = Path(__file__).parent
OUT = BASE / "master"
KS = [6, 8, 10, 12]
LAMBDA, W_FREX, TOPN = 0.6, 0.5, 15
LABELS = {          # 2026-12-01 지표(relevance·FREX·대표 영상) 확인 후 확정
    6: ["체제 내부·권력층(처형·망명·외교관)", "남북 생활 비교(일상·먹거리·생활환경)", "남한 정치·통일·탈북민 사회",
        "남북 군 생활·복무 경험", "북러 군사협력·우크라이나 전쟁·무기", "탈북·정착 개인사(가족·이동)"],
}


def fit(K, X, seed=42):
    return LatentDirichletAllocation(n_components=K, max_iter=30, learning_method="batch",
                                     doc_topic_prior=0.1, topic_word_prior=0.01, random_state=seed).fit(X)


def main():
    docs = pd.read_parquet(OUT / "_joint2024_tokens.parquet")
    docs = docs[docs.media == "유튜브"].reset_index(drop=True)
    vec = vectorizer()
    X = vec.fit_transform(docs.text); vocab = np.array(vec.get_feature_names_out())
    Xb = (X > 0).astype(int); Dw = np.asarray(Xb.sum(axis=0)).ravel()
    print(f"유튜브 문서(청크) {X.shape[0]} · 어휘 {X.shape[1]}")

    rows = []
    for K in KS:
        ms = [fit(K, X, s) for s in range(5)]
        st, st_min = stability(ms)
        rows.append(dict(K=K, UMass=round(umass(fit(K, X), Xb, Dw), 3), 안정성평균=round(st, 3), 최저토픽안정성=round(st_min, 3)))
    sel = pd.DataFrame(rows); sel.to_csv(OUT / "yt_only_select_k.csv", index=False)
    print(sel.to_string(index=False))
    K = int(sys.argv[1]) if len(sys.argv) > 1 else int(sel.loc[sel.UMass.idxmax(), "K"])
    print(f"▶ 사용 K={K}")

    m = fit(K, X)
    stab = topic_stability(m, [fit(K, X, s) for s in range(5)])
    phi = m.components_ / m.components_.sum(axis=1, keepdims=True)
    pw = np.asarray(X.sum(axis=0)).ravel() / X.sum()
    theta = m.transform(X) * 100
    v = pd.read_parquet(OUT / "videos.parquet").set_index("video_id")
    vid = docs.doc_id.str.rsplit("_", n=1).str[0]
    th = pd.DataFrame(theta, columns=[f"T{k}" for k in range(K)])
    th["channel"] = docs.channel.values; th["genre"] = vid.map(v.genre).values
    labels = LABELS.get(K, [f"T{k}" for k in range(K)])
    out = []
    for k in range(K):
        rel = LAMBDA * np.log(phi[k]) + (1 - LAMBDA) * np.log(phi[k] / pw)
        excl = phi[k] / phi.sum(axis=0)
        frex = 1 / (W_FREX / (rankdata(excl) / len(excl)) + (1 - W_FREX) / (rankdata(phi[k]) / len(phi[k])))
        order = np.argsort(theta[:, k])[::-1]
        reps, seen = [], set()
        for i in order:
            t = v.loc[vid[i], "title"]
            if t not in seen:
                reps.append(f"[{docs.channel[i]}] {t[:40]}"); seen.add(t)
            if len(reps) == 3:
                break
        c = f"T{k}"
        out.append(dict(토픽=c, 라벨=labels[k] + ("" if stab[k] >= 0.5 else " (불안정)"),
                        유튜브전체=round(th[c].mean(), 1),
                        생활경험형=round(th[th.genre == "생활·경험형"][c].mean(), 1),
                        정세체제형=round(th[th.genre == "정세·체제형"][c].mean(), 1),
                        UMass=round(per_topic_umass(m.components_[k], Xb, Dw), 3), 안정성=round(stab[k], 3),
                        상위어=" · ".join(vocab[np.argsort(m.components_[k])[::-1][:12]]),
                        relevance=" · ".join(vocab[np.argsort(rel)[::-1][:10]]),
                        FREX=" · ".join(vocab[np.argsort(frex)[::-1][:10]]),
                        대표영상=" | ".join(reps),
                        **{f"ch_{ch}": round(g[c].mean(), 1) for ch, g in th.groupby("channel")}))
    df = pd.DataFrame(out).sort_values("유튜브전체", ascending=False)
    df.to_csv(OUT / f"yt_only_topics_K{K}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    for r in df.itertuples():
        print(f"\n{r.토픽} [{r.라벨}] 전체 {r.유튜브전체}% · 생활 {r.생활경험형}% · 정세 {r.정세체제형}% · "
              f"UMass {r.UMass} · 안정성 {r.안정성}\n  상위: {r.상위어}\n  rel : {r.relevance}\n  FREX: {r.FREX}\n  대표: {r.대표영상}")
    print("\n[채널별 비중 %]\n" + df.set_index("토픽")[[c for c in df.columns if c.startswith("ch_")]].to_string())


if __name__ == "__main__":
    main()
