"""
연체 예방 우선관리 - 분석 보고서 (reportgen.py)

1~7단계에서 계산한 결과를 한 장의 보고서로 묶는다.
 ① build(): 단계별 결과를 모아 보고서 내용(표·그래프·숫자)을 만든다.
 ② rule_text(): 숫자를 읽어 주는 기본 해석 문장을 만든다(인터넷 연결이 없어도 항상 작동).
 ③ gemini_text(): Gemini에 '집계한 숫자만' 보내 쉬운 해석을 받아 온다(키가 있을 때만, 화면에는 드러내지 않고 뒤에서 실행).
    고객 한 명 한 명의 정보는 보내지 않는다. 받아 온 문장은 한 문장씩 검사한다:
    보고서에 없는 숫자, 단위가 다른 숫자, 과장하는 말, 효과를 단정하는 말, 결과와 반대인 말이 있으면 그 문장을 빼고
    한 번 더 Gemini에 '근거가 있는 문장인지' 확인을 맡긴다. 빠진 자리는 ②의 기본 해석으로 채운다.
 ④ build_tables(), to_xlsx(): 단계별 표 전체를 엑셀 파일로 만든다. 보고서 부록에도 같은 표를 넣을 수 있다.
 ⑤ to_html(), to_pdf(): 같은 내용을 HTML과 PDF 파일로 만든다.

보고서 구성은 국내 신용평가사의 평가보고서 순서를 참고했다(신용 분야 독자에게 익숙한 순서):
  평가 개요 → 주요 재무지표 → 평가 의견 → 주요 등급논리 → (등급변동요인) → 본문 → 유의사항 → 등급 정의
이 보고서에서는 같은 자리에 다음을 둔다:
  분석 개요(제안 방식과 현재 방식) → 주요 지표(학습·검증·평가) → 분석 의견 → 주요 판단 근거 → 결론이 달라지는 조건
  → 단계별 상세 → 할 일 → 유의사항 → 지표와 용어의 정의
참고한 자료의 주소는 웹앱 7단계 '가정·한계·출처'에 있다. 문구와 디자인은 가져오지 않았다. 화면(app.py)과 분석(engine.py)은 건드리지 않는다.
"""
import html as _html
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import engine as core

BLUE, ORANGE, AQUA, GRAY, INK = "#5aaae8", "#f29b6c", "#4fc4a8", "#c5cbd3", "#16324a"
KST = timezone(timedelta(hours=9))
GEMINI_MODEL = "gemini-3.5-flash-lite"    # 빠르고 가벼운 안정 버전(2026.11 공식 모델 목록). 배포 앱에서 실제 키로 확인: 3.8-flash는 혼잡(503)이 잦았음
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
BANNED = ["조기경보", "조기 경보", "부도", "전화", "가설"]     # 이 서비스에서 쓰지 않는 표현
# 과장하거나 단정하는 말. 해석 문장에 들어 있으면 그 문장을 쓰지 않는다
OVERCLAIM = ["확실", "반드시", "보장", "틀림없", "무조건", "완벽", "획기", "압도", "탁월", "월등", "현저", "극대화", "혁신", "놀라", "엄청",
             "입증", "증명", "매우", "훨씬", "대폭", "급증", "급감", "크게 늘", "크게 줄", "크게 높", "크게 낮", "크게 개선", "크게 앞", "크게 웃", "최고의", "최상"]
# 연락의 효과를 사실처럼 말하는 표현. '예상', '기대', '가정' 같은 말이 함께 있을 때만 허용한다
EFFECT = re.compile(r"막을 수 있|줄일 수 있|예방할 수 있|방지할 수 있|낮출 수 있|막습니다|막아 줍니다|줄어듭니다|줄입니다|예방합니다|방지합니다|낮춥니다|해결")
HEDGE = ("예상", "기대", "가정", "가능성", "추정", "실험")
SECTION_IDS = ["data", "explore", "prep", "model", "strategy", "month"]


def pct(v) -> str:
    return f"{v:.2%}"


def num(v) -> str:
    return f"{int(v):,}"


def josa(word: str, a: str, b: str) -> str:
    """받침이 있으면 a, 없으면 b를 붙임. 예: josa('신경망', '을', '를') → '신경망을'"""
    ch = word.strip()[-1:] if word.strip() else ""
    has = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    return word + (a if has else b)


# ══════════════════════════════════════════════════════════════
# 1. 단계별 결과 모으기
# ══════════════════════════════════════════════════════════════
def strategy_facts(T: dict, D: dict, C: dict, cap_pct: float, krw_per_unit: float) -> dict:
    """5단계와 같은 계산: 비용이 가장 낮은 cut-off, 현재 방식과 제안 방식(평가용), 가정을 바꿨을 때"""
    y_va, e_va, p_va = T["y_va"].values, T["e_va"], D["p_va"]
    y_te, e_te, p_te = T["y_te"].values, T["e_te"], D["p_te"]
    fine = core.call_cutoff_table(y_va, p_va, e_va, C, np.round(np.arange(0.01, 0.91, 0.01), 2))
    avg_fn = float((e_va * C["loss_rate"] * (core.call_effect(C) - C["sms_effect"]))[y_va == 1].mean())
    fp_cost = C["call_cost"] + C["false_alarm"]
    K = int(round(len(y_te) * cap_pct / 100))
    pay0 = T["F_te"]["PAY_0_RAW"].values
    cur, new = core.current_plan(pay0, e_te, K), core.make_plan(p_te, e_te, C, K)
    zero = np.zeros(len(y_te), bool)
    r_cur, r_new = core.realized_saving(y_te, e_te, *cur, C), core.realized_saving(y_te, e_te, *new, C)
    r_cur_s, r_new_s = core.realized_saving(y_te, e_te, cur[0], zero, C), core.realized_saving(y_te, e_te, new[0], zero, C)
    scen = [("지금 설정", {}), ("손실률 20%", {"loss_rate": 0.20}), ("손실률 45%", {"loss_rate": 0.45}),
            ("문자 효과 0% (개별 안내 효과 10%)", {"sms_effect": 0.0, "call_effect_abs": 0.10}), ("문자 효과 14%", {"sms_effect": 0.14}),
            ("개별 안내 효과 1배", {"call_mult": 1.0}), ("개별 안내 효과 4배", {"call_mult": 4.0}),
            ("개별 안내 비용 2배", {"call_cost": C["call_cost"] * 2}), ("정상 고객 추가 손해 1,500원", {"false_alarm": 1500 / krw_per_unit})]
    sens = []
    for nm, chg in scen:
        c2 = dict(C, **chg)
        a = core.realized_saving(y_te, e_te, *core.current_plan(pay0, e_te, K), c2)["예상 절감액"]
        b = core.realized_saving(y_te, e_te, *core.make_plan(p_te, e_te, c2, K), c2)["예상 절감액"]
        sens.append((nm, a, b, b - a))
    cap = []
    for pc in sorted({1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0} | {float(cap_pct)}):
        kk = max(1, int(round(len(y_te) * pc / 100)))
        a = core.realized_saving(y_te, e_te, *core.current_plan(pay0, e_te, kk), C)["예상 절감액"]
        b = core.realized_saving(y_te, e_te, *core.make_plan(p_te, e_te, C, kk), C)["예상 절감액"]
        cap.append((pc, kk, a, b, b - a, abs(pc - float(cap_pct)) < 1e-9))
    return dict(cap=cap, fine=fine, avg_fn=avg_fn, fp_cost=fp_cost, ratio=(avg_fn / fp_cost if fp_cost > 0 else float("inf")),
                cut=D["cut"], n_cut=int((p_va >= D["cut"]).sum()), n_va=len(p_va), K=K, n_te=len(y_te), n_te_pos=int(y_te.sum()),
                base_loss=core.baseline_loss(y_te, e_te, C), cur=r_cur, new=r_new, cur_sms=r_cur_s["예상 절감액"], new_sms=r_new_s["예상 절감액"],
                diff=r_new["예상 절감액"] - r_cur["예상 절감액"], sens=sens, n_win=sum(1 for s in sens if s[3] > 0))


def month_facts(R: dict, new_raw: pd.DataFrame, C: dict, cap_pct: float, K: int | None = None, top: int = 10) -> dict | None:
    """6단계와 같은 계산: 이번 달 파일의 연락 대상, 기대 절감액, 분포 변화, 개별 안내 상위 고객"""
    S, lack = core.score_new(R, new_raw)
    if len(S) == 0:
        return None
    p, e = S["_p"].to_numpy(), core.exposure_of(S)
    K = int(round(len(S) * cap_pct / 100)) if K is None else int(min(K, len(S)))
    sms, call = core.make_plan(p, e, C, K)
    cur = core.current_plan(S["PAY_0_RAW"].to_numpy(), e, K)
    ex_new, ex_cur = core.expected_saving(p, e, sms, call, C), core.expected_saving(p, e, *cur, C)
    gain = core.call_gain(p, e, C)
    id_col = next((c for c in core.ID_LIKE if c in S.columns), None)
    ids = S[id_col].to_numpy() if id_col else np.arange(1, len(S) + 1)
    why = core.reasons(R, S)
    order = np.argsort(-gain, kind="stable")[:top]
    rows = [dict(rank=i + 1, id=ids[j], stage="개별 안내" if call[j] else "문자" if sms[j] else "연락 없음", p=float(p[j]), bill=float(e[j]), gain=float(gain[j]), why=why[j])
            for i, j in enumerate(order)]
    full = pd.DataFrame({"고객번호": ids, "연락 단계": np.where(call, "개별 안내", np.where(sms, "문자", "연락 없음")), "연체 확률": p, "최근 청구액": e,
                         "손익분기 확률": core.breakeven_prob(e, C), "개별 안내 기대 절감액": gain, "비고": np.where(S["_filled"].to_numpy() > 0, "채운 값 있음", ""), "주요 사유": why})
    full = full.iloc[np.argsort(-gain, kind="stable")].reset_index(drop=True)
    full.insert(0, "순위", range(1, len(full) + 1))
    psi = core.psi_table(R["F_tr"], S, [f for f in R["features"] if f not in core.NOMINAL])
    worst = psi.iloc[0]
    verdict = "안정" if worst["PSI"] < 0.10 else "주의" if worst["PSI"] < 0.25 else "재학습 권장"
    return dict(n=len(S), lack=len(lack), filled=int((S["_filled"] > 0).sum()), K=K, sms=int(sms.sum()), call=int(call.sum()),
                sms_ok=int((sms & (S["PAY_0_RAW"].to_numpy() <= 0)).sum()), saving=ex_new["기대 절감액"], cost=ex_new["연락 비용"],
                cur_saving=ex_cur["기대 절감액"], rows=rows, full=full, psi=psi, verdict=verdict, worst=str(worst["변수"]), worst_psi=float(worst["PSI"]))


def build(T: dict, D: dict, C: dict, cfg: dict, setup: dict, data_name: str, money, unit: str,
          month: dict | None = None, month_name: str = "", author: str = "") -> dict:
    """보고서 내용 만들기. money(v) = 금액을 화면 단위의 글자로 바꾸는 함수(숫자만, 단위 없음)"""
    m = lambda v: f"{money(v)} {unit}"
    F, y = T["F_tr"], T["y_tr"]
    y_all = pd.concat([T["y_tr"], T["y_va"], T["y_te"]])
    n_used, n_pos, rate = len(y_all), int(y_all.sum()), float(y_all.mean())
    n_blank = int(sum(T[k][[c for c in core.RAW_NEED if c in T[k].columns]].isna().sum().sum() for k in ("R_tr", "R_va", "R_te")))
    filled = T["filled"]["tr"] + T["filled"]["va"] + T["filled"]["te"]
    tr_pct = 100 - setup["valid_pct"] - setup["test_pct"]
    split_txt = f"{tr_pct} : {setup['valid_pct']} : {setup['test_pct']}"
    is_rec = set(setup["features"]) == set(core.FEATURES)
    demog = [core.kor(c) for c in setup["features"] if c in core.DEMOG]
    onehot = [core.kor(c) for c in setup["features"] if c in core.NOMINAL]
    chosen_name = core.MODEL_NAMES[D["chosen"]].split("(")[0]
    best = T["best"]

    # 2단계: 학습용 탐색
    base = float(y.mean())
    now_ok = (F["PAY_0"] == 0).to_numpy()
    yv = y.to_numpy()
    seg = core.watch_segments(F, y)
    pay0 = core.bin_rates(F["PAY_0"], y)
    corr = F[setup["features"]].astype(float).corrwith(pd.Series(yv, index=F.index)).sort_values(key=abs, ascending=False)

    # 3단계: 전처리
    b2 = F["BILL_AMT2"]
    ratio_raw = F["PAY_AMT1"] / b2.where(b2 > 0)
    vif = core.vif_table(core.design(F, T["features"], T["levels"]))

    # 4단계: 모형
    perf = D["perf"]
    auc_te = {k: float(roc_auc_score(T["y_te"], T["proba"][k]["te"])) for k in best}
    sm = D["summary"]
    ft = core.final_table(T, D)
    te_row = perf[(perf["모형"] == core.MODEL_NAMES[D["chosen"]]) & (perf["데이터"] == "평가용(Test)")].iloc[0]
    coef = pd.Series(best["logit"]["_est"].coef_[0], index=T["columns"]).sort_values(key=abs, ascending=False).head(5)
    ft_te = ft[ft["데이터"] == "평가용(Test)"]
    cm50 = ft_te.iloc[0]                                  # 평가용, cut-off 0.50의 혼동행렬

    # 5단계: 전략
    S = strategy_facts(T, D, C, cfg["cap_pct"], cfg["krw_per_unit"])
    cur, new = S["cur"], S["new"]
    up = (S["diff"] / cur["예상 절감액"]) if cur["예상 절감액"] > 0 else None
    up_txt = f"{up:+.2%}" if up is not None else "현재 방식은 절감액이 0 이하"

    v = dict(data_name=data_name, unit=unit, n_used=n_used, n_pos=n_pos, rate=rate, n_blank=n_blank, n_lack=len(T["lack"]), filled=filled,
             split=split_txt, n_tr=len(T["y_tr"]), n_va=len(T["y_va"]), n_te=len(T["y_te"]), base=base,
             ok_n=int(now_ok.sum()), ok_rate=float(yv[now_ok].mean()) if now_ok.any() else base,
             bad_n=int((~now_ok).sum()), bad_rate=float(yv[~now_ok].mean()) if (~now_ok).any() else base, seg=seg, pay0=pay0,
             n_feat=len(setup["features"]), is_rec=is_rec, demog=demog, onehot=onehot, n_cols=len(T["columns"]),
             ratio_max=float(ratio_raw.max()) if ratio_raw.notna().any() else 0.0, ratio_over=int((ratio_raw > 1).sum()), vif_max=float(vif.max()), vif_var=core.kor(vif.idxmax()),
             chosen=chosen_name, chosen_set=best[D["chosen"]]["설정"], why=D["why"], auc_te=auc_te, te_auc=float(te_row["AUC"]), te_recall=float(te_row["민감도(재현율)"]),
             te_acc=float(te_row["정확도"]), cut=D["cut"], S=S, up=up, up_txt=up_txt, month=month, month_name=month_name, m=m, corr=corr, coef=coef,
             cm_tp=int(cm50["TP"]), cm_fn=int(cm50["FN"]), cm_fp=int(cm50["FP"]), cm_tn=int(cm50["TN"]))

    sec = []
    # ── 01 데이터 ──
    sp_rows = [[nm, role, num(len(yy)), num(yy.sum()), pct(yy.mean())] for nm, role, yy in
               [("학습용(Train)", "모형 학습, 탐색, 전처리 값 계산", T["y_tr"]), ("검증용(Valid)", "모형·설정·cut-off 선택", T["y_va"]), ("평가용(Test)", "마지막에 한 번만 확인", T["y_te"])]]
    sec.append(dict(id="data", no="01", title="데이터 현황", en="Data", step="1단계 시작·데이터 올리기", blocks=[
        dict(type="kv", title="올린 데이터", rows=[("파일", data_name), ("분석한 고객", f"{num(n_used)}명"), ("다음 달 연체 고객", f"{num(n_pos)}명 ({pct(rate)})"),
                                                ("비어 있던 칸", f"{num(n_blank)}칸 (값을 채운 고객 {num(filled)}명)"), ("정보 부족으로 분리한 고객", f"{num(len(T['lack']))}명"),
                                                ("정답 열", str(T["target"]))]),
        dict(type="table", title=f"데이터 분할 (학습 : 검증 : 평가 = {split_txt}, 층화 추출)", head=["세트", "역할", "고객 수", "연체 고객", "연체율"], rows=sp_rows, align="llrrr"),
        dict(type="hbar", title="세트별 다음 달 연체율", unit="%", color=BLUE, ai=False,
             items=[(nm, float(yy.mean()) * 100, f"{pct(yy.mean())} · {num(len(yy))}명") for nm, _, yy in
                    [("학습용(Train)", 0, T["y_tr"]), ("검증용(Valid)", 0, T["y_va"]), ("평가용(Test)", 0, T["y_te"])]],
             ref=(rate * 100, f"전체 {pct(rate)}")),
        dict(type="note", title="읽는 법", wide=False,
             text="세 세트의 연체율이 전체 연체율과 비슷하면 층화 추출로 고르게 나뉜 것입니다. 학습용으로 모형을 만들고, 검증용으로 모형과 기준을 고르고, 평가용은 마지막에 한 번만 확인합니다. "
                  "연체 고객의 비중이 작으면 정확도만으로는 모형을 판단하기 어렵습니다.")]))

    # ── 02 탐색 ──
    corr_top = corr[[c_ for c_ in corr.index if c_ not in core.NOMINAL]].dropna().head(8)     # 순서가 없는 코드(성별 등)는 상관계수의 뜻이 없어 뺌
    seg_rows = [[r["고객군"], num(r["고객 수"]), pct(r["연체율"]), f"{r['지금 정상인 고객 평균 대비']:,.2f}배"] for _, r in seg.iterrows()]
    sec.append(dict(id="explore", no="02", title="데이터 탐색", en="Exploration", step="2단계 데이터 탐색 (학습용만 사용)", blocks=[
        dict(type="hbar", title="최근 달 연체 개월별 다음 달 연체율", unit="%", color=BLUE,
             items=[(f"{r['구간']}개월" if str(r["구간"]).replace(",", "").isdigit() else f"{r['구간']}", float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명") for _, r in pay0.iterrows()],
             ref=(base * 100, f"학습용 평균 {pct(base)}")),
        dict(type="hbar", title=f"다음 달 연체와 관련이 큰 변수 {num(len(corr_top))}개 (상관계수, +는 값이 클수록 연체율이 높음)", unit="", color=BLUE,
             items=[(core.kor(k_), abs(float(c_)), f"{float(c_):+.2f}", BLUE if c_ >= 0 else GRAY) for k_, c_ in corr_top.items()]),
        dict(type="kv", title="지금 연체 여부별 다음 달 연체율 (학습용)", rows=[("지금 연체 중인 고객", f"{num(v['bad_n'])}명 · 연체율 {pct(v['bad_rate'])}"),
                                                                ("지금 연체가 아닌 고객", f"{num(v['ok_n'])}명 · 연체율 {pct(v['ok_rate'])}"),
                                                                ("학습용 전체", f"{num(v['n_tr'])}명 · 연체율 {pct(base)}")]),
        dict(type="table", title=f"주목할 고객군: 지금은 연체가 아닌데 연체율이 높은 집단 (지금 정상인 고객 평균 {pct(seg.attrs['ok_rate'])})",
             head=["고객군", "고객 수", "연체율", "평균 대비"], rows=seg_rows or [["뚜렷한 고객군이 보이지 않음", "-", "-", "-"]], align="lrrr"),
        dict(type="note", title="읽는 법",
             text="막대가 점선(학습용 평균)보다 길면 평균보다 연체율이 높은 집단입니다. 상관계수는 -1에서 1 사이의 값이고, 0에서 멀수록 다음 달 연체와 관련이 큽니다. +는 값이 클수록 연체율이 높고, -는 값이 클수록 연체율이 낮다는 뜻입니다. "
                  "관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다. 탐색은 학습용 데이터로만 했습니다.")]))

    # ── 03 전처리·변수·가정 ──
    enc_txt = "상환상태: 0 이하 코드를 '연체 없음'으로 묶어 연체 개월 수로 넣음(순서형)" + (f" · {', '.join(onehot)}: 원-핫 인코딩" if onehot else "")
    prep_rows = [["결측치", "금액은 학습용 중앙값, 상환상태는 학습용 최빈값으로 채움", f"값을 채운 고객 {num(filled)}명, 정보 부족 {num(len(T['lack']))}명 분리"],
                 ["이상치", "상환 비율이 1을 넘으면 1로 맞춤. 금액은 실제 값이라 그대로 둠", f"처리 전 최댓값 {v['ratio_max']:,.2f}배, 1배 초과 {num(v['ratio_over'])}명"],
                 ["수치형 변환", "파생 변수를 만들고 표준화(평균 0, 표준편차 1)", f"모형에 들어가는 열 {num(len(T['columns']))}개"],
                 ["인코딩", "범주형 변수 → 숫자 변환, 그룹화", enc_txt],
                 ["변수 선정", "추천 14개 그대로" if is_rec else "추천과 다르게 직접 고름", f"{num(len(setup['features']))}개 · 겹침 정도(VIF 최댓값) {v['vif_max']:,.2f}"]]
    cost_rows = [["문자 1건 비용", f"{cfg['sms_krw']:,.0f}원"], ["개별 안내 1명 비용", f"{cfg['call_krw']:,.0f}원"], ["연체 시 손실률", f"청구액의 {cfg['loss_pct']:,.1f}%"],
                 ["문자로 연체를 막는 비율", f"{cfg['sms_eff_pct']:,.1f}%"], ["개별 안내 효과", f"문자의 {cfg['call_mult']:,.1f}배 ({core.call_effect(C):.0%})"],
                 ["정상 고객 안내 시 추가 손해", f"{cfg['false_krw']:,.0f}원"], ["개별 안내 가능 인원", f"고객의 {cfg['cap_pct']:,.1f}%"],
                 ["금액 환산", f"데이터 1단위 = {cfg['krw_per_unit']:,.2f}원"]]
    vif_top = vif.sort_values(ascending=False).head(6)
    ov = core.var_overview(T["R_tr"], F, setup["features"])
    type_rows = [[t_, f"{num(len(g_))}개", f"{num(int((g_['결측 수'] > 0).sum()))}개", ", ".join(str(x_) for x_ in g_["이름"])] for t_, g_ in ov.groupby("유형", sort=False)]
    sec.append(dict(id="prep", no="03", title="전처리, 변수, 가정", en="Preparation", step="3단계 전처리·변수·가정", blocks=[
        dict(type="table", title="전처리 요약 (대체값·평균·표준편차는 학습용에서만 계산)", head=["항목", "처리", "결과"], rows=prep_rows, align="lll", wide=True),
        dict(type="table", title="비용·효과 가정", head=["가정", "값"], rows=cost_rows, align="lr"),
        dict(type="hbar", title=f"변수끼리 겹치는 정도 (VIF가 큰 변수 {num(len(vif_top))}개)", unit="", color=BLUE,
             items=[(core.kor(k_), float(x_), f"{float(x_):,.2f}") for k_, x_ in vif_top.items()], ref=(10.0, "10 이상이면 겹침이 큼")),
        dict(type="table", title=f"모형에 넣은 변수 {num(len(setup['features']))}개 (유형별, 결측은 학습용 기준)", head=["유형", "변수 수", "결측이 있는 변수", "변수"], rows=type_rows, align="lrrl", wide=True),
        dict(type="note", title="읽는 법",
             text="VIF는 한 변수가 다른 변수들과 얼마나 겹치는지 나타냅니다. 10 이상이면 같은 정보를 담은 변수가 함께 들어간 것이어서 로지스틱 회귀의 계수를 해석하기 어렵습니다. "
                  "비용·효과 가정은 예상 절감액 계산에 그대로 쓰이므로, 값을 바꾸면 5단계의 금액이 달라집니다.")]))

    # ── 04 모형 ──
    model_rows = [[r["모형"], r["선택 설정"], f"{r['검증용 AUC']:.4f}", f"{auc_te[r['key']]:.4f}", money(r["검증용 예상 절감액"]), "최종 선택" if r["key"] == D["chosen"] else ""] for _, r in sm.iterrows()]
    mets = ["정확도", "정밀도", "재현율(민감도)", "특이도", "F1", "AUC"]
    cuts = list(ft["cut-off"].unique())
    hl_head = ["지표"] + [f"{c.split(' ')[0]} · {s}" for c in cuts for s in ["학습용", "검증용", "평가용"]]
    hl_rows = []
    for mt in mets:
        row = [mt]
        for c in cuts:
            for s in ["학습용(Train)", "검증용(Valid)", "평가용(Test)"]:
                val = float(ft[(ft["cut-off"] == c) & (ft["데이터"] == s)][mt].iloc[0])
                row.append(f"{val:.4f}" if mt == "AUC" else f"{val:.2f}")
        hl_rows.append(row)
    coef_rows = [[core.kor(k), "연체 확률을 올림" if val >= 0 else "연체 확률을 내림", f"{val:+.2f}"] for k, val in coef.items()]
    perf_rows = [[r["모형"], r["데이터"], f"{r['정확도']:.2f}", f"{r['정밀도']:.2f}", f"{r['민감도(재현율)']:.2f}", f"{r['특이도']:.2f}", f"{r['F1']:.2f}", f"{r['AUC']:.4f}",
                  "최종 선택" if r["모형"] == core.MODEL_NAMES[D["chosen"]] else ""] for _, r in perf.iterrows()]
    cm_rows = [[r["cut-off"], f"{num(r['TP'] + r['FN'])}명", f"{num(r['TP'])}명", f"{num(r['FN'])}명", f"{num(r['FP'])}명", f"{num(r['TN'])}명"] for _, r in ft_te.iterrows()]
    sec.append(dict(id="model", no="04", title="모형 학습과 비교", en="Model", step="4단계 모형 학습·비교 (선택은 검증용으로만)", blocks=[
        dict(type="table", title=f"세 모형 비교 (예상 절감액 단위: {unit})", head=["모형", "선택 설정", "검증용 AUC", "평가용 AUC", "검증용 예상 절감액", "선택"], rows=model_rows, align="llrrrl", wide=True, mark=5),
        dict(type="hbar", title=f"세 모형의 검증용 예상 절감액 (모형을 고른 기준, 단위: {unit})", unit=unit, color=BLUE,
             items=[(r["모형"], max(float(r["검증용 예상 절감액"]), 0.0), m(r["검증용 예상 절감액"]) + (" · 최종 선택" if r["key"] == D["chosen"] else ""), BLUE if r["key"] == D["chosen"] else GRAY) for _, r in sm.iterrows()]),
        dict(type="table", title="로지스틱 회귀에서 영향이 큰 변수 5개 (표준화 계수)", head=["변수", "방향", "계수"], rows=coef_rows, align="llr"),
        dict(type="table", title="세 모형의 학습용·평가용 성과 (cut-off 0.50)", head=["모형", "데이터", "정확도", "정밀도", "재현율(민감도)", "특이도", "F1", "AUC", "선택"], rows=perf_rows, align="llrrrrrrl", wide=True, mark=8, ai=False),
        dict(type="table", title=f"Performance Highlight · 최종 모형 {chosen_name} (cut-off " + " / ".join(cuts) + ")", head=hl_head, rows=hl_rows, align="l" + "r" * (len(hl_head) - 1), wide=True),
        dict(type="table", title=f"최종 모형의 혼동행렬 (평가용 {num(len(T['y_te']))}명)", head=["cut-off", "실제 연체 고객", "찾아낸 연체(TP)", "놓친 연체(FN)", "헛된 안내(FP)", "맞게 넘긴 정상(TN)"], rows=cm_rows, align="lrrrrr", wide=True),
        dict(type="note", title="읽는 법",
             text="학습용과 평가용의 값이 비슷하면 모형이 학습용에만 맞춰진 것이 아닙니다. 혼동행렬에서 놓친 연체(FN)는 연체할 고객을 정상으로 본 경우이고, 헛된 안내(FP)는 정상 고객을 연체할 고객으로 본 경우입니다. "
                  "cut-off를 낮추면 놓친 연체는 줄고 헛된 안내는 늘어납니다. 어느 쪽 실수가 더 비싼지는 5단계에서 비용으로 따집니다.")]))

    # ── 05 전략 ──
    strat_rows = [[nm, num(r["문자 인원"]), num(r["개별 안내 인원"]), num(r["개별 안내 중 실제 연체"]), money(r["막은 손실"]), money(r["연락 비용"]), money(r["예상 절감액"])]
                  for nm, r in [("현재 방식", cur), ("제안 방식", new)]]
    fine = S["fine"]
    is_cut = lambda r: abs(float(r["cut-off"]) - float(S["cut"])) < 1e-9
    pick = {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, round(float(S["cut"]), 2)}
    cut_pick = fine[fine["cut-off"].round(2).isin(pick)]
    cut_rows = [[f"{float(r['cut-off']):.2f}", f"{num(r['개별 안내 인원'])}명", f"{r['민감도(재현율)']:.2f}", f"{r['특이도']:.2f}", f"{r['정밀도']:.2f}", f"{r['정확도']:.2f}", f"{r['F1']:.2f}",
                 f"{num(r['놓친 연체(FN)'])}명", f"{num(r['헛된 안내(FP)'])}명", money(r["총 예상 비용"]), "비용 최소" if is_cut(r) else ""] for _, r in cut_pick.iterrows()]
    cap_rows = [[f"고객의 {pc_:g}%", f"{num(kk_)}명", money(a_), money(b_), money(d_), "지금 설정" if on_ else ""] for pc_, kk_, a_, b_, d_, on_ in S["cap"]]
    sec.append(dict(id="strategy", no="05", title="cut-off와 전략 비교", en="Strategy", step="5단계 cut-off·전략 비교 (평가용)", blocks=[
        dict(type="kv", title="두 가지 실수의 비용 (검증용)", rows=[("놓친 연체 1명의 평균 손해", m(S["avg_fn"])), ("헛된 안내 1명의 손해", m(S["fp_cost"])),
                                                            ("두 실수의 비용 차이", f"{S['ratio']:,.2f}배" if np.isfinite(S["ratio"]) else "-"), ("비용이 가장 낮은 cut-off", f"{S['cut']:.2f}"),
                                                            ("아무 연락도 안 할 때 예상 손실", m(S["base_loss"]))]),
        dict(type="hbar", title=f"예상 절감액 비교 (평가용 {num(S['n_te'])}명, 개별 안내 {num(S['K'])}명 한도)", unit=unit, color=BLUE,
             items=[("현재 방식", max(cur["예상 절감액"], 0), m(cur["예상 절감액"]), GRAY), ("제안 방식", max(new["예상 절감액"], 0), m(new["예상 절감액"]), BLUE)]),
        dict(type="table", title=f"현재 방식과 제안 방식 (금액 단위: {unit})", head=["방식", "문자 인원", "개별 안내 인원", "안내 중 실제 연체", "막은 손실", "연락 비용", "예상 절감액"], rows=strat_rows, align="lrrrrrr", wide=True),
        dict(type="table", title=f"cut-off별 지표와 총 예상 비용 (검증용 {num(S['n_va'])}명, 금액 단위: {unit})",
             head=["cut-off", "개별 안내 인원", "재현율(민감도)", "특이도", "정밀도", "정확도", "F1", "놓친 연체(FN)", "헛된 안내(FP)", "총 예상 비용", "비고"], rows=cut_rows, align="lrrrrrrrrrl", wide=True, mark=10),
        dict(type="hbar", title=f"cut-off별 총 예상 비용 (검증용, 짧을수록 좋음, 단위: {unit})", unit=unit, color=GRAY, ai=False,
             items=[(f"cut-off {float(r['cut-off']):.2f}", max(float(r["총 예상 비용"]), 0.0), m(r["총 예상 비용"]) + (" · 비용 최소" if is_cut(r) else ""), BLUE if is_cut(r) else GRAY) for _, r in cut_pick.iterrows()]),
        dict(type="note", title="읽는 법", wide=False,
             text="총 예상 비용은 놓친 연체의 손해와 헛된 안내의 비용을 더한 값입니다. cut-off를 낮추면 놓친 연체는 줄고 헛된 안내는 늘어납니다. 이 비용이 가장 낮은 cut-off를 검증용에서 골랐습니다. "
                  "아래 표는 개별 안내를 맡을 수 있는 인원이 달라질 때 예상 절감액이 어떻게 달라지는지 보여 줍니다. 모든 금액은 가정에 따른 예상값입니다."),
        dict(type="table", title=f"개별 안내 가능 인원이 달라지면 (평가용, 예상 절감액, 단위: {unit})", head=["개별 안내 한도", "개별 안내 가능 인원", "현재 방식", "제안 방식", "차이", "비고"], rows=cap_rows, align="lrrrrl", wide=True, mark=5)]))

    # ── 06 이번 달 명단 ──
    if month:
        psi_rows = [[str(r["변수"]), f"{float(r['PSI']):.2f}", str(r["판정"])] for _, r in month["psi"].head(5).iterrows()]
        top_rows = [[num(r["rank"]), str(r["id"]), r["stage"], pct(r["p"]), money(r["bill"]), money(r["gain"]), r["why"]] for r in month["rows"]]
        sec.append(dict(id="month", no="06", title="이번 달 관리 명단", en="Action List", step=f"6단계 이번 달 관리 명단 · {month_name}", blocks=[
            dict(type="kv", title="이번 달 연락 계획", rows=[("이번 달 파일의 고객", f"{num(month['n'] + month['lack'])}명"), ("정보 부족으로 뺀 고객", f"{num(month['lack'])}명"), ("확률을 계산한 고객", f"{num(month['n'])}명"), ("문자·앱 알림 대상", f"{num(month['sms'])}명 (그중 지금 연체가 아닌 고객 {num(month['sms_ok'])}명)"),
                                                       ("담당자 개별 안내 대상", f"{num(month['call'])}명 (한도 {num(month['K'])}명)"), ("기대 절감액", m(month["saving"])),
                                                       ("현재 방식의 기대 절감액", m(month["cur_saving"])), ("분포 변화 판정", f"{month['verdict']} ({month['worst']} PSI {month['worst_psi']:.2f})")]),
            dict(type="hbar", title=f"연락 단계별 인원 (이번 달 {num(month['n'])}명)", unit="명", color=BLUE,
                 items=[(nm_, float(n_), f"{num(n_)}명 ({pct(n_ / max(month['n'], 1))})", c_) for nm_, n_, c_ in
                        [("담당자 개별 안내", month["call"], BLUE), ("문자·앱 알림만 (개별 안내 대상 제외)", month["sms"] - month["call"], AQUA), ("연락 없음", month["n"] - month["sms"], GRAY)]]),
            dict(type="table", title=f"개별 안내 기대 절감액이 큰 고객 {num(len(top_rows))}명 (금액 단위: {unit})", head=["순위", "고객번호", "연락 단계", "연체 확률", "최근 청구액", "기대 절감액", "주요 사유"], rows=top_rows, align="rllrrrl", wide=True),
            dict(type="table", title=f"분포 변화 점검: PSI가 큰 변수 {num(len(psi_rows))}개 (판정: {month['verdict']})", head=["변수", "PSI", "판정"], rows=psi_rows, align="lrl"),
            dict(type="note", title="읽는 법", wide=False,
                 text="PSI는 이번 달 고객의 분포가 학습 때와 얼마나 달라졌는지 나타냅니다. 0.10 미만이면 안정, 0.10 이상이면 주의, 0.25 이상이면 최근 데이터로 다시 학습하는 것을 권합니다. "
                      "기대 절감액은 연체 확률과 청구액, 비용·효과 가정으로 계산한 예상값이며, 주요 사유는 원인이 아니라 신호입니다.")]))
    else:
        sec.append(dict(id="month", no="06", title="이번 달 관리 명단", en="Action List", step="6단계 이번 달 관리 명단", blocks=[
            dict(type="note", text="이번 달 고객 파일이 아직 없습니다. 6단계에서 이번 달 파일을 올린 뒤 보고서를 다시 만들면, 연락 대상 인원과 기대 절감액, 개별 안내 상위 고객이 이 자리에 들어갑니다.")]))

    kpis = [("제안 방식 예상 절감액", m(new["예상 절감액"]), f"평가용 {num(S['n_te'])}명 기준"),
            ("현재 방식보다", up_txt, f"현재 방식 {m(cur['예상 절감액'])}"),
            ("최종 모형", chosen_name, f"평가용 AUC {v['te_auc']:.4f}"),
            ("연락 대상 (제안 방식)", f"문자 {num(new['문자 인원'])}명", f"개별 안내 {num(new['개별 안내 인원'])}명"),
            ("비용이 가장 낮은 cut-off", f"{S['cut']:.2f}", f"놓친 연체가 헛된 안내의 {S['ratio']:,.2f}배 손해" if np.isfinite(S["ratio"]) else "")]
    snapshot = [("데이터", data_name), ("분석한 고객", f"{num(n_used)}명"), ("다음 달 연체율", pct(rate)), ("분할 (학습 : 검증 : 평가)", split_txt), ("입력 변수", f"{num(len(setup['features']))}개" + (" (추천 그대로)" if is_rec else " (직접 고름)")),
                ("최종 모형", f"{chosen_name}"), ("모형 설정", best[D["chosen"]]["설정"]), ("개별 안내 한도", f"고객의 {cfg['cap_pct']:,.1f}%"), ("손실률 가정", f"{cfg['loss_pct']:,.1f}%"), ("금액 단위", unit)]
    notes = ["예상 절감액은 실제 절감액이 아니라 비용·효과 가정에 따른 예상값입니다. 데이터에 연락·반응 기록이 없기 때문입니다.",
             "비용·효과 가정은 공개 자료와 해외 연구를 참고한 분석용 값입니다. 추후 직접 컨택할 금융사의 단가, 인력, 고객 반응 자료에 맞춰 조정할 부분입니다.",
             "예시 데이터는 대만 신용카드 고객(UCI, Default of Credit Card Clients)입니다. 국내 금융사에 쓰려면 해당 금융사의 데이터로 다시 학습해야 합니다.",
             "모형은 연체할 가능성이 높은 고객을 찾을 뿐입니다. 연락하면 실제로 연체가 줄어드는지는 실험으로 확인해야 합니다.",
             "관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다. 고객별 사유는 원인이 아니라 신호입니다."]
    if demog:
        notes.insert(0, "차별 소지 주의: " + ", ".join(demog) + "을(를) 모형에 넣었습니다. 비교용으로만 쓰고, 도입 전 집단별 결과를 점검해야 합니다.")
    tags = ["대출 후 사후관리", f"분할 {split_txt}", f"변수 {num(len(setup['features']))}개", f"최종 모형 {chosen_name}", f"단위 {unit}"]

    # ── 앞쪽 요약 (신용평가 보고서의 평가 개요 · 주요 재무지표 · 주요 등급논리 · 등급변동요인 자리) ──
    diff = S["diff"]
    overview = dict(type="table", title=f"분석 개요: 제안 방식과 현재 방식 (평가용 {num(S['n_te'])}명, 개별 안내 {num(S['K'])}명 한도)", head=["구분", "제안 방식", "현재 방식", "차이"], align="lrrr", wide=True, rows=[
        ["예상 절감액", m(new["예상 절감액"]), m(cur["예상 절감액"]), m(diff) + (f" ({up:+.2%})" if up is not None else "")],
        ["문자 대상", f"{num(new['문자 인원'])}명", f"{num(cur['문자 인원'])}명", f"{new['문자 인원'] - cur['문자 인원']:+,}명"],
        ["개별 안내 대상", f"{num(new['개별 안내 인원'])}명", f"{num(cur['개별 안내 인원'])}명", f"{new['개별 안내 인원'] - cur['개별 안내 인원']:+,}명"],
        ["개별 안내 대상 중 실제 연체", f"{num(new['개별 안내 중 실제 연체'])}명", f"{num(cur['개별 안내 중 실제 연체'])}명", f"{new['개별 안내 중 실제 연체'] - cur['개별 안내 중 실제 연체']:+,}명"],
        ["연락 비용", m(new["연락 비용"]), m(cur["연락 비용"]), m(new["연락 비용"] - cur["연락 비용"])]])
    f50 = ft[ft["cut-off"] == cuts[0]].set_index("데이터")
    sets = ["학습용(Train)", "검증용(Valid)", "평가용(Test)"]
    highlight = dict(type="table", title=f"주요 지표: 최종 모형 {chosen_name} (cut-off 0.50)", head=["지표", "학습용", "검증용", "평가용"], align="lrrr", wide=True, rows=
                     [["고객 수"] + [f"{num(f50.loc[x, '고객 수'])}명" for x in sets], ["다음 달 연체율"] + [pct(yy.mean()) for yy in (T["y_tr"], T["y_va"], T["y_te"])]]
                     + [[mt] + [(f"{float(f50.loc[x, mt]):.4f}" if mt == "AUC" else f"{float(f50.loc[x, mt]):.2f}") for x in sets] for mt in ["AUC", "정확도", "정밀도", "재현율(민감도)", "특이도", "F1"]])
    reasons = []
    if diff <= 0:
        reasons.append(("이 데이터와 가정에서는 제안 방식이 현재 방식보다 낫지 않음", f"평가용 {num(S['n_te'])}명에서 제안 방식의 예상 절감액은 {m(new['예상 절감액'])}, 현재 방식은 {m(cur['예상 절감액'])}입니다. 비용·효과 가정과 개별 안내 한도를 다시 확인해야 합니다."))
    if len(seg):
        r0 = seg.iloc[0]
        reasons.append(("지금 연체가 아닌 고객 중에도 연체율이 높은 집단이 있음",
                        f"학습용에서 지금 연체가 아닌 고객 {num(v['ok_n'])}명의 연체율은 {pct(v['ok_rate'])}입니다. 그중 '{r0['고객군']}' {num(r0['고객 수'])}명은 {pct(r0['연체율'])}로 {r0['지금 정상인 고객 평균 대비']:,.2f}배입니다. "
                        "이미 연체된 고객만 보는 방식에서는 이 고객들이 빠집니다."))
    else:
        reasons.append(("지금 연체 여부가 다음 달 연체와 관련이 큼", f"학습용에서 지금 연체 중인 고객 {num(v['bad_n'])}명의 연체율은 {pct(v['bad_rate'])}, 지금 연체가 아닌 고객 {num(v['ok_n'])}명은 {pct(v['ok_rate'])}입니다."))
    if np.isfinite(S["ratio"]):
        reasons.append((f"놓친 연체 1명의 손해가 헛된 안내 1명의 {S['ratio']:,.2f}배" if S["ratio"] > 1 else "헛된 안내의 손해가 놓친 연체보다 큼",
                        f"검증용 기준으로 놓친 연체 1명의 평균 손해는 {m(S['avg_fn'])}, 헛된 안내 1명의 손해는 {m(S['fp_cost'])}입니다. 그래서 정확도가 아니라 비용으로 기준을 정했고, 비용이 가장 낮은 cut-off는 {S['cut']:.2f}입니다."))
    reasons.append(("같은 인원이라도 고르는 기준에 따라 예상 절감액이 달라짐",
                    f"문자만 보낼 때의 예상 절감액은 제안 방식 {m(S['new_sms'])}, 현재 방식 {m(S['cur_sms'])}입니다. 개별 안내 {num(S['K'])}명을 더하면 제안 방식 {m(new['예상 절감액'])}, 현재 방식 {m(cur['예상 절감액'])}입니다. "
                    "제안 방식은 연체 확률과 청구액을 함께 보고 기대 절감액이 큰 순서로 고릅니다."))
    reasons.append((f"최종 모형은 {chosen_name}", f"{D['why']}. 평가용 AUC는 " + ", ".join(f"{core.MODEL_NAMES[k_].split('(')[0]} {auc_te[k_]:.4f}" for k_ in best) + "입니다. 모형과 기준은 검증용으로만 골랐고 평가용은 마지막에 한 번만 확인했습니다."))
    d0 = S["sens"][0][3]
    trig_rows = []
    for nm, a_, b_, d_ in S["sens"]:
        verdict = "제안 방식의 예상 절감액이 더 큼" if d_ > 0 else "제안 방식의 우위가 사라짐"
        change = "기준" if nm == "지금 설정" else ("차이가 커짐" if d_ > d0 else "차이가 작아짐" if d_ < d0 else "차이가 같음")
        trig_rows.append([nm, money(a_), money(b_), money(d_), change, verdict])
    triggers = dict(type="table", title=f"가정이 달라질 때의 예상 절감액 (평가용, 단위: {unit})", head=["가정", "현재 방식", "제안 방식", "차이", "지금 설정 대비", "판정"], rows=trig_rows, align="lrrrll", wide=True)
    watch_rows = [["분포 변화(PSI)", "0.10 이상이면 주의, 0.25 이상이면 최근 데이터로 다시 학습", (f"이번 달 {month['verdict']} ({month['worst']} PSI {month['worst_psi']:.2f})" if month else "이번 달 파일 없음")],
                  ["개별 안내 효과", "문자와 같은 수준(1배)이면 개별 안내의 추가 이득이 없음", f"지금 가정 문자의 {cfg['call_mult']:,.1f}배"],
                  ["예방 효과 가정", "연락 여부와 납부 결과를 기록해 실제 값으로 바꾸면 금액을 다시 계산", f"지금 가정 문자 {cfg['sms_eff_pct']:,.1f}%"],
                  ["개별 안내 한도", "담당자 인원이 달라지면 대상과 금액을 다시 계산", f"지금 고객의 {cfg['cap_pct']:,.1f}% ({num(S['K'])}명)"]]
    watch = dict(type="table", title="다시 점검할 조건", head=["점검 항목", "기준", "지금 상태"], rows=watch_rows, align="lll", wide=True)
    glossary = [("다음 달 연체", "이 보고서의 정답. 1 = 다음 달 연체 발생, 0 = 정상 납부"),
                ("학습용·검증용·평가용", "데이터를 셋으로 나눈 것. 학습용으로 배우고, 검증용으로 모형과 기준을 고르고, 평가용은 마지막에 한 번만 확인"),
                ("cut-off", "연체 확률이 이 값 이상이면 '연체할 고객'으로 보는 기준선"),
                ("AUC", "연체 고객과 정상 고객을 얼마나 잘 가려내는지 나타내는 값. 0.5는 무작위, 1에 가까울수록 잘 가려냄"),
                ("정확도", "전체 고객 중 맞게 예측한 비율"), ("정밀도", "연체할 것으로 예측한 고객 중 실제로 연체한 비율"),
                ("재현율(민감도)", "실제 연체 고객 중 찾아낸 비율"), ("특이도", "실제 정상 고객 중 정상으로 예측한 비율"), ("F1", "정밀도와 재현율을 함께 본 값"),
                ("예상 절감액", "연락으로 막을 것으로 예상되는 손실에서 연락 비용을 뺀 금액. 비용·효과 가정에 따른 예상값"),
                ("기대 절감액", "고객 한 명에게 연락할 때 기대되는 절감액. 연체 확률 × 청구액 × 손실률 × 예방 효과 − 연락 비용"),
                ("현재 방식 · 제안 방식", "현재 방식은 이미 연체 중인 고객에게만 연락. 제안 방식은 기대 절감액이 큰 고객 순서로 문자와 개별 안내를 배정"),
                ("PSI", "이번 달 고객의 분포가 학습 때와 얼마나 달라졌는지 나타내는 값")]
    return dict(title="연체 예방 우선관리", sub="분석 보고서", data_name=data_name, author=author, made_at=datetime.now(KST).strftime("%Y.%m.%d %H:%M"),
                tags=tags, kpis=kpis, snapshot=snapshot, overview=overview, highlight=highlight, reasons=reasons, triggers=triggers, watch=watch, glossary=glossary,
                sections=sec, notes=notes, v=v)


# ══════════════════════════════════════════════════════════════
# 2. 기본 해석 문장 (규칙으로 만드는 문장. Gemini를 쓰지 못할 때도 보고서가 완성되게 함)
# ══════════════════════════════════════════════════════════════
def rule_text(doc: dict) -> dict:
    v = doc["v"]; S = v["S"]; m = v["m"]; cur, new = S["cur"], S["new"]
    better = S["diff"] > 0
    if better and v["up"] is not None:
        headline = f"제안 방식의 예상 절감액은 {m(new['예상 절감액'])}로, 현재 방식({m(cur['예상 절감액'])})보다 {v['up']:.2%} 큽니다."
    elif better:
        headline = f"제안 방식의 예상 절감액은 {m(new['예상 절감액'])}이고, 현재 방식은 {m(cur['예상 절감액'])}입니다."
    else:
        headline = f"이 데이터와 가정에서는 제안 방식의 예상 절감액({m(new['예상 절감액'])})이 현재 방식({m(cur['예상 절감액'])})보다 크지 않습니다."
    seg = v["seg"]
    seg_txt = (f"'{seg.iloc[0]['고객군']}' {num(seg.iloc[0]['고객 수'])}명의 연체율은 {pct(seg.iloc[0]['연체율'])}로, 지금 정상인 고객 평균({pct(seg.attrs['ok_rate'])})의 {seg.iloc[0]['지금 정상인 고객 평균 대비']:,.2f}배입니다."
               if len(seg) else "지금 정상인 고객 중에서 연체율이 뚜렷하게 높은 집단은 보이지 않았습니다.")
    corr = v["corr"][[c_ for c_ in v["corr"].index if c_ not in core.NOMINAL]].dropna()
    corr_txt = f" 다음 달 연체와 관련이 가장 큰 변수는 {core.kor(corr.index[0])}(상관계수 {float(corr.iloc[0]):+.2f})입니다." if len(corr) else ""
    summary = [
        f"분석한 고객 {num(v['n_used'])}명 중 다음 달 연체 고객은 {num(v['n_pos'])}명({pct(v['rate'])})입니다. 학습용 {num(v['n_tr'])}명, 검증용 {num(v['n_va'])}명, 평가용 {num(v['n_te'])}명으로 나눴습니다.",
        "지금은 연체가 아니어서 현재 방식에서는 빠지는 고객 중에도 위험한 집단이 있습니다. " + seg_txt,
        f"세 모형 중 {josa(v['chosen'], '을', '를')} 최종 모형으로 골랐고, 평가용 AUC는 {v['te_auc']:.4f}입니다.",
        f"평가용 {num(S['n_te'])}명에서 제안 방식은 문자 {num(new['문자 인원'])}명, 개별 안내 {num(new['개별 안내 인원'])}명에게 연락합니다. 현재 방식은 문자 {num(cur['문자 인원'])}명, 개별 안내 {num(cur['개별 안내 인원'])}명입니다.",
    ]
    sections = {
        "data": f"올린 파일에서 {num(v['n_used'])}명을 분석했고, 그중 {pct(v['rate'])}가 다음 달에 연체했습니다. 연체 고객이 적은 편이라 정확도만 보면 모형이 좋아 보이기 쉽습니다. "
                f"그래서 연체 고객을 얼마나 찾는지와 비용으로 판단합니다. 세 세트의 연체율이 같도록 {v['split']} 비율로 나눴습니다.",
        "explore": f"지금 연체 중인 고객 {num(v['bad_n'])}명은 {pct(v['bad_rate'])}가 다음 달에도 연체했고, 지금 연체가 아닌 고객 {num(v['ok_n'])}명은 {pct(v['ok_rate'])}가 연체했습니다. "
                   f"{seg_txt} 이런 고객이 연체 전에 먼저 연락해야 하는 대상입니다." + corr_txt,
        "prep": (f"빈칸은 학습용에서 구한 값으로 채웠고(고객 {num(v['filled'])}명), 정보가 너무 적은 고객 {num(v['n_lack'])}명은 따로 분리했습니다. " if (v["filled"] or v["n_lack"])
                 else "이 데이터에는 빈칸이 없어 채운 값이 없습니다. ") +
                f"상환상태는 연체 개월 수로 바꿔 넣었고, 변수는 {num(v['n_feat'])}개를 썼습니다" + (" (추천 14개 그대로)." if v["is_rec"] else " (추천과 다르게 직접 고름).")
                + f" 변수끼리 겹치는 정도(VIF)의 최댓값은 {v['vif_max']:,.2f}입니다. 평균과 표준편차 같은 값은 학습용에서만 계산해 검증용과 평가용을 미리 보지 않았습니다.",
        "model": f"로지스틱 회귀, 의사결정나무, 신경망을 같은 조건에서 학습했습니다. 선택 이유는 '{v['why']}'입니다. "
                 f"평가용에서 cut-off 0.50일 때 연체 고객 중 찾아낸 비율(민감도)은 {v['te_recall']:.2f}, 정확도는 {v['te_acc']:.2f}입니다. 이때 실제 연체 고객 {num(v['cm_tp'] + v['cm_fn'])}명 중 {num(v['cm_tp'])}명을 찾았고 {num(v['cm_fn'])}명을 놓쳤습니다. cut-off를 낮추면 더 많은 연체 고객을 찾습니다.",
        "strategy": (f"놓친 연체 1명의 평균 손해는 {m(S['avg_fn'])}, 헛된 안내 1명의 손해는 {m(S['fp_cost'])}입니다. " + (f"놓친 연체가 {S['ratio']:,.2f}배 비싸므로 " if np.isfinite(S["ratio"]) and S["ratio"] > 1 else "")
                     + f"비용이 가장 낮은 cut-off는 {S['cut']:.2f}입니다. 제안 방식의 예상 절감액은 {m(new['예상 절감액'])}, 현재 방식은 {m(cur['예상 절감액'])}입니다. "
                     f"가정을 바꿔 본 {num(len(S['sens']))}가지 경우 중 {num(S['n_win'])}가지에서 제안 방식의 예상 절감액이 더 큽니다."),
    }
    mo = v["month"]
    if mo:
        sections["month"] = (f"이번 달 고객 {num(mo['n'])}명 중 문자 대상은 {num(mo['sms'])}명, 담당자 개별 안내 대상은 {num(mo['call'])}명입니다. 기대 절감액은 {m(mo['saving'])}입니다. "
                             f"분포 변화 판정은 '{mo['verdict']}'입니다. " + {"안정": "학습 때와 비슷한 고객이므로 명단을 그대로 써도 됩니다.", "주의": "일부 변수의 분포가 달라졌으므로 결과를 볼 때 주의가 필요합니다.",
                                                                "재학습 권장": "분포가 크게 달라졌으므로 최근 데이터로 다시 학습한 뒤 명단을 만드는 것을 권합니다."}[mo["verdict"]])
    else:
        sections["month"] = "이번 달 고객 파일을 올리면 누구에게 문자를 보내고 누구에게 담당자가 개별 안내할지 명단이 만들어집니다."
    actions = ["개별 안내 대상은 기대 절감액이 큰 순서대로 담당자가 먼저 안내하고, 문자 대상에게는 납부일 전에 문자를 보냅니다.",
               "연락 여부와 납부 결과를 기록해, 지금은 가정으로 둔 예방 효과를 실제 값으로 바꿉니다.",
               "매달 분포 변화 점검에서 '재학습 권장'이 나오면 최근 데이터로 모형을 다시 학습합니다."]
    return dict(headline=headline, summary=summary, sections=sections, actions=actions, ai=False)


# ══════════════════════════════════════════════════════════════
# 3. Gemini 해석: 집계한 숫자만 보내고, 돌아온 문장을 한 문장씩 검사한다 (화면에는 드러내지 않음)
# ══════════════════════════════════════════════════════════════
def ai_facts(doc: dict) -> dict:
    """Gemini에 보내는 내용. 표의 숫자(집계값)와 설정뿐이며 고객 한 명 한 명의 정보는 넣지 않는다."""
    out = {"핵심 지표": {k: f"{a} / {b}" for k, a, b in doc["kpis"]}, "현황": dict(doc["snapshot"]), "단계별 결과": {}}
    for s in doc["sections"]:
        blocks = {}
        for b in s["blocks"]:
            if b.get("ai") is False or b["type"] == "note":
                continue                                       # 본문의 다른 표와 겹치는 블록, 읽는 법 안내는 보내지 않음
            if b["type"] == "table" and "고객번호" in b["head"]:
                continue                                       # 고객별 명단은 보내지 않음
            if b["type"] == "kv":
                blocks[b["title"]] = dict(b["rows"])
            elif b["type"] == "table":
                blocks[b["title"]] = [dict(zip(b["head"], r)) for r in b["rows"]]
            elif b["type"] == "hbar":
                blocks[b["title"]] = {it[0]: it[2] for it in b["items"]}
            elif b["type"] == "tags":
                blocks[b["title"]] = b["items"]
        out["단계별 결과"][s["id"] + " · " + s["title"]] = blocks
    for key in ("overview", "highlight", "triggers", "watch"):
        b = doc[key]
        out[b["title"]] = [dict(zip(b["head"], r)) for r in b["rows"]]
    out["주요 판단 근거"] = [f"{t}: {x}" for t, x in doc["reasons"]]
    out["용어"] = {a: b for a, b in doc["glossary"] if a in ("cut-off", "예상 절감액", "기대 절감액", "현재 방식 · 제안 방식")}
    out["유의사항"] = doc["notes"]
    return out


def make_prompt(doc: dict) -> str:
    return (
        "당신은 저축은행 여신 사후관리 담당자에게 분석 결과를 쉽게 풀어 주는 분석가입니다.\n"
        "아래 [분석 결과]는 '연체 예방 우선관리' 웹앱이 계산한 숫자입니다. 통계를 모르는 담당자가 읽고 바로 이해할 수 있게 해석해 주세요.\n\n"
        "[반드시 지킬 규칙]\n"
        "1. [분석 결과]에 있는 사실만 씁니다. 표에 없는 사실, 배경 지식, 업계 통계, 추측을 덧붙이지 않습니다.\n"
        "2. 숫자는 [분석 결과]에 있는 것만, 표기와 단위 그대로 씁니다. 반올림하거나 새로 계산한 숫자, 어림한 숫자, 단위를 바꾼 숫자를 쓰지 않습니다.\n"
        "3. 과장하지 않습니다. '매우', '훨씬', '크게', '대폭', '획기적', '확실히', '반드시', '보장', '입증' 같은 말을 쓰지 않고, 크기는 숫자로만 말합니다.\n"
        "4. 예상 절감액과 기대 절감액은 가정에 따른 예상값입니다. 실제로 아낀 돈처럼 쓰지 않고, 항상 '예상' 또는 '기대'라는 말을 붙입니다.\n"
        "5. 연락하면 연체가 줄어든다고 단정하지 않습니다. 모형은 연체할 가능성이 높은 고객을 찾을 뿐입니다. 원인이라고 말하지 않습니다.\n"
        "6. 불리한 결과도 그대로 씁니다. 제안 방식이 현재 방식보다 낫지 않으면 낫지 않다고 씁니다.\n"
        "7. 쉬운 우리말, '~합니다' 문체로 씁니다. 전문 용어는 처음 나올 때 괄호로 짧게 풀이합니다. 한 문장에는 한 가지 내용만 담습니다.\n"
        "8. 이 서비스는 연락 수단을 '문자'와 '개별 안내'라고 부릅니다. '조기경보', '부도', '전화', '가설'이라는 말은 쓰지 않습니다.\n"
        "9. 이모지, 마크다운 기호(*, #)를 쓰지 않습니다.\n"
        "10. 제안 방식은 cut-off로 대상을 정하지 않습니다. 고객별 기대 절감액이 큰 순서로 문자와 개별 안내를 배정합니다. cut-off와 제안 방식을 한 문장에서 연결하지 않습니다.\n"
        "11. 한 문장에는 표의 한 줄에서 나온 숫자만 씁니다. 서로 다른 줄의 숫자를 빼거나 더해 설명하지 않습니다. 분할 비율은 표에 적힌 표기 그대로 씁니다.\n"
        "12. 아래 JSON 형식으로만 답합니다. 다른 글은 붙이지 않습니다.\n\n"
        "[답 형식]\n"
        '{"headline": "가장 중요한 결론 한 문장",\n'
        ' "summary": ["핵심 요약 문장 3~4개"],\n'
        ' "sections": {"data": "데이터 현황 해석 2~3문장", "explore": "데이터 탐색 해석 2~3문장", "prep": "전처리·변수·가정 해석 2~3문장",\n'
        '              "model": "모형 비교 해석 2~3문장", "strategy": "cut-off와 전략 비교 해석 2~4문장", "month": "이번 달 관리 명단 해석 2~3문장"},\n'
        ' "actions": ["담당자가 이번 달에 할 일 3개"]}\n\n'
        "[분석 결과]\n" + json.dumps(ai_facts(doc), ensure_ascii=False, indent=1))


class GeminiError(Exception):
    pass


def _post(url: str, key: str, body: dict | None, timeout: int) -> dict:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode("utf-8"),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _err(e: urllib.error.HTTPError) -> tuple[int, str]:
    try:
        msg = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
    except Exception:
        msg = ""
    return e.code, msg


FALLBACK_MODELS = ("gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash")   # 첫 모델이 안 될 때 차례로 넘어갈 안정 버전


def _other_models(base: str, key: str, timeout: float, tried: list[str]) -> list[str]:
    """첫 모델이 안 될 때 넘어갈 모델. 알려진 가벼운 모델을 먼저, 그다음 모델 목록에서 찾은 flash 모델.
    모델 목록을 받을 수 있으면 그 안에 있는 것만 남긴다."""
    try:
        names = [mm["name"].split("/")[-1] for mm in _post(f"{base}/models?pageSize=200", key, None, timeout).get("models", [])
                 if "generateContent" in mm.get("supportedGenerationMethods", [])]
    except Exception:
        return [m for m in FALLBACK_MODELS if m not in tried]
    skip = ("image", "tts", "audio", "live", "embedding", "vision", "exp", "thinking", "robotics", "computer", "preview", "omni", "latest")
    cand = [n for n in names if n.startswith("gemini") and "flash" in n and not any(x in n for x in skip) and n not in tried]
    known = [m for m in FALLBACK_MODELS if m in cand]
    rest = [n for n in cand if n not in known]
    return known + sorted([n for n in rest if "lite" not in n], reverse=True) + sorted([n for n in rest if "lite" in n], reverse=True)


def _bodies(prompt: str, model: str, as_json: bool = True) -> list[dict]:
    """요청 본문 후보. 앞의 것이 거절(400)되면 다음 것으로 다시 보낸다.
    flash 모델은 기본으로 '생각'을 길게 해서 답이 늦다 → 생각 수준을 낮춤(low). lite 모델은 기본이 가장 낮아 그대로 둔다."""
    contents = [{"role": "user", "parts": [{"text": prompt}]}]
    cfg = {"temperature": 0, **({"responseMimeType": "application/json"} if as_json else {})}
    out = [{"contents": contents, "generationConfig": cfg}, {"contents": contents}]
    if "lite" not in model:
        out.insert(0, {"contents": contents, "generationConfig": {**cfg, "thinkingConfig": {"thinkingLevel": "low"}}})
    return out


def call_gemini(prompt: str, key: str, model: str = GEMINI_MODEL, timeout: int = 25, base: str = GEMINI_URL,
                log: list | None = None, waits: tuple = (2,), budget: float = 65.0, as_json: bool = True) -> tuple[str, str]:
    """Gemini에 물어보고 (답 글, 실제로 쓴 모델 이름)을 돌려준다. 실패하면 GeminiError.
    서버가 혼잡하다고 답하면(500·502·503·504) 잠깐 기다렸다가 한 번 더 묻고, 그래도 안 되거나 답이 늦으면 더 가벼운 모델로 넘어간다.
    전체 시간이 budget(초)을 넘지 않게 한다. log에는 (모델, 결과와 걸린 시간)이 차례로 쌓인다(점검용)."""
    log = [] if log is None else log
    t_end = time.time() + budget
    models, listed, last = [model], False, "Gemini 요청이 실패했습니다."
    i = 0
    while i < len(models) and i < 4:
        m, b, tries = models[i], 0, 0
        bodies = _bodies(prompt, m, as_json)
        while True:
            left = t_end - time.time()
            if left < 3:
                raise GeminiError("Gemini 응답이 너무 늦어 중단했습니다.")
            t0 = time.time()
            try:
                res = _post(f"{base}/models/{m}:generateContent", key, bodies[b], min(timeout, left))
                parts = (res.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if text.strip():
                    log.append((m, f"ok {time.time() - t0:.0f}초"))
                    return text, m
                log.append((m, f"empty {time.time() - t0:.0f}초")); last = "Gemini가 빈 답을 돌려주었습니다."
                break
            except urllib.error.HTTPError as e:
                code, msg = _err(e)
                log.append((m, f"{code} {time.time() - t0:.0f}초"))
                if "API key" in msg or code in (401, 403):
                    raise GeminiError("Gemini 키가 맞지 않거나 사용 권한이 없습니다. 키를 다시 확인해 주세요.")
                if code == 400 and b < len(bodies) - 1:
                    b += 1                                # 설정 항목을 받지 않는 경우 → 더 단순한 요청으로 다시
                    continue
                if code in (500, 502, 503, 504) and tries < len(waits):
                    time.sleep(waits[tries]); tries += 1  # 서버 혼잡 → 잠깐 기다렸다가 다시
                    continue
                last = {404: f"Gemini 모델 '{m}'을(를) 쓸 수 없습니다.", 429: "Gemini 사용 한도를 넘었습니다. 잠시 뒤 다시 시도해 주세요."}.get(code, f"Gemini 요청이 실패했습니다 (오류 {code}).")
                break                                     # 이 모델로는 안 됨 → 다른 모델로
            except Exception as e:
                log.append((m, f"{type(e).__name__} {time.time() - t0:.0f}초"))
                last = f"Gemini에 연결하지 못했습니다 ({type(e).__name__})."
                break                                     # 답이 늦거나 연결이 끊김 → 같은 모델을 다시 기다리지 않고 다른 모델로
        if not listed:
            models += _other_models(base, key, max(3, min(10, t_end - time.time())), models)[:3]
            listed = True
        i += 1
    raise GeminiError(last)


def ping_models(key: str, model: str = GEMINI_MODEL, base: str = GEMINI_URL, timeout: int = 20) -> list[tuple]:
    """점검용: 아주 짧은 질문을 모델마다 한 번씩 보내 (모델, 결과, 걸린 초, 서버가 준 설명)을 돌려준다. 고객 자료는 보내지 않는다."""
    out = []
    for m in [model] + [x for x in FALLBACK_MODELS if x != model]:
        t0 = time.time()
        try:
            res = _post(f"{base}/models/{m}:generateContent", key, _bodies("한 단어로만 답하세요: 하늘의 색은?", m, as_json=False)[0], timeout)
            parts = (res.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            out.append((m, "ok", round(time.time() - t0, 1), "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()[:40]))
        except urllib.error.HTTPError as e:
            code, msg = _err(e)
            out.append((m, str(code), round(time.time() - t0, 1), "키 문제" if "API key" in msg else msg[:160]))
        except Exception as e:
            out.append((m, type(e).__name__, round(time.time() - t0, 1), ""))
    return out


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NUM_UNIT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%p|%|명|배)?")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
_MODELS = ("로지스틱", "의사결정나무", "신경망")


def _norm(n: str) -> str:
    """숫자 표기를 비교할 수 있게 맞춤: 쉼표를 빼고 소수점 아래 끝의 0을 지움 (0.50 → 0.5, 9.0 → 9)"""
    n = n.replace(",", "").rstrip(".")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return n or "0"


def _numbers(text: str) -> set[str]:
    return {_norm(n) for n in _NUM.findall(text)}


def _unit_map(text: str) -> dict:
    """글에 나온 숫자마다 어떤 단위와 함께 쓰였는지: {'22.12': {'%'}, '5180': {'명', ''}}"""
    out: dict = {}
    for n, u in _NUM_UNIT.findall(text):
        out.setdefault(_norm(n), set()).add(u or "")
    return out


def _split(text: str) -> list[str]:
    text = _EMOJI.sub("", str(text)).replace("**", "").replace("#", "").replace("`", "").strip()
    return [x.strip() for x in re.split(r"(?<=[.!?。])\s+|\n+", text) if x.strip()]


def check_sentence(sent: str, units: dict, doc: dict) -> str | None:
    """해석 문장 하나를 검사한다. 문제가 없으면 None, 있으면 빼는 이유를 돌려준다."""
    if any(b in sent for b in BANNED):
        return "쓰지 않는 표현"
    if any(w in sent for w in OVERCLAIM):
        return "과장 표현"
    for n, u in _NUM_UNIT.findall(sent):
        k = _norm(n)
        if u in ("%", "%p", "배"):
            if u not in units.get(k, ()):
                return "보고서에 없는 숫자"                    # 비율·배수는 같은 단위로 보고서에 있어야 함
        elif k.isdigit() and int(k) <= 12:
            continue                                         # 1~12 같은 작은 수(단계, 개월, 가지 수)는 허용
        elif k not in units or units[k] <= {"%", "%p", "배"}:
            return "보고서에 없는 숫자"                        # 보고서에 없거나, 비율로만 나온 숫자를 인원·금액처럼 쓴 경우
    if re.search(r"절감|절약|아끼|아꼈|아낄|아낍|이득|이익|수익", sent) and not any(h in sent for h in ("예상", "기대", "가정")):
        return "예상값을 실제처럼 표현"
    if EFFECT.search(sent) and not any(h in sent for h in HEDGE):
        return "효과를 단정"
    S = doc["v"]["S"]
    if "제안 방식" in sent and S["diff"] <= 0 and re.search(r"더 큽|더 많|더 높|우수|유리|효과적|낫습니다|앞섭|앞서", sent) and "않" not in sent:
        return "결과와 반대"
    if "현재 방식" in sent and S["diff"] > 0 and re.search(r"현재 방식[이가은는]? ?(더 큽|더 낫|더 유리|더 우수|앞섭|앞서)", sent):
        return "결과와 반대"
    if "cut-off" in sent and "제안 방식" in sent:
        return "cut-off와 제안 방식을 연결"                    # 제안 방식은 cut-off가 아니라 기대 절감액 순서로 대상을 정함
    if re.search(r"(?<![\d,.])(\d[\d,]*)\s*명 중[^.]*제외[^.]*?(?<![\d,.])\1\s*명", sent) or re.search(r"\d+\s*대\s*\d+", sent):
        return "표와 다른 표현"                               # 'N명 중 ... 제외한 N명', '60대 20' 같은 잘못된 풀이
    chosen = doc["v"]["chosen"]
    if ("최종" in sent or "골랐" in sent or "선택" in sent) and not any(mn in sent for mn in _MODELS if mn in chosen) and any(mn in sent for mn in _MODELS if mn not in chosen):
        return "최종 모형이 다름"
    return None


def parse_ai(raw: str, doc: dict) -> tuple[dict, list]:
    """Gemini 답(JSON)을 읽어 부분별 문장 목록으로 만들고, 한 문장씩 검사해 통과한 문장만 남긴다.
    반환: (부분 이름 → 문장 목록, 뺀 문장과 이유 목록). 부분 이름: headline, summary/0.., sections/data.., actions/0.."""
    s = raw.strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        raise GeminiError("Gemini 답을 읽을 수 없습니다(형식이 다름).")
    try:
        ai = json.loads(s[a:b + 1])
    except Exception:
        raise GeminiError("Gemini 답을 읽을 수 없습니다(형식이 다름).")
    if not isinstance(ai, dict):
        raise GeminiError("Gemini 답을 읽을 수 없습니다(형식이 다름).")
    units = _unit_map(json.dumps(ai_facts(doc), ensure_ascii=False))
    raw_parts = {"headline": ai.get("headline", "")}
    for i, x in enumerate([x for x in (ai.get("summary") or []) if isinstance(x, str)][:5]):
        raw_parts[f"summary/{i}"] = x
    secs = ai.get("sections") if isinstance(ai.get("sections"), dict) else {}
    for k in SECTION_IDS:
        raw_parts[f"sections/{k}"] = secs.get(k, "") if isinstance(secs.get(k, ""), str) else ""
    for i, x in enumerate([x for x in (ai.get("actions") or []) if isinstance(x, str)][:4]):
        raw_parts[f"actions/{i}"] = x
    parts, dropped = {}, []
    for name, txt in raw_parts.items():
        keep = []
        for sent in _split(txt):
            why = check_sentence(sent, units, doc)
            if why:
                dropped.append((name, why, sent))
            else:
                keep.append(sent)
        parts[name] = keep
    return parts, dropped


def verify_prompt(doc: dict, sents: list[str]) -> str:
    return (
        "당신은 분석 보고서의 문장을 검수하는 사람입니다. 아래 [문장]은 [분석 결과]를 풀어 쓴 해석입니다.\n"
        "문장마다 [분석 결과]만으로 뒷받침되는지 판정해 주세요. 아래 중 하나라도 해당하면 '문제 있음'입니다.\n"
        " - [분석 결과]에 없는 사실이나 숫자를 말한다.\n"
        " - [분석 결과]와 다르거나 반대되는 내용이다(숫자가 가리키는 대상이 다른 경우 포함).\n"
        " - 결과를 실제보다 좋게 부풀리거나 단정한다.\n"
        " - 예상값을 실제 성과처럼 말하거나, 연락하면 연체가 줄어든다고 단정한다.\n"
        "문제가 없는 문장은 적지 않습니다. 아래 JSON 형식으로만 답합니다.\n"
        '{"bad": [{"no": 문장 번호, "why": "이유를 짧게"}]}\n\n'
        "[문장]\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(sents)) + "\n\n"
        "[분석 결과]\n" + json.dumps(ai_facts(doc), ensure_ascii=False, indent=1))


def verify_ai(parts: dict, doc: dict, key: str, model: str, base: str = GEMINI_URL, log: list | None = None) -> tuple[dict, list]:
    """두 번째 확인: 통과한 문장을 Gemini에 다시 보내 근거 없는 문장·과장된 문장을 골라 내게 한다.
    반환: (남은 문장, 뺀 문장과 이유). 확인 요청이 실패하면 GeminiError."""
    flat = [(name, i) for name, lst in parts.items() for i in range(len(lst))]
    if not flat:
        return parts, []
    raw, _ = call_gemini(verify_prompt(doc, [parts[n][i] for n, i in flat]), key, model, base=base, log=log, waits=(2,), budget=30.0)
    a, b = raw.find("{"), raw.rfind("}")
    try:
        bad = json.loads(raw[a:b + 1]).get("bad", []) if a >= 0 and b > a else None
    except Exception:
        bad = None
    if not isinstance(bad, list):
        raise GeminiError("확인 답을 읽을 수 없습니다(형식이 다름).")
    bad_no = {}
    for x in bad:
        try:
            bad_no[int(x["no"]) - 1] = str(x.get("why", ""))[:80]
        except Exception:
            continue
    out, dropped = {n: [] for n in parts}, []
    for j, (name, i) in enumerate(flat):
        if j in bad_no:
            dropped.append((name, "확인에서 걸림: " + bad_no[j], parts[name][i]))
        else:
            out[name].append(parts[name][i])
    return out, dropped


def assemble(parts: dict, fallback: dict) -> tuple[dict, int]:
    """통과한 문장으로 해석을 짜 맞춘다. 문장이 모자란 부분은 기본 해석을 쓴다. 반환: (해석, AI 문장을 쓴 부분의 수)"""
    out, used = dict(fallback), 0
    if parts.get("headline"):
        out["headline"], used = parts["headline"][0], used + 1
    summ = [" ".join(v) for k, v in sorted(parts.items()) if k.startswith("summary/") and v]
    if len(summ) >= 2:
        out["summary"], used = summ, used + 1
    secs = dict(fallback["sections"])
    for k in SECTION_IDS:
        if parts.get(f"sections/{k}"):
            secs[k], used = " ".join(parts[f"sections/{k}"]), used + 1
    out["sections"] = secs
    acts = [" ".join(v) for k, v in sorted(parts.items()) if k.startswith("actions/") and v]
    if len(acts) >= 2:
        out["actions"], used = acts, used + 1
    return out, used


def gemini_text(doc: dict, key: str, model: str = GEMINI_MODEL, base: str = GEMINI_URL, verify: bool = True) -> tuple[dict, dict]:
    """Gemini 해석을 만든다. 반환: (해석, 점검 정보). 해석을 하나도 쓰지 못하면 GeminiError.
    점검 정보는 화면에 드러내지 않는 기록이다: 쓴 모델, 요청 기록, 뺀 문장과 이유, 두 번째 확인 결과."""
    fallback = rule_text(doc)
    log: list = []
    info = dict(model=None, log=log, dropped=[], verify="안 함", used=0)
    try:
        raw, used_model = call_gemini(make_prompt(doc), key, model or GEMINI_MODEL, base=base, log=log)
        info["model"] = used_model
        parts, dropped = parse_ai(raw, doc)
        info["dropped"] = dropped
        if verify:
            try:
                parts, more = verify_ai(parts, doc, key, used_model, base=base, log=log)
                info["dropped"] = dropped + more
                info["verify"] = f"완료 (걸린 문장 {len(more)}개)"
            except GeminiError as e:
                info["verify"] = f"실패: {e}"
        text, n_used = assemble(parts, fallback)
    except GeminiError as e:
        e.info = info
        raise
    info["used"] = n_used
    if n_used == 0:
        e = GeminiError("검사를 통과한 문장이 없어 기본 해석을 썼습니다.")
        e.info = info
        raise e
    text["ai"] = True
    return text, info


# ══════════════════════════════════════════════════════════════
# 4. 표 전체: 단계별 표를 빠짐없이 모아 엑셀 파일과 보고서 부록으로 만든다
# ══════════════════════════════════════════════════════════════
def build_tables(doc: dict, T: dict, D: dict, C: dict, cfg: dict, setup: dict, conv, unit: str, money_fmt: str = "{:,.2f}") -> list[dict]:
    """단계별 표를 모두 모은다. conv(v) = 금액을 화면 단위의 '숫자'로 바꾸는 함수.
    각 표: sheet(엑셀 시트 이름), title, step, df, kinds(열별 표시 방식), body(보고서 본문에 이미 있는 표인지)"""
    v, S = doc["v"], doc["v"]["S"]
    F, y = T["F_tr"], T["y_tr"]
    y_te, e_te, p_te = T["y_te"].values, T["e_te"], D["p_te"]
    out = []

    def add(sheet, title, step, df, kinds=None, body=False):
        out.append(dict(sheet=sheet, title=title, step=step, df=df.reset_index(drop=True), kinds=kinds or {}, body=body, money_fmt=money_fmt))

    def from_block(sec_id, prefix):
        b = next(b for s in doc["sections"] if s["id"] == sec_id for b in s["blocks"] if b.get("title", "").startswith(prefix))
        return pd.DataFrame(b["rows"], columns=b.get("head") or ["항목", "값"])

    add("1 데이터 분할", f"데이터 분할 (학습 : 검증 : 평가 = {v['split']}, 층화 추출)", "1단계",
        pd.DataFrame([[nm, role, len(yy), int(yy.sum()), float(yy.mean())] for nm, role, yy in
                      [("학습용(Train)", "모형 학습, 탐색, 전처리 값 계산", T["y_tr"]), ("검증용(Valid)", "모형·설정·cut-off 선택", T["y_va"]), ("평가용(Test)", "마지막에 한 번만 확인", T["y_te"])]],
                     columns=["세트", "역할", "고객 수", "연체 고객", "연체율"]), {"고객 수": "int", "연체 고객": "int", "연체율": "pct"}, body=True)

    ov = core.var_overview(T["R_tr"], F, setup["features"])
    ov["정답과의 상관계수"] = ov["변수"].map(v["corr"])
    add("2 변수 목록", f"모형에 넣은 변수 {len(setup['features'])}개 (학습용 기준)", "2~3단계", ov,
        {"결측 수": "int", "결측 비율": "pct", "고유값 수": "int", "정답과의 상관계수": "f2"})
    add("2 연체 개월별 연체율", "최근 달 연체 개월별 다음 달 연체율 (학습용)", "2단계", v["pay0"][["구간", "고객 수", "연체율"]].rename(columns={"구간": "최근 달 연체 개월"}),
        {"고객 수": "int", "연체율": "pct"})
    add("2 주목할 고객군", "주목할 고객군: 지금은 연체가 아닌데 연체율이 높은 집단 (학습용)", "2단계", pd.DataFrame(v["seg"]),
        {"고객 수": "int", "연체율": "pct", "지금 정상인 고객 평균 대비": "f2"}, body=True)
    add("3 전처리 요약", "전처리 요약 (대체값·평균·표준편차는 학습용에서만 계산)", "3단계", from_block("prep", "전처리 요약"), body=True)
    add("3 비용 효과 가정", "비용·효과 가정", "3단계", from_block("prep", "비용·효과 가정"), body=True)

    sm = D["summary"].copy()
    sm["평가용 AUC"] = sm["key"].map(v["auc_te"])
    sm["검증용 예상 절감액"] = conv(sm["검증용 예상 절감액"])
    sm["선택"] = np.where(sm["key"] == D["chosen"], "최종 선택", "")
    add("4 세 모형 비교", f"세 모형 비교 (선택은 검증용으로만, 금액 단위: {unit})", "4단계",
        sm[["모형", "선택 설정", "검증용 AUC", "평가용 AUC", "검증용 예상 절감액", "선택"]].rename(columns={"검증용 예상 절감액": f"검증용 예상 절감액({unit})"}),
        {"검증용 AUC": "f4", "평가용 AUC": "f4", f"검증용 예상 절감액({unit})": "money"}, body=True)
    met = {c: "f2" for c in ["정확도", "정밀도", "민감도(재현율)", "재현율(민감도)", "특이도", "F1"]} | {"AUC": "f4"}
    add("4 모형별 성과", "세 모형의 학습용·평가용 성과 (cut-off 0.50)", "4단계", D["perf"], met, body=True)
    add("4 최종 모형 성과", f"최종 모형 {v['chosen']}의 학습용·검증용·평가용 성과와 혼동행렬", "4단계", core.final_table(T, D),
        met | {c: "int" for c in ["고객 수", "TP", "FN", "FP", "TN"]})
    coef = pd.Series(T["best"]["logit"]["_est"].coef_[0], index=T["columns"])
    coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
    add("4 로지스틱 계수", "로지스틱 회귀의 표준화 계수 전체 (절댓값이 큰 순서)", "4단계",
        pd.DataFrame({"변수": [core.kor(k) for k in coef.index], "방향": np.where(coef.to_numpy() >= 0, "연체 확률을 올림", "연체 확률을 내림"), "계수": coef.to_numpy()}), {"계수": "f2"})

    fine = S["fine"].copy()
    fine["총 예상 비용"] = conv(fine["총 예상 비용"])
    add("5 cut-off별 비교", f"cut-off별 지표와 총 예상 비용 (검증용 {len(D['p_va']):,}명, 비용이 가장 낮은 cut-off {S['cut']:.2f})", "5단계",
        fine.rename(columns={"총 예상 비용": f"총 예상 비용({unit})"}),
        {"cut-off": "f2", "개별 안내 인원": "int", "놓친 연체(FN)": "int", "헛된 안내(FP)": "int", f"총 예상 비용({unit})": "money"} | met)
    keys = ["문자 인원", "개별 안내 인원", "개별 안내 중 실제 연체", "막은 손실", "연락 비용", "예상 절감액"]
    cmp = pd.DataFrame([{"방식": nm, **{k: r[k] for k in keys}} for nm, r in [("현재 방식", S["cur"]), ("제안 방식", S["new"])]])
    for c in keys[3:]:
        cmp[c] = conv(cmp[c])
    add("5 전략 비교", f"현재 방식과 제안 방식 (평가용 {S['n_te']:,}명, 개별 안내 {S['K']:,}명 한도)", "5단계", cmp.rename(columns={c: f"{c}({unit})" for c in keys[3:]}),
        {c: "int" for c in keys[:3]} | {f"{c}({unit})": "money" for c in keys[3:]}, body=True)
    rows = [[f"고객의 {pc:g}%", kk, conv(a), conv(b), conv(d)] for pc, kk, a, b, d, _ in S["cap"]]
    add("5 안내 인원별 절감액", "개별 안내 가능 인원이 달라지면 (평가용, 예상 절감액)", "5단계",
        pd.DataFrame(rows, columns=["개별 안내 한도", "개별 안내 가능 인원", f"현재 방식({unit})", f"제안 방식({unit})", f"차이({unit})"]),
        {"개별 안내 가능 인원": "int", f"현재 방식({unit})": "money", f"제안 방식({unit})": "money", f"차이({unit})": "money"}, body=True)
    add("5 가정을 바꾸면", "가정을 바꾸면 (평가용, 예상 절감액)", "5단계",
        pd.DataFrame([[nm, conv(a), conv(b), conv(d)] for nm, a, b, d in S["sens"]], columns=["가정", f"현재 방식({unit})", f"제안 방식({unit})", f"차이({unit})"]),
        {f"현재 방식({unit})": "money", f"제안 방식({unit})": "money", f"차이({unit})": "money"}, body=True)

    mo = v.get("month")
    if mo and mo.get("full") is not None:
        full = mo["full"].copy()
        for c in ["최근 청구액", "개별 안내 기대 절감액"]:
            full[c] = conv(full[c])
        full = full.rename(columns={"최근 청구액": f"최근 청구액({unit})", "개별 안내 기대 절감액": f"개별 안내 기대 절감액({unit})"})
        add("6 이번 달 관리 명단", f"이번 달 관리 명단 전체 · {v['month_name']} ({len(full):,}명, 개별 안내 기대 절감액이 큰 순서)", "6단계", full,
            {"순위": "int", "연체 확률": "pct", "손익분기 확률": "pct", f"최근 청구액({unit})": "money", f"개별 안내 기대 절감액({unit})": "money"})
        add("6 분포 변화 점검", f"분포 변화 점검 (PSI, 판정: {mo['verdict']})", "6단계", mo["psi"], {"PSI": "f2"})
    return out


def _fmt(val, kind: str, money_fmt: str = "{:,.2f}") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if kind == "int":
        return f"{int(val):,}"
    if kind == "pct":
        return f"{val:.2%}"
    if kind == "f2":
        return f"{val:,.2f}"
    if kind == "f4":
        return f"{val:.4f}"
    if kind == "money":
        return money_fmt.format(val)
    return str(val)


def appendix_blocks(tables: list[dict]) -> list[dict]:
    """보고서 부록에 넣을 표: 본문에 없는 표 전체. 이번 달 명단은 개별 안내 대상만 넣는다(전체는 엑셀 파일)."""
    blocks = []
    for t in tables:
        if t["body"]:
            continue
        df, title = t["df"], t["title"]
        if t["sheet"].startswith("6 이번 달 관리 명단"):
            df = df[df["연락 단계"] == "개별 안내"]
            if not len(df):
                continue
            title = f"이번 달 개별 안내 대상 전체 ({len(df):,}명, 기대 절감액이 큰 순서). 문자 대상을 포함한 전체 명단은 엑셀 파일에 있습니다."
        kinds = t["kinds"]
        rows = [[_fmt(val, kinds.get(c, "text"), t["money_fmt"]) for c, val in zip(df.columns, r)] for r in df.itertuples(index=False, name=None)]
        blocks.append(dict(type="table", title=f"[{t['step']}] {title}", head=list(df.columns), rows=rows,
                           align="".join("r" if kinds.get(c) in ("int", "pct", "f2", "f4", "money") else "l" for c in df.columns), wide=True, small=True))
    return blocks


def to_xlsx(doc: dict, text: dict, tables: list[dict]) -> bytes:
    """표 전체를 엑셀 파일로. 첫 시트는 요약(핵심 지표·현황·해석), 그 뒤로 표마다 시트 하나."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    FONT = "맑은 고딕"
    head_fill, head_font = PatternFill("solid", fgColor="E6F3FD"), Font(name=FONT, bold=True, color="16324A", size=10)
    base, bold = Font(name=FONT, size=10), Font(name=FONT, size=10, bold=True)
    line = Border(bottom=Side(style="thin", color="D9E4EE"))
    numfmt = {"int": "#,##0", "pct": "0.00%", "f2": "#,##0.00", "f4": "0.0000"}

    def put(ws, r, c, val, font=base, fmt=None, wrap=False, fill=None):
        if isinstance(val, (np.integer,)):
            val = int(val)
        elif isinstance(val, (np.floating,)):
            val = None if np.isnan(val) else float(val)
        elif val is not None and not isinstance(val, (int, float, str, bool)):
            val = str(val)
        cell = ws.cell(row=r, column=c, value=val)
        if isinstance(val, str) and val[:1] in ("=", "+", "-", "@"):
            cell.data_type = "s"                          # 올린 파일의 글자가 엑셀 수식으로 실행되지 않게 글자로 고정
        cell.font = font
        if fmt:
            cell.number_format = fmt
        if wrap:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if fill:
            cell.fill = fill
        return cell

    def width(s) -> float:
        return sum(2.0 if ord(ch) > 0x2E80 else 1.1 for ch in str(s))

    wb = Workbook()
    ws = wb.active
    ws.title = "요약"
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 30, 46, 60
    put(ws, 1, 1, f"{doc['title']} {doc['sub']}", Font(name=FONT, size=15, bold=True, color="16324A"))
    put(ws, 2, 1, f"{doc['data_name']} · {doc['made_at']} (KST) · 연체 예방 우선관리 웹앱에서 작성" + (f" · {doc['author']}" if doc.get("author") else ""), Font(name=FONT, size=9, color="5D6B79"))
    r = 4

    def section(title, head, rows, wrap_col=None):
        nonlocal r
        put(ws, r, 1, title, Font(name=FONT, size=11, bold=True, color="1F6FB5")); r += 1
        for j, h in enumerate(head):
            put(ws, r, j + 1, h, head_font, fill=head_fill)
        r += 1
        for row in rows:
            for j, val in enumerate(row):
                cell = put(ws, r, j + 1, val, bold if j == 0 and len(row) > 1 else base, wrap=(wrap_col == j))
                cell.border = line
            if wrap_col is not None:
                ws.row_dimensions[r].height = max(15, 15 * (1 + int(width(row[wrap_col]) // (118 if wrap_col == 0 else 100 if wrap_col == 2 else 86))))
            r += 1
        r += 1

    section("핵심 지표", ["지표", "값", "기준"], [list(k) for k in doc["kpis"]])
    section("분석 현황", ["항목", "내용"], [list(k) for k in doc["snapshot"]])
    ws.merge_cells(start_row=r + 1, start_column=1, end_row=r + 1, end_column=3)
    section("핵심 요약", ["결론"], [[text["headline"]]], wrap_col=0)
    ws.row_dimensions[r - 2].height = 32
    for srow in text["summary"]:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
        put(ws, r, 1, "· " + srow, wrap=True); ws.row_dimensions[r].height = max(15, 15 * (1 + int(width(srow) // 118))); r += 1
    r += 1
    section("주요 판단 근거", ["번호", "근거", "내용"], [[i + 1, t_, x_] for i, (t_, x_) in enumerate(doc["reasons"])], wrap_col=2)
    section("단계별 해석", ["단계", "구분", "해석"], [[s["step"].split(" (")[0], s["title"], text["sections"].get(s["id"], "")] for s in doc["sections"]], wrap_col=2)
    section("이번 달에 할 일", ["순서", "할 일"], [[i + 1, a] for i, a in enumerate(text["actions"])], wrap_col=1)
    section("유의사항", ["번호", "내용"], [[i + 1, n] for i, n in enumerate(doc["notes"])], wrap_col=1)
    section("이 파일에 들어 있는 표", ["시트", "표 제목", "단계"], [[t["sheet"], t["title"], t["step"]] for t in tables])

    for t in tables:
        w = wb.create_sheet(re.sub(r"[\[\]:*?/\\]", " ", t["sheet"])[:31])
        df, kinds = t["df"], t["kinds"]
        put(w, 1, 1, t["title"], Font(name=FONT, size=11, bold=True, color="16324A"))
        put(w, 2, 1, f"{t['step']} · {doc['data_name']} · {doc['made_at']} (KST)", Font(name=FONT, size=9, color="5D6B79"))
        for j, c in enumerate(df.columns):
            cell = put(w, 4, j + 1, c, head_font, fill=head_fill)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        mf = "#,##0" if t["money_fmt"] == "{:,.0f}" else "#,##0.00"
        widths = [width(c) for c in df.columns]
        for i, row in enumerate(df.itertuples(index=False, name=None)):
            for j, val in enumerate(row):
                k = kinds.get(df.columns[j], "text")
                put(w, 5 + i, j + 1, val, fmt=mf if k == "money" else numfmt.get(k))
                if i < 400:
                    widths[j] = max(widths[j], width(_fmt(val, k, t["money_fmt"])))
        for j, wd in enumerate(widths):
            w.column_dimensions[get_column_letter(j + 1)].width = min(max(wd + 3, 9), 70)
        w.freeze_panes = "A5"
        if len(df) > 20:
            w.auto_filter.ref = f"A4:{get_column_letter(len(df.columns))}{4 + len(df)}"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════
# 5. HTML 보고서
# ══════════════════════════════════════════════════════════════
def esc(s) -> str:
    return _html.escape(str(s), quote=True)


CSS = """
*{box-sizing:border-box} html{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{margin:0;background:#eef3f8;color:#1f2d3a;font-family:'Pretendard','Noto Sans KR','Malgun Gothic','Apple SD Gothic Neo','NanumGothic',sans-serif;font-size:13px;line-height:1.55}
.page{max-width:1040px;margin:18px auto;background:#fff;border:1px solid #d9e4ee;border-radius:6px;overflow:hidden}
.top{display:flex;justify-content:space-between;gap:16px;padding:20px 26px 16px;background:linear-gradient(120deg,#dff0fd 0%,#eef7fe 60%,#f7fbff 100%);border-bottom:2px solid #5aaae8}
.kicker{font-size:11px;letter-spacing:.08em;color:#2a6fa8;font-weight:700;text-transform:uppercase}
.top h1{margin:2px 0 8px;font-size:25px;color:#16324a;line-height:1.25}
.top h1 small{font-size:14px;font-weight:600;color:#3b5a78;margin-left:8px}
.tag{display:inline-block;margin:0 5px 4px 0;padding:2px 9px;border-radius:999px;background:#fff;border:1px solid #b9d9f3;color:#2a6fa8;font-size:11px;font-weight:600}
.tag.on{background:#5aaae8;border-color:#5aaae8;color:#fff}
.meta{text-align:right;font-size:11.5px;color:#3b5a78;white-space:nowrap}
.meta b{display:block;font-size:13px;color:#16324a}
.btn{margin-top:8px;padding:6px 12px;border:1px solid #5aaae8;background:#5aaae8;color:#fff;border-radius:6px;font-size:12px;font-weight:700;cursor:pointer}
.kpis{display:grid;grid-template-columns:repeat(5,1fr);border-bottom:1px solid #d9e4ee}
.kpi{padding:12px 14px;border-right:1px solid #e6edf4}.kpi:last-child{border-right:0}
.kpi .l{font-size:11px;color:#5d6b79}.kpi .v{font-size:17px;font-weight:800;color:#16324a;margin:1px 0;word-break:keep-all}.kpi .s{font-size:11px;color:#5d6b79}
.kpi.main{background:#f6fbff}.kpi.main .v{color:#1f6fb5}
.body{padding:6px 26px 20px}
h2{display:flex;align-items:baseline;gap:8px;margin:20px 0 8px;font-size:16px;color:#16324a}
h2 .no{display:inline-flex;align-items:center;justify-content:center;min-width:28px;height:22px;padding:0 6px;border-radius:4px;background:#16324a;color:#fff;font-size:12px;font-weight:700}
h2 .en{font-size:11px;font-weight:700;color:#5aaae8;letter-spacing:.06em;text-transform:uppercase}
h2 .step{margin-left:auto;font-size:11px;font-weight:500;color:#5d6b79}
.two{display:grid;grid-template-columns:1.55fr 1fr;gap:18px;align-items:start}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 18px;align-items:start}.grid .wide{grid-column:1/-1}
.sum{border:1px solid #cfe5f7;border-radius:6px;background:#f6fbff;padding:12px 16px}
.sum .hl{font-size:15.5px;font-weight:800;color:#16324a;margin:0 0 6px;line-height:1.45}
.sum ul{margin:0;padding-left:18px}.sum li{margin:3px 0}
.rs{display:grid;grid-template-columns:1fr 1fr;gap:10px}.rs div{border:1px solid #cfe5f7;border-radius:6px;padding:9px 12px;background:#fff}
.rs b{display:block;color:#16324a;margin-bottom:3px}.rs i{display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:4px;background:#16324a;color:#fff;font-style:normal;font-weight:700;font-size:10.5px;margin-right:6px}
.gl td:first-child{white-space:nowrap;font-weight:700;color:#16324a;width:150px}.gl td{font-size:11px;color:#3b4a59}
.stack>div{margin-bottom:12px}
.apx table{font-size:10.5px}.apx th{white-space:normal}.apx .bt{margin-top:12px}.apx .x{overflow-x:auto}
.bt{font-size:12px;font-weight:700;color:#16324a;margin:0 0 4px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{background:#eef6fd;color:#16324a;font-weight:700;border-top:1.5px solid #16324a;border-bottom:1px solid #b9d9f3;padding:5px 7px;text-align:left;white-space:nowrap}
td{border-bottom:1px solid #e6edf4;padding:5px 7px;vertical-align:top}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.mark td{background:#f6fbff;font-weight:700}
table.kv td:first-child{color:#5d6b79;width:44%}table.kv td:last-child{font-weight:600;text-align:right}
.cmt{margin:10px 0 0;padding:9px 13px;border-radius:6px;background:#f3f6f9;border:1px solid #e1e8ef}
.cmt b{color:#1f6fb5;margin-right:6px}
.chips span{display:inline-block;margin:0 5px 5px 0;padding:2px 9px;border-radius:999px;background:#eef7fe;border:1px solid #cfe5f7;color:#2a6fa8;font-size:11px}
.note{padding:9px 13px;border:1px dashed #b9d9f3;border-radius:6px;color:#3b4a59;background:#fbfdff}
.act{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.act div{border:1px solid #cfe5f7;border-radius:6px;padding:9px 12px;background:#fff}
.act i{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;border-radius:50%;background:#5aaae8;color:#fff;font-style:normal;font-weight:700;font-size:11px;margin-right:6px}
.foot{margin-top:18px;padding:12px 26px 16px;background:#f7f9fb;border-top:1px solid #d9e4ee;font-size:11px;color:#5d6b79}
.foot ul{margin:4px 0 0;padding-left:16px}.foot b{color:#16324a}
svg text{font-family:inherit}
section{break-inside:avoid}
@page{size:A4;margin:11mm}
@media print{body{background:#fff;font-size:11px}.page{margin:0;border:0;max-width:none}.btn{display:none}.kpi .v{font-size:14px}h2{margin-top:14px}}
@media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.two,.grid,.act,.rs{grid-template-columns:1fr}.top{flex-direction:column}.meta{text-align:left}}
"""


def _svg_hbar(b: dict) -> str:
    """가로 막대 그래프(SVG). 이름은 막대 위, 값은 막대 끝에 글자로 적어 색에만 기대지 않게 함"""
    items = b["items"]
    vmax = max([it[1] for it in items] + ([b["ref"][0]] if b.get("ref") else []) + [1e-9])
    W, row, pad_r = 460, 34, 150
    H = row * len(items) + (20 if b.get("ref") else 6)
    bar_w = W - pad_r
    out = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='{esc(b['title'])}'>"]
    for i, it in enumerate(items):
        y = i * row
        w = max(2.0, bar_w * it[1] / vmax)
        color = it[3] if len(it) > 3 else b.get("color", BLUE)
        out.append(f"<text x='0' y='{y + 11}' font-size='11' fill='#3b4a59'>{esc(it[0])}</text>")
        out.append(f"<rect x='0' y='{y + 15}' width='{w:.1f}' height='12' rx='3' fill='{color}'><title>{esc(it[0])}: {esc(it[2])}</title></rect>")
        out.append(f"<text x='{w + 6:.1f}' y='{y + 25}' font-size='11' font-weight='700' fill='#16324a'>{esc(it[2])}</text>")
    if b.get("ref"):
        x = bar_w * b["ref"][0] / vmax
        out.append(f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{row * len(items)}' stroke='#98a3af' stroke-dasharray='4 3'/>")
        out.append(f"<text x='{x + 4:.1f}' y='{row * len(items) + 14}' font-size='10.5' fill='#5d6b79'>{esc(b['ref'][1])}</text>")
    out.append("</svg>")
    return "".join(out)


def _html_block(b: dict) -> str:
    cls = " class='wide x'" if b.get("small") else " class='wide'" if b.get("wide", b["type"] in ("tags", "note")) else ""
    t = f"<p class='bt'>{esc(b['title'])}</p>" if b.get("title") else ""
    if b["type"] == "kv":
        body = "<table class='kv'>" + "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in b["rows"]) + "</table>"
    elif b["type"] == "table":
        al = b.get("align", "l" * len(b["head"]))
        head = "".join(f"<th class='{'r' if al[i] == 'r' else ''}'>{esc(h)}</th>" for i, h in enumerate(b["head"]))
        rows = ""
        for r in b["rows"]:
            mark = " class='mark'" if b.get("mark") is not None and r[b["mark"]] else ""
            rows += f"<tr{mark}>" + "".join(f"<td class='{'r' if al[i] == 'r' else ''}'>{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        body = f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"
    elif b["type"] == "hbar":
        body = _svg_hbar(b)
    elif b["type"] == "tags":
        body = "<div class='chips'>" + "".join(f"<span>{esc(x)}</span>" for x in b["items"]) + "</div>"
    else:
        body = f"<div class='note'>{esc(b['text'])}</div>"
    return f"<div{cls}>{t}{body}</div>"


def to_html(doc: dict, text: dict) -> str:
    kpis = "".join(f"<div class='kpi{' main' if i == 0 else ''}'><div class='l'>{esc(a)}</div><div class='v'>{esc(b)}</div><div class='s'>{esc(c)}</div></div>" for i, (a, b, c) in enumerate(doc["kpis"]))
    snap = "<table class='kv'>" + "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in doc["snapshot"]) + "</table>"
    secs = ""
    for s in doc["sections"]:
        blocks = "".join(_html_block(b) for b in s["blocks"])
        secs += (f"<section><h2><span class='no'>{esc(s['no'])}</span>{esc(s['title'])}<span class='en'>{esc(s['en'])}</span><span class='step'>{esc(s['step'])}</span></h2>"
                 f"<div class='grid'>{blocks}</div><div class='cmt'><b>해석</b>{esc(text['sections'].get(s['id'], ''))}</div></section>")
    acts = "".join(f"<div><i>{i + 1}</i>{esc(a)}</div>" for i, a in enumerate(text["actions"]))
    apx = ""
    if doc.get("appendix"):
        apx = ("<section style='break-inside:auto'><h2><span class='no'>B</span>부록: 전체 표<span class='en'>Appendix</span><span class='step'>본문에 싣지 않은 단계별 표 전체</span></h2>"
               "<div class='grid apx'>" + "".join(_html_block(b) for b in doc["appendix"]) + "</div></section>")
    author = f"<br>작성 {esc(doc['author'])}" if doc.get("author") else ""
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(doc['title'])} {esc(doc['sub'])} - {esc(doc['data_name'])}</title><style>{CSS}</style></head>
<body><div class="page">
<div class="top"><div><div class="kicker">Delinquency Prevention · Analysis Report</div>
<h1>{esc(doc['title'])}<small>{esc(doc['sub'])} · {esc(doc['data_name'])}</small></h1>
<div>{''.join(f"<span class='tag{' on' if i == 0 else ''}'>{esc(t)}</span>" for i, t in enumerate(doc['tags']))}</div></div>
<div class="meta"><b>{esc(doc['made_at'])} (KST)</b>연체 예방 우선관리 웹앱에서 작성{author}<br><button class="btn" onclick="window.print()">PDF로 저장(인쇄)</button></div></div>
<div class="kpis">{kpis}</div>
<div class="body">
<section><h2><span class='no'>O</span>분석 개요<span class='en'>Overview</span><span class='step'>제안 방식과 현재 방식</span></h2><div class="grid">{_html_block(doc['overview'])}</div></section>
<section><h2><span class='no'>K</span>주요 지표<span class='en'>Key Indicators</span><span class='step'>학습용 · 검증용 · 평가용</span></h2><div class="grid">{_html_block(doc['highlight'])}</div></section>
<div class="two">
<section><h2><span class='no'>S</span>분석 의견<span class='en'>Opinion</span></h2>
<div class="sum"><p class="hl">{esc(text['headline'])}</p><ul>{''.join(f'<li>{esc(x)}</li>' for x in text['summary'])}</ul></div></section>
<section><h2><span class='no'>i</span>분석 현황<span class='en'>Snapshot</span></h2>{snap}</section>
</div>
<section><h2><span class='no'>R</span>주요 판단 근거<span class='en'>Key Considerations</span></h2>
<div class="rs">{''.join(f"<div><b><i>{i + 1}</i>{esc(t)}</b>{esc(x)}</div>" for i, (t, x) in enumerate(doc['reasons']))}</div></section>
<section><h2><span class='no'>C</span>결론이 달라지는 조건<span class='en'>What Could Change the Conclusion</span></h2>
<div class="stack">{_html_block(doc['triggers'])}{_html_block(doc['watch'])}</div></section>
{secs}
<section><h2><span class='no'>A</span>이번 달에 할 일<span class='en'>Action</span></h2><div class="act">{acts}</div></section>
{apx}
<section><h2><span class='no'>D</span>지표와 용어의 정의<span class='en'>Definitions</span></h2>
<table class="gl">{''.join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>" for a, b in doc['glossary'])}</table></section>
</div>
<div class="foot"><b>유의사항</b><ul>{''.join(f'<li>{esc(n)}</li>' for n in doc['notes'])}</ul>
<p style="margin:8px 0 0">표와 그래프의 숫자는 모두 웹앱이 계산한 값입니다. 해석 문장은 이 숫자를 바탕으로 자동으로 작성했으며, 보고서에 있는 숫자만 쓰도록 확인했습니다.
가정의 근거와 출처는 웹앱 7단계 '가정·한계·출처'에 있습니다.</p>
<p style="margin:6px 0 0">보고서의 순서는 국내 신용평가사 평가보고서의 구성(평가 개요, 주요 지표, 평가 의견, 주요 등급논리, 등급변동요인, 유의사항, 등급 정의)을 참고했습니다. 순서만 참고했으며, 이 보고서는 신용등급이나 신용평가 의견이 아닙니다.</p></div>
</div></body></html>"""


# ══════════════════════════════════════════════════════════════
# 6. PDF 보고서 (fpdf2 + 나눔고딕. 둘 중 하나라도 없으면 pdf_ready()가 False → 화면에서 HTML만 제공)
# ══════════════════════════════════════════════════════════════
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")


def pdf_ready() -> bool:
    try:
        import fpdf  # noqa: F401
    except Exception:
        return False
    return all(os.path.exists(os.path.join(FONT_DIR, f)) for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"))


def _rgb(hexcolor: str) -> tuple[int, int, int]:
    h = hexcolor.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _pdf_safe(o):
    """나눔고딕에 없는 글자를 비슷한 글자로 바꿈(예: 수학 빼기 기호 → 하이픈)"""
    if isinstance(o, str):
        return o.replace("\u2212", "-")
    if isinstance(o, dict):
        return {k: (v if k in ("v",) else _pdf_safe(v)) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_pdf_safe(x) for x in o)
    return o


def to_pdf(doc: dict, text: dict) -> bytes:
    doc, text = _pdf_safe(doc), _pdf_safe(text)
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    from fpdf.fonts import FontFace

    class PDF(FPDF):
        def footer(self):
            self.set_y(-10)
            self.set_font("Nanum", "", 7)
            self.set_text_color(*_rgb("#5d6b79"))
            self.cell(0, 5, f"연체 예방 우선관리 분석 보고서 · {doc['data_name']} · {doc['made_at']} (KST)", align="L")
            self.cell(0, 5, f"{self.page_no()} / {{nb}}", align="R", new_x=XPos.RIGHT, new_y=YPos.TOP)

    pdf = PDF(format="A4", unit="mm")
    pdf.add_font("Nanum", "", os.path.join(FONT_DIR, "NanumGothic-Regular.ttf"))
    pdf.add_font("Nanum", "B", os.path.join(FONT_DIR, "NanumGothic-Bold.ttf"))
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(True, 14)
    pdf.set_title(f"{doc['title']} {doc['sub']}")
    pdf.add_page()
    L, W = 12, 186

    def font(style="", size=8.5, color="#1f2d3a"):
        pdf.set_font("Nanum", style, size)
        pdf.set_text_color(*_rgb(color))

    def para(txt, w=W, x=None, size=8.5, style="", color="#1f2d3a", h=4.4):
        font(style, size, color)
        if x is not None:
            pdf.set_x(x)
        pdf.multi_cell(w, h, txt, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT, wrapmode="WORD")

    def height_of(txt, w, size=8.5, style="", h=4.4):
        font(style, size)
        return pdf.multi_cell(w, h, txt, dry_run=True, output="HEIGHT", wrapmode="WORD")

    def need(h):
        if pdf.get_y() + h > pdf.h - 14:
            pdf.add_page()

    # ── 머리띠 ──
    pdf.set_fill_color(*_rgb("#e6f3fd"))
    pdf.rect(0, 0, 210, 34, style="F")
    pdf.set_fill_color(*_rgb(BLUE))
    pdf.rect(0, 34, 210, 0.8, style="F")
    pdf.set_xy(L, 8)
    font("B", 7, "#2a6fa8"); pdf.cell(120, 4, "DELINQUENCY PREVENTION · ANALYSIS REPORT", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    font("B", 17, INK); pdf.cell(120, 9, doc["title"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    font("", 9, "#3b5a78"); pdf.cell(120, 5, f"{doc['sub']} · {doc['data_name']}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    font("", 7, "#2a6fa8"); pdf.cell(186, 5, "   ·   ".join(doc["tags"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_xy(L, 9); font("B", 9, INK); pdf.cell(W, 5, f"{doc['made_at']} (KST)", align="R")
    pdf.set_xy(L, 14); font("", 7.5, "#3b5a78"); pdf.cell(W, 4, "연체 예방 우선관리 웹앱에서 작성" + (f" · {doc['author']}" if doc.get("author") else ""), align="R")

    # ── 핵심 지표 5칸 ──
    y0, tw = 38, W / 5
    for i, (a, b, c) in enumerate(doc["kpis"]):
        x = L + i * tw
        pdf.set_draw_color(*_rgb("#cfe5f7")); pdf.set_fill_color(*_rgb("#f6fbff" if i == 0 else "#ffffff"))
        pdf.rect(x, y0, tw, 19, style="DF")
        pdf.set_xy(x + 2, y0 + 2); font("", 6.8, "#5d6b79"); pdf.cell(tw - 4, 3.5, a)
        size = 11.5
        font("B", size, "#1f6fb5" if i == 0 else INK)
        while pdf.get_string_width(b) > tw - 4 and size > 7:
            size -= 0.5; pdf.set_font("Nanum", "B", size)
        pdf.set_xy(x + 2, y0 + 6.5); pdf.cell(tw - 4, 6, b)
        size = 6.8; font("", size, "#5d6b79")
        while pdf.get_string_width(c) > tw - 4 and size > 5:
            size -= 0.3; pdf.set_font("Nanum", "", size)
        pdf.set_xy(x + 2, y0 + 13.5); pdf.cell(tw - 4, 3.5, c)
    pdf.set_xy(L, y0 + 23)

    def h2(no, title, en, step=""):
        need(16)
        y = pdf.get_y() + 1.5
        pdf.set_fill_color(*_rgb(INK)); pdf.rect(L, y, 8, 5.2, style="F", round_corners=True, corner_radius=0.8)
        pdf.set_xy(L, y); font("B", 7.5, "#ffffff"); pdf.cell(8, 5.2, no, align="C")
        pdf.set_xy(L + 10, y); font("B", 11, INK); pdf.cell(pdf.get_string_width(title) + 2, 5.2, title)
        font("B", 7, BLUE); pdf.cell(40, 5.6, en.upper())
        if step:
            pdf.set_xy(L, y); font("", 7, "#5d6b79"); pdf.cell(W, 5.2, step, align="R")
        pdf.set_xy(L, y + 7.5)

    def block_title(t, x=L, w=W):
        pdf.set_x(x); font("B", 8, INK)
        pdf.multi_cell(w, 4.2, t, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT, wrapmode="WORD")

    def kv_table(rows, x=L, w=W):
        for k, val in rows:
            hv = max(height_of(str(val), w * 0.56, 8, "B", 4.2), 4.2)
            need(hv + 2)
            y = pdf.get_y()
            pdf.set_xy(x, y + 0.6); font("", 8, "#5d6b79"); pdf.cell(w * 0.44, 4.2, str(k))
            pdf.set_xy(x + w * 0.44, y + 0.6); font("B", 8, "#1f2d3a")
            pdf.multi_cell(w * 0.56, 4.2, str(val), align="R", new_x=XPos.LMARGIN, new_y=YPos.TOP, wrapmode="WORD")
            pdf.set_y(y + hv + 1.2)
            pdf.set_draw_color(*_rgb("#e6edf4")); pdf.line(x, pdf.get_y(), x + w, pdf.get_y())

    def table(b):
        al = b.get("align", "l" * len(b["head"]))
        n = len(b["head"])
        fs = 6.2 if b.get("small") else 7.6            # 부록의 넓은 표는 작은 글씨
        font("B", fs)
        widths = [min(max([pdf.get_string_width(str(b["head"][i]))] + [pdf.get_string_width(str(r[i])) for r in b["rows"][:300]]) + 4, 78) for i in range(n)]   # 내용 길이에 맞춘 열 너비(너무 긴 열은 줄바꿈)
        font("", fs)
        pdf.set_fill_color(255, 255, 255)
        if len(b["rows"]) <= 12:                       # 짧은 표는 쪽이 바뀔 때 잘리지 않게
            need((len(b["rows"]) + 1) * 6.2 + 3)
        pdf.set_draw_color(*_rgb("#d9e4ee")); pdf.set_line_width(0.15)
        head_style = FontFace(emphasis="BOLD", color=_rgb(INK), fill_color=_rgb("#eef6fd"))
        with pdf.table(col_widths=tuple(widths), width=W, align="LEFT", line_height=3.6 if b.get("small") else 4.3, headings_style=head_style, borders_layout="HORIZONTAL_LINES",
                       text_align=tuple("RIGHT" if a == "r" else "LEFT" for a in al), padding=0.9, wrapmode="WORD", first_row_as_headings=True) as t:
            t.row([str(h) for h in b["head"]])
            for r in b["rows"]:
                mark = b.get("mark") is not None and r[b["mark"]]
                row = t.row(style=FontFace(emphasis="BOLD", fill_color=_rgb("#f6fbff")) if mark else None)
                for c in r:
                    row.cell(str(c))
        pdf.ln(1.5)

    def hbar(b):
        items = b["items"]
        vmax = max([it[1] for it in items] + ([b["ref"][0]] if b.get("ref") else []) + [1e-9])
        bw = 110
        need(len(items) * 8.2 + 8)
        y_top = pdf.get_y()
        for it in items:
            y = pdf.get_y()
            font("", 7.4, "#3b4a59"); pdf.set_xy(L, y); pdf.cell(60, 3.6, str(it[0]))
            w = max(0.8, bw * it[1] / vmax)
            pdf.set_fill_color(*_rgb(it[3] if len(it) > 3 else b.get("color", BLUE)))
            pdf.rect(L, y + 3.9, w, 3.0, style="F", round_corners=True, corner_radius=0.8)
            font("B", 7.4, INK); pdf.set_xy(L + w + 1.5, y + 3.4); pdf.cell(70, 4, str(it[2]))
            pdf.set_y(y + 8.2)
        if b.get("ref"):
            x = L + bw * b["ref"][0] / vmax
            pdf.set_draw_color(*_rgb("#98a3af")); pdf.set_dash_pattern(dash=1, gap=0.8); pdf.line(x, y_top, x, pdf.get_y()); pdf.set_dash_pattern()
            font("", 7, "#5d6b79"); pdf.set_xy(x + 1, pdf.get_y()); pdf.cell(60, 3.6, b["ref"][1]); pdf.ln(4.5)
        pdf.ln(1)

    def comment(txt, label="해석"):
        hh = height_of(txt, W - 20, 8.3, "", 4.4) + 5
        need(hh + 2)
        y = pdf.get_y()
        pdf.set_fill_color(*_rgb("#f3f6f9")); pdf.set_draw_color(*_rgb("#e1e8ef"))
        pdf.rect(L, y, W, hh, style="DF", round_corners=True, corner_radius=1.2)
        pdf.set_xy(L + 4, y + 2.5); font("B", 8.3, "#1f6fb5"); pdf.cell(11, 4.4, label)
        pdf.set_xy(L + 16, y + 2.5)
        font("", 8.3, "#1f2d3a")
        pdf.multi_cell(W - 20, 4.4, txt, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT, wrapmode="WORD")
        pdf.set_y(y + hh + 2)

    # ── 분석 개요, 주요 지표 (신용평가 보고서의 평가 개요·주요 재무지표 자리) ──
    h2("O", "분석 개요", "Overview", "제안 방식과 현재 방식")
    block_title(doc["overview"]["title"]); table(doc["overview"])
    h2("K", "주요 지표", "Key Indicators", "학습용 · 검증용 · 평가용")
    block_title(doc["highlight"]["title"]); table(doc["highlight"])

    # ── 분석 의견 + 분석 현황 (두 단) ──
    h2("S", "분석 의견", "Opinion")
    y_start = pdf.get_y()
    lw, rw, gap = 112, 68, 6
    pdf.set_xy(L, y_start)
    para(text["headline"], w=lw, x=L, size=10, style="B", color=INK, h=5.2)
    pdf.ln(1)
    for s_ in text["summary"]:
        y = pdf.get_y()
        pdf.set_fill_color(*_rgb(BLUE)); pdf.ellipse(L + 0.8, y + 1.6, 1.3, 1.3, style="F")
        para(s_, w=lw - 4, x=L + 4, size=8.3)
        pdf.ln(0.8)
    y_left = pdf.get_y()
    pdf.set_xy(L + lw + gap, y_start)
    font("B", 8, INK); pdf.cell(rw, 4.4, "분석 현황 (Snapshot)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_y(y_start + 5)
    kv_table(doc["snapshot"], x=L + lw + gap, w=rw)
    pdf.set_y(max(y_left, pdf.get_y()) + 2)

    # ── 주요 판단 근거, 결론이 달라지는 조건 ──
    h2("R", "주요 판단 근거", "Key Considerations")
    for i, (t_, x_) in enumerate(doc["reasons"]):
        need(height_of(x_, W - 8, 8.3) + 9)
        y = pdf.get_y()
        pdf.set_fill_color(*_rgb(INK)); pdf.rect(L, y + 0.2, 4.2, 4.2, style="F", round_corners=True, corner_radius=0.6)
        pdf.set_xy(L, y + 0.2); font("B", 7, "#ffffff"); pdf.cell(4.2, 4.2, str(i + 1), align="C")
        pdf.set_y(y); para(t_, w=W - 8, x=L + 7, size=8.6, style="B", color=INK)
        para(x_, w=W - 8, x=L + 7, size=8.3)
        pdf.ln(1.6)
    h2("C", "결론이 달라지는 조건", "What Could Change the Conclusion")
    for b in (doc["triggers"], doc["watch"]):
        need((len(b["rows"]) + 1) * 6.2 + 9); block_title(b["title"]); table(b)

    # ── 단계별 ──
    for s in doc["sections"]:
        b0 = s["blocks"][0]                                # 단계 제목만 쪽 끝에 남지 않게, 첫 블록이 들어갈 자리까지 확인
        need(16 + (min(len(b0["rows"]) + 1, 13) * 6.2 + 8 if b0["type"] in ("table", "kv") else len(b0["items"]) * 8.2 + 14 if b0["type"] == "hbar" else 14))
        h2(s["no"], s["title"], s["en"], s["step"])
        for b in s["blocks"]:
            if b.get("title"):
                rows_h = (len(b["rows"]) + 1) * 6.2 + 3 if b["type"] == "table" and len(b["rows"]) <= 12 else 8    # 제목만 쪽 끝에 남지 않게
                need(rows_h + 6); block_title(b["title"])
            if b["type"] == "kv":
                kv_table(b["rows"]); pdf.ln(2)
            elif b["type"] == "table":
                table(b)
            elif b["type"] == "hbar":
                hbar(b)
            elif b["type"] == "tags":
                para(" · ".join(b["items"]), size=7.8, color="#2a6fa8"); pdf.ln(1.5)
            else:
                para(b["text"], size=8.2, color="#3b4a59"); pdf.ln(1.5)
        comment(text["sections"].get(s["id"], ""))

    h2("A", "이번 달에 할 일", "Action")
    for i, a in enumerate(text["actions"]):
        need(height_of(a, W - 8, 8.3) + 3)
        y = pdf.get_y()
        pdf.set_fill_color(*_rgb(BLUE)); pdf.ellipse(L, y + 0.2, 4.2, 4.2, style="F")
        pdf.set_xy(L, y + 0.2); font("B", 7, "#ffffff"); pdf.cell(4.2, 4.2, str(i + 1), align="C")
        pdf.set_y(y); para(a, w=W - 8, x=L + 7, size=8.3)
        pdf.ln(1.2)

    def notes():
        need(40)
        pdf.ln(2)
        pdf.set_draw_color(*_rgb("#d9e4ee")); pdf.line(L, pdf.get_y(), L + W, pdf.get_y()); pdf.ln(2)
        para("유의사항", size=8, style="B", color=INK)
        for n_ in doc["notes"]:
            para("· " + n_, size=7.4, color="#5d6b79", h=3.9)
        pdf.ln(1)
        para("표와 그래프의 숫자는 모두 웹앱이 계산한 값입니다. 해석 문장은 이 숫자를 바탕으로 자동으로 작성했으며, 보고서에 있는 숫자만 쓰도록 확인했습니다. "
             "가정의 근거와 출처는 웹앱 7단계 '가정·한계·출처'에 있습니다.", size=7.4, color="#5d6b79", h=3.9)
        para("보고서의 순서는 국내 신용평가사 평가보고서의 구성(평가 개요, 주요 지표, 평가 의견, 주요 등급논리, 등급변동요인, 유의사항, 등급 정의)을 참고했습니다. "
             "순서만 참고했으며, 이 보고서는 신용등급이나 신용평가 의견이 아닙니다.", size=7.4, color="#5d6b79", h=3.9)

    notes()
    h2("D", "지표와 용어의 정의", "Definitions")
    for a_, b_ in doc["glossary"]:
        hh = max(height_of(b_, W - 44, 7.6, "", 4.0), 4.0)
        need(hh + 2)
        y = pdf.get_y()
        pdf.set_xy(L, y); font("B", 7.6, INK); pdf.cell(42, 4.0, a_)
        pdf.set_xy(L + 44, y); font("", 7.6, "#3b4a59"); pdf.multi_cell(W - 44, 4.0, b_, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT, wrapmode="WORD")
        pdf.set_y(y + hh + 1.2)
    if doc.get("appendix"):
        pdf.add_page()
        h2("B", "부록: 전체 표", "Appendix", "본문에 싣지 않은 단계별 표 전체")
        for b in doc["appendix"]:
            need(26); block_title(b["title"]); table(b)
    return bytes(pdf.output())

