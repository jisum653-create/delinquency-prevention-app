"""
연체 예방 우선관리 - 분석 보고서 (report.py)

1~7단계에서 계산한 결과를 한 장의 보고서로 묶는다.
 ① build(): 단계별 결과를 모아 보고서 내용(표·그래프·숫자)을 만든다.
 ② rule_text(): 숫자를 읽어 주는 기본 해석 문장을 만든다(인터넷 연결이 없어도 항상 작동).
 ③ gemini_text(): Gemini에 '집계한 숫자만' 보내 쉬운 해석을 받아 온다(키가 있을 때만).
    고객 한 명 한 명의 정보는 보내지 않는다. 받아 온 문장에 보고서에 없는 숫자가 있으면 그 문장은 뺀다.
 ④ to_html(), to_pdf(): 같은 내용을 HTML과 PDF 파일로 만든다.

보고서 구성은 기업 분석 보고서에서 흔히 쓰는 순서를 따랐다: 머리띠(대상·꼬리표·작성일) → 핵심 지표 →
핵심 요약과 현황표 → 단계별 표·그래프와 해석 → 유의사항. 화면(app.py)과 분석(engine.py)은 건드리지 않는다.
"""
import html as _html
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import engine as core

BLUE, ORANGE, AQUA, GRAY, INK = "#5aaae8", "#f29b6c", "#4fc4a8", "#c5cbd3", "#16324a"
KST = timezone(timedelta(hours=9))
GEMINI_MODEL = "gemini-3.8-flash"          # 기본 모델. 비밀 값 GEMINI_MODEL로 바꿀 수 있고, 없는 모델이면 쓸 수 있는 모델을 찾아 다시 시도함
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
BANNED = ["조기경보", "조기 경보", "부도", "전화", "가설"]     # 이 서비스에서 쓰지 않는 표현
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
    return dict(fine=fine, avg_fn=avg_fn, fp_cost=fp_cost, ratio=(avg_fn / fp_cost if fp_cost > 0 else float("inf")),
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
    psi = core.psi_table(R["F_tr"], S, [f for f in R["features"] if f not in core.NOMINAL])
    worst = psi.iloc[0]
    verdict = "안정" if worst["PSI"] < 0.10 else "주의" if worst["PSI"] < 0.25 else "재학습 권장"
    return dict(n=len(S), lack=len(lack), filled=int((S["_filled"] > 0).sum()), K=K, sms=int(sms.sum()), call=int(call.sum()),
                sms_ok=int((sms & (S["PAY_0_RAW"].to_numpy() <= 0)).sum()), saving=ex_new["기대 절감액"], cost=ex_new["연락 비용"],
                cur_saving=ex_cur["기대 절감액"], rows=rows, verdict=verdict, worst=str(worst["변수"]), worst_psi=float(worst["PSI"]))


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
             te_acc=float(te_row["정확도"]), cut=D["cut"], S=S, up=up, up_txt=up_txt, month=month, month_name=month_name, m=m, corr=corr, coef=coef)

    sec = []
    # ── 01 데이터 ──
    sp_rows = [[nm, role, num(len(yy)), num(yy.sum()), pct(yy.mean())] for nm, role, yy in
               [("학습용(Train)", "모형 학습, 탐색, 전처리 값 계산", T["y_tr"]), ("검증용(Valid)", "모형·설정·cut-off 선택", T["y_va"]), ("평가용(Test)", "마지막에 한 번만 확인", T["y_te"])]]
    sec.append(dict(id="data", no="01", title="데이터 현황", en="Data", step="1단계 시작·데이터 올리기", blocks=[
        dict(type="kv", title="올린 데이터", rows=[("파일", data_name), ("분석한 고객", f"{num(n_used)}명"), ("다음 달 연체 고객", f"{num(n_pos)}명 ({pct(rate)})"),
                                                ("비어 있던 칸", f"{num(n_blank)}칸 (값을 채운 고객 {num(filled)}명)"), ("정보 부족으로 분리한 고객", f"{num(len(T['lack']))}명"),
                                                ("정답 열", str(T["target"]))]),
        dict(type="table", title=f"데이터 분할 (학습 : 검증 : 평가 = {split_txt}, 층화 추출)", head=["세트", "역할", "고객 수", "연체 고객", "연체율"], rows=sp_rows, align="llrrr")]))

    # ── 02 탐색 ──
    seg_rows = [[r["고객군"], num(r["고객 수"]), pct(r["연체율"]), f"{r['지금 정상인 고객 평균 대비']:,.2f}배"] for _, r in seg.iterrows()]
    sec.append(dict(id="explore", no="02", title="데이터 탐색", en="Exploration", step="2단계 데이터 탐색 (학습용만 사용)", blocks=[
        dict(type="hbar", title="최근 달 연체 개월별 다음 달 연체율", unit="%", color=BLUE,
             items=[(f"{r['구간']}개월" if str(r["구간"]).replace(",", "").isdigit() else f"{r['구간']}", float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명") for _, r in pay0.iterrows()],
             ref=(base * 100, f"학습용 평균 {pct(base)}")),
        dict(type="table", title=f"주목할 고객군: 지금은 연체가 아닌데 연체율이 높은 집단 (지금 정상인 고객 평균 {pct(seg.attrs['ok_rate'])})",
             head=["고객군", "고객 수", "연체율", "평균 대비"], rows=seg_rows or [["뚜렷한 고객군이 보이지 않음", "-", "-", "-"]], align="lrrr")]))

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
    sec.append(dict(id="prep", no="03", title="전처리, 변수, 가정", en="Preparation", step="3단계 전처리·변수·가정", blocks=[
        dict(type="table", title="전처리 요약 (대체값·평균·표준편차는 학습용에서만 계산)", head=["항목", "처리", "결과"], rows=prep_rows, align="lll", wide=True),
        dict(type="table", title="비용·효과 가정", head=["가정", "값"], rows=cost_rows, align="lr"),
        dict(type="tags", title=f"모형에 넣은 변수 {num(len(setup['features']))}개", items=[core.kor(c) for c in setup["features"]])]))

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
    sec.append(dict(id="model", no="04", title="모형 학습과 비교", en="Model", step="4단계 모형 학습·비교 (선택은 검증용으로만)", blocks=[
        dict(type="table", title=f"세 모형 비교 (예상 절감액 단위: {unit})", head=["모형", "선택 설정", "검증용 AUC", "평가용 AUC", "검증용 예상 절감액", "선택"], rows=model_rows, align="llrrrl", wide=True, mark=5),
        dict(type="table", title=f"Performance Highlight · 최종 모형 {chosen_name} (cut-off " + " / ".join(cuts) + ")", head=hl_head, rows=hl_rows, align="l" + "r" * (len(hl_head) - 1), wide=True),
        dict(type="table", title="로지스틱 회귀에서 영향이 큰 변수 5개 (표준화 계수)", head=["변수", "방향", "계수"], rows=coef_rows, align="llr")]))

    # ── 05 전략 ──
    strat_rows = [[nm, num(r["문자 인원"]), num(r["개별 안내 인원"]), num(r["개별 안내 중 실제 연체"]), money(r["막은 손실"]), money(r["연락 비용"]), money(r["예상 절감액"])]
                  for nm, r in [("현재 방식", cur), ("제안 방식", new)]]
    sens_rows = [[nm, money(a), money(b), money(d)] for nm, a, b, d in S["sens"]]
    sec.append(dict(id="strategy", no="05", title="cut-off와 전략 비교", en="Strategy", step="5단계 cut-off·전략 비교 (평가용)", blocks=[
        dict(type="kv", title="두 가지 실수의 비용 (검증용)", rows=[("놓친 연체 1명의 평균 손해", m(S["avg_fn"])), ("헛된 안내 1명의 손해", m(S["fp_cost"])),
                                                            ("두 실수의 비용 차이", f"{S['ratio']:,.2f}배" if np.isfinite(S["ratio"]) else "-"), ("비용이 가장 낮은 cut-off", f"{S['cut']:.2f}"),
                                                            ("아무 연락도 안 할 때 예상 손실", m(S["base_loss"]))]),
        dict(type="hbar", title=f"예상 절감액 비교 (평가용 {num(S['n_te'])}명, 개별 안내 {num(S['K'])}명 한도)", unit=unit, color=BLUE,
             items=[("현재 방식", max(cur["예상 절감액"], 0), m(cur["예상 절감액"]), GRAY), ("제안 방식", max(new["예상 절감액"], 0), m(new["예상 절감액"]), BLUE)]),
        dict(type="table", title=f"현재 방식과 제안 방식 (금액 단위: {unit})", head=["방식", "문자 인원", "개별 안내 인원", "안내 중 실제 연체", "막은 손실", "연락 비용", "예상 절감액"], rows=strat_rows, align="lrrrrrr", wide=True),
        dict(type="table", title=f"가정을 바꾸면 (예상 절감액, 단위: {unit})", head=["가정", "현재 방식", "제안 방식", "차이"], rows=sens_rows, align="lrrr", wide=True)]))

    # ── 06 이번 달 명단 ──
    if month:
        top_rows = [[num(r["rank"]), str(r["id"]), r["stage"], pct(r["p"]), money(r["bill"]), money(r["gain"]), r["why"]] for r in month["rows"]]
        sec.append(dict(id="month", no="06", title="이번 달 관리 명단", en="Action List", step=f"6단계 이번 달 관리 명단 · {month_name}", blocks=[
            dict(type="kv", title="이번 달 연락 계획", rows=[("확률을 계산한 고객", f"{num(month['n'])}명 (정보 부족 {num(month['lack'])}명 제외)"), ("문자·앱 알림 대상", f"{num(month['sms'])}명 (그중 지금 연체가 아닌 고객 {num(month['sms_ok'])}명)"),
                                                       ("담당자 개별 안내 대상", f"{num(month['call'])}명 (한도 {num(month['K'])}명)"), ("기대 절감액", m(month["saving"])),
                                                       ("현재 방식의 기대 절감액", m(month["cur_saving"])), ("분포 변화 판정", f"{month['verdict']} ({month['worst']} PSI {month['worst_psi']:.2f})")]),
            dict(type="table", title=f"개별 안내 기대 절감액이 큰 고객 {num(len(top_rows))}명 (금액 단위: {unit})", head=["순위", "고객번호", "연락 단계", "연체 확률", "최근 청구액", "기대 절감액", "주요 사유"], rows=top_rows, align="rllrrrl", wide=True)]))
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
    return dict(title="연체 예방 우선관리", sub="분석 보고서", data_name=data_name, author=author, made_at=datetime.now(KST).strftime("%Y.%m.%d %H:%M"),
                tags=tags, kpis=kpis, snapshot=snapshot, sections=sec, notes=notes, v=v)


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
                   f"연체 개월이 길수록 연체율이 높아집니다. {seg_txt} 이런 고객이 연체 전에 먼저 연락해야 하는 대상입니다.",
        "prep": (f"빈칸은 학습용에서 구한 값으로 채웠고(고객 {num(v['filled'])}명), 정보가 너무 적은 고객 {num(v['n_lack'])}명은 따로 분리했습니다. " if (v["filled"] or v["n_lack"])
                 else "이 데이터에는 빈칸이 없어 채운 값이 없습니다. ") +
                f"상환상태는 연체 개월 수로 바꿔 넣었고, 변수는 {num(v['n_feat'])}개를 썼습니다" + (" (추천 14개 그대로)." if v["is_rec"] else " (추천과 다르게 직접 고름).")
                + " 평균과 표준편차 같은 값은 학습용에서만 계산해 검증용과 평가용을 미리 보지 않았습니다.",
        "model": f"로지스틱 회귀, 의사결정나무, 신경망을 같은 조건에서 학습했습니다. 선택 이유는 '{v['why']}'입니다. "
                 f"평가용에서 cut-off 0.50일 때 연체 고객 중 찾아낸 비율(민감도)은 {v['te_recall']:.2f}, 정확도는 {v['te_acc']:.2f}입니다. cut-off를 낮추면 더 많은 연체 고객을 찾습니다.",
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
    return dict(headline=headline, summary=summary, sections=sections, actions=actions, by="기본 해석 (규칙으로 만든 문장)", ai=False)


# ══════════════════════════════════════════════════════════════
# 3. Gemini 해석: 집계한 숫자만 보내고, 돌아온 문장의 숫자를 확인한다
# ══════════════════════════════════════════════════════════════
def ai_facts(doc: dict) -> dict:
    """Gemini에 보내는 내용. 표의 숫자(집계값)와 설정뿐이며 고객 한 명 한 명의 정보는 넣지 않는다."""
    out = {"핵심 지표": {k: f"{a} / {b}" for k, a, b in doc["kpis"]}, "현황": dict(doc["snapshot"]), "단계별 결과": {}}
    for s in doc["sections"]:
        blocks = {}
        for b in s["blocks"]:
            if s["id"] == "month" and b["type"] == "table":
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
    out["유의사항"] = doc["notes"]
    return out


def make_prompt(doc: dict) -> str:
    return (
        "당신은 저축은행 여신 사후관리 담당자에게 분석 결과를 쉽게 풀어 주는 분석가입니다.\n"
        "아래 [분석 결과]는 '연체 예방 우선관리' 웹앱이 계산한 숫자입니다. 통계를 모르는 담당자가 읽고 바로 이해할 수 있게 해석해 주세요.\n\n"
        "[반드시 지킬 규칙]\n"
        "1. 숫자는 [분석 결과]에 있는 것만, 표기 그대로 씁니다. 반올림하거나 새로 계산한 숫자, 어림한 숫자를 쓰지 않습니다.\n"
        "2. 쉬운 우리말, '~합니다' 문체로 씁니다. 전문 용어는 처음 나올 때 괄호로 짧게 풀이합니다.\n"
        "3. 이 서비스는 연락 수단을 '문자'와 '개별 안내'라고 부릅니다. '조기경보', '부도', '전화', '가설'이라는 말은 쓰지 않습니다.\n"
        "4. 예상 절감액은 가정에 따른 예상값이라는 점을 흐리지 않습니다. 원인이라고 단정하지 않습니다.\n"
        "5. 이모지, 마크다운 기호(*, #)를 쓰지 않습니다.\n"
        "6. 아래 JSON 형식으로만 답합니다. 다른 글은 붙이지 않습니다.\n\n"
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


def call_gemini(prompt: str, key: str, model: str = GEMINI_MODEL, timeout: int = 60, base: str = GEMINI_URL) -> tuple[str, str]:
    """Gemini에 물어보고 (답 글, 실제로 쓴 모델 이름)을 돌려준다. 실패하면 GeminiError(사용자에게 보여 줄 이유)."""
    contents = [{"role": "user", "parts": [{"text": prompt}]}]
    bodies = [{"contents": contents, "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}, {"contents": contents}]
    tried_models = [model]
    for _ in range(2):                                   # 모델이 없으면 쓸 수 있는 모델을 찾아 한 번 더
        for i, body in enumerate(bodies):
            try:
                res = _post(f"{base}/models/{tried_models[-1]}:generateContent", key, body, timeout)
                parts = (res.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                if not text.strip():
                    raise GeminiError("Gemini가 빈 답을 돌려주었습니다.")
                return text, tried_models[-1]
            except urllib.error.HTTPError as e:
                code, msg = _err(e)
                if "API key" in msg or code in (401, 403):
                    raise GeminiError("Gemini 키가 맞지 않거나 사용 권한이 없습니다. 키를 다시 확인해 주세요.")
                if code == 429:
                    raise GeminiError("Gemini 사용 한도를 넘었습니다. 잠시 뒤 다시 시도해 주세요.")
                if code == 404:
                    break                                # 모델 이름이 없음 → 아래에서 다른 모델을 찾음
                if code == 400 and i == 0:
                    continue                             # 설정 항목을 받지 않는 경우 → 기본 요청으로 다시
                raise GeminiError(f"Gemini 요청이 실패했습니다 (오류 {code}).")
            except GeminiError:
                raise
            except Exception as e:
                raise GeminiError(f"Gemini에 연결하지 못했습니다 ({type(e).__name__}).")
        else:
            raise GeminiError("Gemini 요청이 실패했습니다.")
        try:                                             # 쓸 수 있는 모델 목록에서 가벼운(flash) 최신 모델을 고름
            names = [mm["name"].split("/")[-1] for mm in _post(f"{base}/models?pageSize=200", key, None, timeout).get("models", [])
                     if "generateContent" in mm.get("supportedGenerationMethods", [])]
        except Exception:
            names = []
        skip = ("image", "tts", "audio", "live", "embedding", "vision", "lite", "exp", "thinking", "robotics", "computer")
        cand = sorted([n for n in names if n.startswith("gemini") and "flash" in n and not any(s in n for s in skip) and n not in tried_models], reverse=True)
        if not cand:
            raise GeminiError(f"Gemini 모델 '{tried_models[-1]}'을(를) 쓸 수 없습니다. 비밀 값 GEMINI_MODEL에 쓸 수 있는 모델 이름을 넣어 주세요.")
        tried_models.append(cand[0])
    raise GeminiError("Gemini 모델을 찾지 못했습니다.")


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text)}


def _clean_sentence_list(text: str, allowed: set[str]) -> tuple[str, int]:
    """문장 단위로 확인: 보고서에 없는 숫자나 쓰지 않는 표현이 있으면 그 문장을 뺀다. (남은 글, 뺀 문장 수)"""
    text = _EMOJI.sub("", str(text)).replace("**", "").replace("#", "").strip()
    kept, dropped = [], 0
    for sent in re.split(r"(?<=[.!?。])\s+|\n+", text):
        sent = sent.strip()
        if not sent:
            continue
        nums = {n for n in _numbers(sent) if not (n.isdigit() and int(n) <= 12)}      # 1~12 같은 작은 수(단계, 개월, 가지 수)는 허용
        if (nums - allowed) or any(b in sent for b in BANNED):
            dropped += 1
            continue
        kept.append(sent)
    return " ".join(kept), dropped


def parse_ai(raw: str, doc: dict, fallback: dict) -> tuple[dict, int]:
    """Gemini 답(JSON)을 읽고 확인한 뒤, 빠진 부분은 기본 해석으로 채운다. 반환: (해석, 뺀 문장 수)"""
    s = raw.strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        raise GeminiError("Gemini 답을 읽을 수 없습니다(형식이 다름).")
    try:
        ai = json.loads(s[a:b + 1])
    except Exception:
        raise GeminiError("Gemini 답을 읽을 수 없습니다(형식이 다름).")
    allowed = _numbers(json.dumps(ai_facts(doc), ensure_ascii=False))
    dropped = 0
    out = dict(fallback)

    def take(val):
        nonlocal dropped
        t, d = _clean_sentence_list(val, allowed)
        dropped += d
        return t

    h = take(ai.get("headline", ""))
    out["headline"] = h or fallback["headline"]
    summ = [t for t in (take(x) for x in (ai.get("summary") or []) if isinstance(x, str)) if t]
    out["summary"] = summ[:5] if len(summ) >= 2 else fallback["summary"]
    secs = dict(fallback["sections"])
    for k in SECTION_IDS:
        t = take((ai.get("sections") or {}).get(k, ""))
        if t:
            secs[k] = t
    out["sections"] = secs
    acts = [t for t in (take(x) for x in (ai.get("actions") or []) if isinstance(x, str)) if t]
    out["actions"] = acts[:4] if len(acts) >= 2 else fallback["actions"]
    return out, dropped


def gemini_text(doc: dict, key: str, model: str = GEMINI_MODEL, base: str = GEMINI_URL) -> tuple[dict, str]:
    """Gemini 해석을 만든다. 반환: (해석, 상태 설명). 실패하면 GeminiError."""
    fallback = rule_text(doc)
    raw, used = call_gemini(make_prompt(doc), key, model or GEMINI_MODEL, base=base)
    text, dropped = parse_ai(raw, doc, fallback)
    text["by"], text["ai"] = f"AI 해석 · Gemini ({used})", True
    note = f"Gemini({used})가 해석을 작성했습니다."
    if dropped:
        note += f" 보고서에 없는 숫자나 쓰지 않는 표현이 들어간 문장 {dropped}개는 빼고, 빈 곳은 기본 해석으로 채웠습니다."
    return text, note


# ══════════════════════════════════════════════════════════════
# 4. HTML 보고서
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
.by{display:inline-block;margin-bottom:6px;padding:2px 9px;border-radius:999px;font-size:10.5px;font-weight:700;background:#16324a;color:#fff}
.by.rule{background:#7b8794}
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
@media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.two,.grid,.act{grid-template-columns:1fr}.top{flex-direction:column}.meta{text-align:left}}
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
        out.append(f"<rect x='0' y='{y + 15}' width='{w:.1f}' height='12' rx='3' fill='{color}'/>")
        out.append(f"<text x='{w + 6:.1f}' y='{y + 25}' font-size='11' font-weight='700' fill='#16324a'>{esc(it[2])}</text>")
    if b.get("ref"):
        x = bar_w * b["ref"][0] / vmax
        out.append(f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{row * len(items)}' stroke='#98a3af' stroke-dasharray='4 3'/>")
        out.append(f"<text x='{x + 4:.1f}' y='{row * len(items) + 14}' font-size='10.5' fill='#5d6b79'>{esc(b['ref'][1])}</text>")
    out.append("</svg>")
    return "".join(out)


def _html_block(b: dict) -> str:
    cls = " class='wide'" if b.get("wide") or b["type"] in ("tags", "note") else ""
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
    by_cls = "by" if text.get("ai") else "by rule"
    kpis = "".join(f"<div class='kpi{' main' if i == 0 else ''}'><div class='l'>{esc(a)}</div><div class='v'>{esc(b)}</div><div class='s'>{esc(c)}</div></div>" for i, (a, b, c) in enumerate(doc["kpis"]))
    snap = "<table class='kv'>" + "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in doc["snapshot"]) + "</table>"
    secs = ""
    for s in doc["sections"]:
        blocks = "".join(_html_block(b) for b in s["blocks"])
        secs += (f"<section><h2><span class='no'>{esc(s['no'])}</span>{esc(s['title'])}<span class='en'>{esc(s['en'])}</span><span class='step'>{esc(s['step'])}</span></h2>"
                 f"<div class='grid'>{blocks}</div><div class='cmt'><b>해석</b>{esc(text['sections'].get(s['id'], ''))}</div></section>")
    acts = "".join(f"<div><i>{i + 1}</i>{esc(a)}</div>" for i, a in enumerate(text["actions"]))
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
<div class="two">
<section><h2><span class='no'>S</span>핵심 요약<span class='en'>Analysis Summary</span></h2>
<div class="sum"><span class="{by_cls}">{esc(text['by'])}</span><p class="hl">{esc(text['headline'])}</p><ul>{''.join(f'<li>{esc(x)}</li>' for x in text['summary'])}</ul></div></section>
<section><h2><span class='no'>i</span>분석 현황<span class='en'>Snapshot</span></h2>{snap}</section>
</div>
{secs}
<section><h2><span class='no'>A</span>이번 달에 할 일<span class='en'>Action</span></h2><div class="act">{acts}</div></section>
</div>
<div class="foot"><b>유의사항</b><ul>{''.join(f'<li>{esc(n)}</li>' for n in doc['notes'])}</ul>
<p style="margin:8px 0 0">해석 문장: {esc(text['by'])}. 표와 그래프의 숫자는 모두 웹앱이 계산한 값이며, 해석 문장에는 이 보고서에 있는 숫자만 쓰도록 확인했습니다.
가정의 근거와 출처는 웹앱 7단계 '가정·한계·출처'에 있습니다.</p></div>
</div></body></html>"""


# ══════════════════════════════════════════════════════════════
# 5. PDF 보고서 (fpdf2 + 나눔고딕. 둘 중 하나라도 없으면 pdf_ready()가 False → 화면에서 HTML만 제공)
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
        font("B", 7.6)
        widths = [min(max([pdf.get_string_width(str(b["head"][i]))] + [pdf.get_string_width(str(r[i])) for r in b["rows"]]) + 4, 78) for i in range(n)]   # 내용 길이에 맞춘 열 너비(너무 긴 열은 줄바꿈)
        font("", 7.6)
        pdf.set_fill_color(255, 255, 255)
        if len(b["rows"]) <= 12:                       # 짧은 표는 쪽이 바뀔 때 잘리지 않게
            need((len(b["rows"]) + 1) * 6.2 + 3)
        pdf.set_draw_color(*_rgb("#d9e4ee")); pdf.set_line_width(0.15)
        head_style = FontFace(emphasis="BOLD", color=_rgb(INK), fill_color=_rgb("#eef6fd"))
        with pdf.table(col_widths=tuple(widths), width=W, align="LEFT", line_height=4.3, headings_style=head_style, borders_layout="HORIZONTAL_LINES",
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

    # ── 핵심 요약 + 분석 현황 (두 단) ──
    h2("S", "핵심 요약", "Analysis Summary")
    y_start = pdf.get_y()
    lw, rw, gap = 112, 68, 6
    pdf.set_xy(L, y_start)
    font("B", 6.8, "#ffffff"); pdf.set_fill_color(*_rgb(INK if text.get("ai") else "#7b8794"))
    pdf.cell(pdf.get_string_width(text["by"]) + 5, 4.6, text["by"], fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1.5)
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

    # ── 단계별 ──
    for s in doc["sections"]:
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

    need(40)
    pdf.ln(2)
    pdf.set_draw_color(*_rgb("#d9e4ee")); pdf.line(L, pdf.get_y(), L + W, pdf.get_y()); pdf.ln(2)
    para("유의사항", size=8, style="B", color=INK)
    for n_ in doc["notes"]:
        para("· " + n_, size=7.4, color="#5d6b79", h=3.9)
    pdf.ln(1)
    para(f"해석 문장: {text['by']}. 표와 그래프의 숫자는 모두 웹앱이 계산한 값이며, 해석 문장에는 이 보고서에 있는 숫자만 쓰도록 확인했습니다. "
         "가정의 근거와 출처는 웹앱 7단계 '가정·한계·출처'에 있습니다.", size=7.4, color="#5d6b79", h=3.9)
    return bytes(pdf.output())
