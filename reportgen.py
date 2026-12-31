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
from sklearn.metrics import roc_auc_score, roc_curve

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

# 보고서 본문에 넣을 수 있는 항목: 단계 → [(키, 화면에 보일 이름, 기본 보고서에 들어가는지)]. 단계 화면의 체크 표시가 이 목록으로 만들어진다
ITEMS = {
    "data": [("d_info", "올린 데이터 요약", True), ("d_cols", "열 설명 표", True), ("d_split", "데이터 분할 표", True),
             ("d_cls", "정상·연체 고객 수 그래프", True), ("d_rate", "세트별 연체율 그래프", True), ("d_desc", "주요 금액 열의 수치 요약 표", False)],
    "explore": [("e_pay0", "최근 달 연체 개월별 연체율 그래프", True), ("e_corr", "연체와 관련이 큰 변수 그래프 (상관계수)", True),
                ("e_cont", "관련이 큰 연속형 변수의 구간별 연체율 그래프", True), ("e_segbar", "주목할 고객군 연체율 그래프", True),
                ("e_now", "지금 연체 여부별 연체율 표", True), ("e_seg", "주목할 고객군 표", True), ("e_vars", "변수 목록과 자료형 표", False),
                ("e_pick", "'연체율로 보기'에서 고른 변수의 연체율 그래프", False), ("e_draw", "'그래프 직접 그리기'에서 그린 그래프", False)],
    "prep": [("p_sum", "전처리 요약 표", True), ("p_vif", "변수끼리 겹치는 정도(VIF) 그래프", True), ("p_comp", "변수 구성 그래프", True),
             ("p_cost", "비용·효과 가정 표", True), ("p_types", "변수 유형별 목록 표", True), ("p_na", "결측치를 채우는 방법 표", False), ("p_out", "이상치 점검 표", False)],
    "model": [("m_cmp", "세 모형 비교 표", True), ("m_roc", "세 모형 ROC 곡선", True), ("m_bars", "세 모형 평가용 성과 그래프", True),
              ("m_save", "세 모형 검증용 예상 절감액 그래프", True), ("m_coef", "로지스틱 회귀 계수 그래프", True), ("m_perf", "세 모형의 학습용·평가용 성과 표", True),
              ("m_hl", "최종 모형의 학습·검증·평가 성과 표", True), ("m_cm", "혼동행렬 그림", True),
              ("m_depth", "의사결정나무 깊이별 AUC 그래프", False), ("m_tried", "설정별 검증용 성능 표 (전체)", False)],
    "strategy": [("s_cost", "두 가지 실수의 비용", True), ("s_save", "현재 방식과 제안 방식의 예상 절감액 그래프", True), ("s_costline", "cut-off별 총 예상 비용 곡선", True),
                 ("s_metric", "cut-off별 성과 지표 곡선", True), ("s_cut", "cut-off별 지표와 비용 표", True), ("s_cmp", "현재 방식과 제안 방식 표", True),
                 ("s_capbar", "개별 안내 가능 인원별 예상 절감액 그래프", True), ("s_sens", "가정을 바꿀 때의 차이 그래프", True), ("s_cap", "개별 안내 가능 인원별 예상 절감액 표", True),
                 ("s_stage", "예상 절감액의 구성 그래프 (문자 단계와 개별 안내 추가분)", False), ("s_roc", "최종 모형 ROC 곡선과 cut-off 위치 그래프", False)],
    "month": [("o_plan", "이번 달 연락 계획", True), ("o_stage", "연락 단계별 인원 그래프", True), ("o_hist", "연체 확률 분포 그래프", True),
              ("o_psi", "분포 변화(PSI) 그래프", True), ("o_top", "개별 안내 상위 고객 표", True), ("o_psitab", "분포 변화(PSI) 전체 표", False)],
}

# 단계별 '읽는 법': (이 항목 중 하나라도 보고서에 있으면 넣는 문장). None이면 항상 넣음
READS = {
    "data": [(("d_cols",), "열 설명 표는 올린 파일의 열이 각각 무엇을 뜻하는지 정리한 것입니다."),
             (("d_cls",), "고객 수 막대는 정상 납부 고객과 연체 고객의 수입니다. 연체 고객의 비중이 작으면 정확도만으로는 모형을 판단하기 어렵습니다."),
             (("d_rate", "d_split"), "세 세트의 연체율이 전체 연체율과 비슷하면 층화 추출로 고르게 나뉜 것입니다."),
             (None, "학습용으로 모형을 만들고, 검증용으로 모형과 기준을 고르고, 평가용은 마지막에 한 번만 확인합니다.")],
    "explore": [(("e_pay0", "e_cont", "e_segbar", "e_pick"), "막대가 점선(평균)보다 길면 평균보다 연체율이 높은 집단입니다."),
                (("e_corr",), "상관계수는 -1에서 1 사이의 값이고, 0에서 멀수록 다음 달 연체와 관련이 큽니다. +는 값이 클수록 연체율이 높고, -는 값이 클수록 연체율이 낮다는 뜻입니다."),
                (("e_segbar", "e_seg"), "주목할 고객군은 지금은 연체가 아니어서 현재 방식에서는 빠지는 고객입니다."),
                (("e_draw",), "직접 그린 그래프는 2단계에서 고른 그래프 종류와 변수 그대로 그렸습니다."),
                (None, "관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다. 탐색은 학습용 데이터로만 했습니다.")],
    "prep": [(("p_vif",), "VIF는 한 변수가 다른 변수들과 얼마나 겹치는지 나타냅니다. 막대가 점선(10)을 넘으면 같은 정보를 담은 변수가 함께 들어간 것이어서 로지스틱 회귀의 계수를 해석하기 어렵습니다."),
             (("p_comp", "p_types"), "원본 변수는 올린 파일에 있던 열이고, 파생 변수는 그 열로 계산해 만든 열입니다."),
             (("p_out",), "이상치 점검 표의 '경계 밖 고객'은 다른 고객보다 값이 크게 떨어져 있는 고객입니다. 틀린 값이라는 뜻은 아닙니다."),
             (("p_cost",), "비용·효과 가정은 예상 절감액 계산에 그대로 쓰이므로, 값을 바꾸면 5단계의 금액이 달라집니다."),
             (None, "빈칸을 채우는 값과 평균, 표준편차는 학습용에서만 계산했습니다.")],
    "model": [(("m_roc",), "ROC 곡선은 왼쪽 위에 가까울수록 연체 고객과 정상 고객을 잘 가려낸다는 뜻이고, 점선은 무작위로 고른 경우입니다. AUC는 이 곡선 아래의 넓이입니다."),
              (("m_bars", "m_perf", "m_hl"), "성과 그래프와 표에서 학습용과 평가용의 값이 비슷하면 모형이 학습용에만 맞춰진 것이 아닙니다."),
              (("m_coef",), "계수 막대에서 +는 값이 클수록 연체 확률이 올라가는 변수이고, -는 내려가는 변수입니다."),
              (("m_cm",), "혼동행렬에서 놓친 연체(FN)는 연체할 고객을 정상으로 본 경우이고, 헛된 안내(FP)는 정상 고객을 연체할 고객으로 본 경우입니다. cut-off를 낮추면 놓친 연체는 줄고 헛된 안내는 늘어납니다."),
              (("m_depth",), "깊이별 AUC 그래프에서 학습용과 검증용의 간격이 벌어지면 모형이 학습용에만 맞춰지고 있다는 뜻입니다."),
              (None, "모형과 설정은 검증용으로만 골랐고, 평가용은 마지막에 한 번만 확인했습니다.")],
    "strategy": [(("s_cost", "s_costline", "s_cut"), "총 예상 비용은 놓친 연체의 손해와 헛된 안내의 비용을 더한 값입니다. 이 값이 가장 낮은 곳이 비용이 가장 낮은 cut-off이고, 검증용에서 골랐습니다."),
                 (("s_metric",), "지표 곡선은 cut-off를 올릴수록 재현율이 내려가고 특이도가 올라가는 모습을 보여 줍니다."),
                 (("s_capbar", "s_sens", "s_cap"), "인원별 그래프와 가정별 그래프는 개별 안내를 맡을 수 있는 인원과 가정이 달라질 때 예상 절감액이 어떻게 달라지는지 보여 줍니다."),
                 (("s_stage",), "예상 절감액의 구성 그래프는 문자만 보냈을 때의 금액과, 개별 안내를 더해 늘어난 금액을 나눠 보여 줍니다."),
                 (("s_roc",), "ROC 곡선 위의 점은 그 cut-off에서의 민감도와 1 - 특이도입니다."),
                 (None, "제안 방식은 cut-off가 아니라 고객별 기대 절감액이 큰 순서로 대상을 정합니다. 모든 금액은 가정에 따른 예상값입니다.")],
    "month": [(("o_stage",), "연락 단계 막대는 이번 달 고객을 개별 안내, 문자만, 연락 없음으로 나눈 인원입니다."),
              (("o_hist",), "확률 분포는 고객이 어느 연체 확률 구간에 몰려 있는지 보여 줍니다."),
              (("o_psi", "o_psitab", "o_plan"), "PSI는 이번 달 고객의 분포가 학습 때와 얼마나 달라졌는지 나타내며, 0.10 미만이면 안정, 0.10 이상이면 주의, 0.25 이상이면 최근 데이터로 다시 학습하는 것을 권합니다."),
              (None, "기대 절감액은 연체 확률과 청구액, 비용·효과 가정으로 계산한 예상값이며, 주요 사유는 원인이 아니라 신호입니다.")],
}


def default_picks() -> dict:
    return {k: d for items in ITEMS.values() for k, _, d in items}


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
# 0. 그래프 도구: 선·막대·글자를 '그림 조각' 목록으로 만든다. HTML(SVG)과 PDF가 같은 조각을 그리므로 두 파일의 그래프가 같다
#    조각: ("line", x1, y1, x2, y2, 색, 굵기, 점선) · ("poly", 점들, 색, 굵기) · ("bar", x, y, w, h, 색, 설명) · ("rect", x, y, w, h, 색, 설명)
#          ("dot", x, y, r, 색) · ("pt", x, y, r, 색) · ("text", x, y, 글, 크기, 색, 정렬(start·middle·end), 굵게)
#          ("hit", x, y, 설명): HTML에서 마우스를 올리면 값이 보이는 자리(PDF에서는 그리지 않음)
# ══════════════════════════════════════════════════════════════
GRID, AXIS, TXT = "#e6edf4", "#98a3af", "#3b4a59"


def _tw(s, fs: float) -> float:
    """글자 너비 어림값(px). 한글은 글자 크기만큼, 영문·숫자는 그 절반쯤"""
    return sum(fs if ord(ch) > 0x2E80 else fs * 0.56 for ch in str(s))


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = (lo if np.isfinite(lo) else 0.0) + 1.0
        lo = hi - 1.0
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw * 0.999)
    out, v = [], np.ceil(lo / step - 1e-9) * step
    while v <= hi + step * 1e-6:
        out.append(round(float(v), 10) + 0.0); v += step          # + 0.0: -0.0을 0.0으로
    return out


def short_num(v: float) -> str:
    """축 눈금용 짧은 숫자: 1,230,000 → 123만, 250,000,000 → 2.5억"""
    a = abs(v)
    if a >= 1e8:
        return f"{v / 1e8:,.1f}".rstrip("0").rstrip(".") + "억"
    if a >= 1e4:
        return f"{v / 1e4:,.1f}".rstrip("0").rstrip(".") + "만"
    return "0" if a < 1e-12 else f"{v:,.2f}".rstrip("0").rstrip(".") if a < 100 else f"{v:,.0f}"


def _frame(W, H, xr, yr, xlab, ylab, yfmt, fs, legend=None, left=None, right=16, top=26, xt=None, xfmt=None):
    yt = _ticks(*yr)
    yr = (min(yr[0], yt[0]), max(yr[1], yt[-1]))
    left = left or max(34, max(_tw(yfmt(t), fs - 1) for t in yt) + 12)
    x0, x1, y1 = left, W - right, top
    rows, x = [[]], 0.0                                                         # 범례가 한 줄에 안 들어가면 여러 줄로
    for name, color in (legend or []):
        w = 16 + _tw(name, fs - 1) + 16
        if rows[-1] and x + w - 16 > x1 - x0:
            rows.append([]); x = 0.0
        rows[-1].append((name, color, x)); x += w
    y0 = H - (fs * 2 + 14) - ((fs + 5) * len(rows) + 5 if legend else 0)
    sx = lambda v: x0 + (float(v) - xr[0]) / ((xr[1] - xr[0]) or 1.0) * (x1 - x0)
    sy = lambda v: y0 - (float(v) - yr[0]) / ((yr[1] - yr[0]) or 1.0) * (y0 - y1)
    P = []
    for t in yt:
        P.append(("line", x0, sy(t), x1, sy(t), GRID, 1, False))
        P.append(("text", x0 - 6, sy(t) + fs * 0.34, yfmt(t), fs - 1, TXT, "end", False))
    P.append(("line", x0, y0, x1, y0, AXIS, 1, False))
    for t in (xt or []):
        P.append(("text", sx(t), y0 + fs + 3, xfmt(t), fs - 1, TXT, "middle", False))
    if ylab:
        P.append(("text", 0, fs, ylab, fs - 1, TXT, "start", False))            # y축 이름은 왼쪽 위에 가로로
    if xlab:
        P.append(("text", (x0 + x1) / 2, y0 + fs * 2 + 8, xlab, fs - 1, TXT, "middle", False))
    for i, row in enumerate(rows if legend else []):                            # 범례: 색 조각 + 이름(글자는 글자색)
        y = H - 4 - (fs + 5) * (len(rows) - 1 - i)
        for name, color, x in row:
            P.append(("rect", x0 + x, y - fs * 0.62, 12, 4, color, ""))
            P.append(("text", x0 + x + 16, y, name, fs - 1, TXT, "start", False))
    return P, sx, sy, (x0, x1, y0, y1)


def plot_line(title, series, xlab="", ylab="", xfmt=None, yfmt=None, yr=None, vline=None, dots=None, diag=False, xticks=None, marks=False, W=460, H=270, fs=11, **kw) -> dict:
    """선 그래프. series = [(이름, x값들, y값들, 색)], vline = (x, 글), dots = [(x, y, 글, 색)], xticks = [(x, 글)] (가로축이 이름일 때), marks = 점 표시"""
    xfmt, yfmt = xfmt or (lambda v: f"{v:.2f}"), yfmt or (lambda v: f"{v:.2f}")
    xs = np.concatenate([np.asarray(s[1], float) for s in series]); ys = np.concatenate([np.asarray(s[2], float) for s in series])
    xr = (float(np.nanmin(xs)), float(np.nanmax(xs)))
    if yr is None:
        lo, hi = float(np.nanmin(ys)), float(np.nanmax(ys)); pad = (hi - lo) * 0.08 or abs(hi) * 0.05 or 1.0
        yr = (lo - pad, hi + pad)
    legend = [(s[0], s[3]) for s in series] if len(series) > 1 else None
    if xticks:
        pad = (xr[1] - xr[0]) * 0.06 or 0.5
        xr = (xr[0] - pad, xr[1] + pad)
        names = dict(xticks)
        P, sx, sy, (x0, x1, y0, y1) = _frame(W, H, xr, yr, xlab, ylab, yfmt, fs, legend, xt=[t for t, _ in xticks], xfmt=lambda t: names[t])
    else:
        P, sx, sy, (x0, x1, y0, y1) = _frame(W, H, xr, yr, xlab, ylab, yfmt, fs, legend, xt=_ticks(*xr), xfmt=xfmt)
    if diag:
        P.append(("line", sx(xr[0]), sy(xr[0]), sx(xr[1]), sy(xr[1]), AXIS, 1, True))
    if vline:
        P.append(("line", sx(vline[0]), y1 - 6, sx(vline[0]), y0, "#5d6b79", 1, True))
        right_side = sx(vline[0]) + 6 + _tw(vline[1], fs - 1) < x1
        P.append(("text", sx(vline[0]) + (5 if right_side else -5), y1 - 1, vline[1], fs - 1, INK, "start" if right_side else "end", True))
    for name, xv, yv, color in series:
        xv, yv = np.asarray(xv, float), np.asarray(yv, float)
        idx = np.unique(np.linspace(0, len(xv) - 1, min(len(xv), 160)).astype(int))
        P.append(("poly", [(round(sx(xv[i]), 1), round(sy(yv[i]), 1)) for i in idx], color, 2))
        for i in idx[::max(1, len(idx) // 45)]:                                  # 마우스를 올리면 값이 보이는 자리
            xl = dict(xticks)[xv[i]] if xticks else xfmt(xv[i])
            if marks:
                P.append(("dot", sx(xv[i]), sy(yv[i]), 3.5, color))
            P.append(("hit", sx(xv[i]), sy(yv[i]), f"{name} · {xl}: {yfmt(yv[i])}"))
    for x, y, label, color in (dots or []):
        P.append(("dot", sx(x), sy(y), 4.5, color))
        if label:
            right_side = sx(x) + 9 + _tw(label, fs - 1) < x1
            P.append(("text", sx(x) + (9 if right_side else -9), sy(y) - 7, label, fs - 1, INK, "start" if right_side else "end", True))
    return dict(type="plot", title=title, W=W, H=H, prims=P, **kw)


def plot_cols(title, cats, series, ylab="", yfmt=None, labels=None, xlab="", ref=None, W=460, H=260, fs=11, ymax=None, xstep=1, **kw) -> dict:
    """세로 막대(묶음). cats = 가로축 이름들, series = [(이름, 값들, 색)], labels = 막대 위에 적을 글(1개 계열일 때), ref = (값, 글)"""
    yfmt = yfmt or (lambda v: f"{v:,.0f}")
    vmax = max([max(max(s[1]), 0) for s in series] + ([ref[0]] if ref else []) + [1e-9])
    legend = [(s[0], s[2]) for s in series] if len(series) > 1 else None
    P, sx, sy, (x0, x1, y0, y1) = _frame(W, H, (0, len(cats)), (0, ymax or vmax * 1.12), xlab, ylab, yfmt, fs, legend)
    gw = (x1 - x0) / len(cats)
    bw = min(34.0, (gw * 0.78 - 2 * (len(series) - 1)) / len(series))
    for i, c in enumerate(cats):
        gx = x0 + gw * i + (gw - (bw * len(series) + 2 * (len(series) - 1))) / 2
        for j, (name, vals, color) in enumerate(series):
            v = max(float(vals[i]), 0.0)
            h = max(y0 - sy(v), 1.0)
            x = gx + j * (bw + 2)                                                # 막대 사이는 2px 띄움
            P.append(("bar", x, y0 - h, bw, h, color, f"{c} · {name}: {yfmt(vals[i]) if labels is None else labels[i]}" if name else f"{c}: {yfmt(vals[i]) if labels is None else labels[i]}"))
            if labels is not None and len(series) == 1:
                P.append(("text", x + bw / 2, y0 - h - 4, labels[i], fs - 2, INK, "middle", True))
        if i % xstep == 0:
            P.append(("text", x0 + gw * (i + 0.5), y0 + fs + 3, c, fs - 1, TXT, "middle", False))
    if ref:
        P.append(("line", x0, sy(ref[0]), x1, sy(ref[0]), "#5d6b79", 1, True))
        P.append(("text", x1, sy(ref[0]) - 4, ref[1], fs - 1, "#5d6b79", "end", False))
    return dict(type="plot", title=title, W=W, H=H, prims=P, **kw)


def box_stats(x) -> dict:
    """상자 그림에 쓰는 값: 사분위와, 경계(사분위 범위의 1.5배) 안쪽의 가장 작은 값·큰 값"""
    x = np.asarray(pd.Series(x).dropna(), float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    lo_f, hi_f = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = x[(x >= lo_f) & (x <= hi_f)]
    return dict(lo=float(inside.min()), q1=float(q1), med=float(med), q3=float(q3), hi=float(inside.max()), out=int(((x < lo_f) | (x > hi_f)).sum()), n=len(x))


def plot_box(title, groups, xlab="", xfmt=None, W=460, fs=11, **kw) -> dict:
    """가로 상자 그림. groups = [(이름, box_stats 결과, 색)]. 수염은 경계 안쪽 값까지만 그리고, 경계 밖 고객 수는 이름 옆에 글자로 적음"""
    xfmt = xfmt or short_num
    lo, hi = min(g[1]["lo"] for g in groups), max(g[1]["hi"] for g in groups)
    xt = _ticks(lo, hi)
    lo, hi = min(lo, xt[0]), max(hi, xt[-1])
    x0, x1, row, top = 8, W - 16, 52, 6
    y0 = top + row * len(groups)
    sx = lambda v: x0 + (float(v) - lo) / ((hi - lo) or 1.0) * (x1 - x0)
    P = []
    for t in xt:
        P.append(("line", sx(t), top, sx(t), y0, GRID, 1, False))
        P.append(("text", sx(t), y0 + fs + 3, xfmt(t), fs - 1, TXT, "middle", False))
    P.append(("line", x0, y0, x1, y0, AXIS, 1, False))
    for i, (name, st, color) in enumerate(groups):
        y = top + row * i
        P.append(("text", x0, y + fs + 2, f"{name} · 중앙값 {xfmt(st['med'])} · 경계 밖 {st['out']:,}명", fs - 1, TXT, "start", False))
        yc = y + 34
        P.append(("line", sx(st["lo"]), yc, sx(st["hi"]), yc, "#5d6b79", 1.5, False))
        for e in ("lo", "hi"):
            P.append(("line", sx(st[e]), yc - 5, sx(st[e]), yc + 5, "#5d6b79", 1.5, False))
        P.append(("rect", sx(st["q1"]), yc - 9, max(sx(st["q3"]) - sx(st["q1"]), 2), 18, color, f"{name}: 1사분위 {xfmt(st['q1'])}, 중앙값 {xfmt(st['med'])}, 3사분위 {xfmt(st['q3'])}"))
        P.append(("line", sx(st["med"]), yc - 9, sx(st["med"]), yc + 9, INK, 2, False))
    if xlab:
        P.append(("text", (x0 + x1) / 2, y0 + fs * 2 + 8, xlab, fs - 1, TXT, "middle", False))
    return dict(type="plot", title=title, W=W, H=y0 + fs * 2 + 16, prims=P, **kw)


def plot_scatter(title, groups, xlab="", ylab="", W=460, H=300, fs=11, **kw) -> dict:
    """산점도. groups = [(이름, x값들, y값들, 색)]"""
    xs = np.concatenate([np.asarray(g[1], float) for g in groups]); ys = np.concatenate([np.asarray(g[2], float) for g in groups])
    xr, yr = (float(np.nanmin(xs)), float(np.nanmax(xs))), (float(np.nanmin(ys)), float(np.nanmax(ys)))
    xt = _ticks(*xr)
    xr = (min(xr[0], xt[0]), max(xr[1], xt[-1]))
    P, sx, sy, _ = _frame(W, H, xr, yr, xlab, ylab, short_num, fs, [(g[0], g[3]) for g in groups], xt=xt, xfmt=short_num)
    for name, xv, yv, color in groups:
        for a, b in zip(np.asarray(xv, float), np.asarray(yv, float)):
            P.append(("pt", round(sx(a), 1), round(sy(b), 1), 2.2, color))
    return dict(type="plot", title=title, W=W, H=H, prims=P, **kw)


def _mix(c1: str, c2: str, t: float) -> str:
    a, b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)], [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def plot_cm(title, mats, W=940, H=176, fs=13, **kw) -> dict:
    """혼동행렬 그림. mats = [(이름, TP, FN, FP, TN)]. 칸 색이 진할수록 고객이 많음. 숫자는 칸마다 글자로 적음"""
    P, n_m = [], len(mats)
    rw = W / n_m
    for i, (name, tp, fn, fp, tn) in enumerate(mats):
        n = max(tp + fn + fp + tn, 1)
        ox, lab_w, top = rw * i + (0 if i == 0 else 14), 76, 46
        cw, ch = (rw - 14 - lab_w - 2) / 2, (H - top - 4) / 2
        P.append(("text", ox, fs + 1, name, fs, INK, "start", True))
        for j, col in enumerate(["예측: 정상", "예측: 연체"]):
            P.append(("text", ox + lab_w + cw * j + cw / 2 + j * 2, top - 7, col, fs - 2, TXT, "middle", False))
        for r, (row, cells) in enumerate([("실제: 정상", [("TN", tn, "맞게 넘긴 정상"), ("FP", fp, "헛된 안내")]), ("실제: 연체", [("FN", fn, "놓친 연체"), ("TP", tp, "찾아낸 연체")])]):
            P.append(("text", ox, top + ch * r + ch / 2 + fs * 0.35 + r * 2, row, fs - 2, TXT, "start", False))
            for j, (code, val, meaning) in enumerate(cells):
                x, y = ox + lab_w + (cw + 2) * j, top + (ch + 2) * r
                P.append(("rect", x, y, cw, ch, _mix("#eef7fe", "#8cc6f2", val / n), f"{meaning}({code}): {val:,}명 ({val / n:.2%})"))
                P.append(("text", x + cw / 2, y + ch / 2 - 2, f"{meaning}({code}) {val:,}명", fs - 1, INK, "middle", True))
                P.append(("text", x + cw / 2, y + ch / 2 + fs, f"({val / n:.2%})", fs - 2, INK, "middle", False))
    return dict(type="plot", title=title, W=W, H=H, prims=P, wide=True, **kw)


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
          month: dict | None = None, month_name: str = "", author: str = "", picks: dict | None = None, extra: dict | None = None) -> dict:
    """보고서 내용 만들기. money(v) = 금액을 화면 단위의 글자로 바꾸는 함수(숫자만, 단위 없음)
    picks = {항목 키: 넣을지} (없으면 기본 보고서), extra = 2단계에서 사용자가 고른 변수와 직접 그린 그래프의 설정"""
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
    models = [dict(key=k_, name=core.MODEL_NAMES[k_].split("(")[0], auc_va=float(sm.loc[sm["key"] == k_, "검증용 AUC"].iloc[0]), auc_te=auc_te[k_],
                   save=float(sm.loc[sm["key"] == k_, "검증용 예상 절감액"].iloc[0]), chosen=(k_ == D["chosen"])) for k_ in ["logit", "tree", "mlp"] if k_ in best]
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
             cm_tp=int(cm50["TP"]), cm_fn=int(cm50["FN"]), cm_fp=int(cm50["FP"]), cm_tn=int(cm50["TN"]), models=models)

    sec = []
    kk = lambda key_, b_: {**b_, "key": key_}
    picks = {**default_picks(), **(picks or {})}
    extra = extra or {}
    cv = lambda x: float(str(money(x)).replace(",", ""))          # 그래프 축에 쓸 화면 단위의 숫자
    axis_money = lambda t: short_num(t)
    # ── 01 데이터 ──
    sp_rows = [[nm, role, num(len(yy)), num(yy.sum()), pct(yy.mean())] for nm, role, yy in
               [("학습용(Train)", "모형 학습, 탐색, 전처리 값 계산", T["y_tr"]), ("검증용(Valid)", "모형·설정·cut-off 선택", T["y_va"]), ("평가용(Test)", "마지막에 한 번만 확인", T["y_te"])]]
    raw_cols = [str(c_) for c_ in T["R_tr"].columns]
    col_rows = [["LIMIT_BAL", "신용한도", "본인과 가족카드 한도 합계 (금액)"],
                ["PAY_0, PAY_2 ~ PAY_6", "월별 상환상태", "PAY_0 = 가장 최근 달, PAY_6 = 5개월 전. 1 이상 = 연체 개월 수, 0 이하 = 연체 없음"],
                ["BILL_AMT1 ~ BILL_AMT6", "월별 청구액", "1 = 가장 최근 달, 6 = 5개월 전. 음수 = 더 많이 낸 과납"],
                ["PAY_AMT1 ~ PAY_AMT6", "월별 상환액", "1 = 가장 최근 달에 낸 금액, 6 = 5개월 전"]]
    col_rows += [[c_, core.kor(c_), "고객 특성. " + ("모형에 넣음" if c_ in setup["features"] else "모형에 넣지 않음")] for c_ in core.DEMOG if c_ in raw_cols]
    col_rows.append([str(T["target"]), "정답", "1 = 다음 달 연체 발생, 0 = 정상 납부"])
    etc = [c_ for c_ in raw_cols if c_ not in core.RAW_NEED and c_ not in core.DEMOG and c_ != str(T["target"])]
    if etc:
        col_rows.append([", ".join(etc[:5]) + (" 등" if len(etc) > 5 else ""), "고객번호" if all(c_ in core.ID_LIKE for c_ in etc) else "그 밖의 열", "분석에는 쓰지 않음"])
    sec.append(dict(id="data", no="01", title="데이터 현황", en="Data", step="1단계 시작·데이터 올리기", blocks=[
        kk("d_info", dict(type="kv", title="올린 데이터", rows=[("파일", data_name), ("분석한 고객", f"{num(n_used)}명"), ("다음 달 연체 고객", f"{num(n_pos)}명 ({pct(rate)})"),
                                                ("비어 있던 칸", f"{num(n_blank)}칸 (값을 채운 고객 {num(filled)}명)"), ("정보 부족으로 분리한 고객", f"{num(len(T['lack']))}명"),
                                                ("정답 열", str(T["target"]))])),
        kk("d_split", dict(type="table", title=f"데이터 분할 (학습 : 검증 : 평가 = {split_txt}, 층화 추출)", head=["세트", "역할", "고객 수", "연체 고객", "연체율"], rows=sp_rows, align="llrrr")),
        kk("d_cols", dict(type="table", title=f"열 설명 (올린 파일의 열 {num(len(raw_cols) + 1)}개)", head=["열", "뜻", "값 설명"], rows=col_rows, align="lll", ai=False, wide=True)),
        kk("d_cls", dict(type="hbar", title=f"정상 납부 고객과 다음 달 연체 고객 (분석한 {num(n_used)}명)", unit="명", color=BLUE, ai=False,
             items=[("정상 납부 (정답 0)", float(n_used - n_pos), f"{num(n_used - n_pos)}명 ({pct(1 - rate)})", GRAY), ("다음 달 연체 (정답 1)", float(n_pos), f"{num(n_pos)}명 ({pct(rate)})", BLUE)])),
        kk("d_rate", dict(type="hbar", title="세트별 다음 달 연체율", unit="%", color=BLUE, ai=False,
             items=[(nm, float(yy.mean()) * 100, f"{pct(yy.mean())} · {num(len(yy))}명") for nm, _, yy in
                    [("학습용(Train)", 0, T["y_tr"]), ("검증용(Valid)", 0, T["y_va"]), ("평가용(Test)", 0, T["y_te"])]],
             ref=(rate * 100, f"전체 {pct(rate)}")))]))

    # ── 02 탐색 ──
    corr_top = corr[[c_ for c_ in corr.index if c_ not in core.NOMINAL]].dropna().head(8)     # 순서가 없는 코드(성별 등)는 상관계수의 뜻이 없어 뺌
    seg_rows = [[r["고객군"], num(r["고객 수"]), pct(r["연체율"]), f"{r['지금 정상인 고객 평균 대비']:,.2f}배"] for _, r in seg.iterrows()]
    rate_item = lambda r: (f"{r['구간']}개월" if str(r["구간"]).replace(",", "").isdigit() else f"{r['구간']}", float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명")
    ov = core.var_overview(T["R_tr"], F, setup["features"])
    cont = [c_ for c_ in corr.dropna().index if c_ != "PAY_0" and (ov.loc[ov["변수"] == c_, "유형"].astype(str).str.startswith("수치형")).any()]
    ex_blocks = [
        kk("e_pay0", dict(type="hbar", title="최근 달 연체 개월별 다음 달 연체율", unit="%", color=BLUE, items=[rate_item(r) for _, r in pay0.iterrows()], ref=(base * 100, f"학습용 평균 {pct(base)}"))),
        kk("e_corr", dict(type="hbar", title=f"다음 달 연체와 관련이 큰 변수 {num(len(corr_top))}개 (상관계수, +는 값이 클수록 연체율이 높음)", unit="", color=BLUE,
             items=[(core.kor(k_), abs(float(c_)), f"{float(c_):+.2f}", BLUE if c_ >= 0 else GRAY) for k_, c_ in corr_top.items()]))]
    if cont:
        br = core.bin_rates(F[cont[0]], y)
        ex_blocks.append(kk("e_cont", dict(type="hbar", title=f"{core.kor(cont[0])} 구간별 다음 달 연체율", unit="%", color=BLUE,
                              items=[(str(r["구간"]), float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명") for _, r in br.iterrows()], ref=(base * 100, f"학습용 평균 {pct(base)}"))))
    if len(seg):
        ex_blocks.append(kk("e_segbar", dict(type="hbar", title="주목할 고객군의 다음 달 연체율 (지금은 연체가 아닌 고객)", unit="%", color=ORANGE, ai=False,
                              items=[(r["고객군"], float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명") for _, r in seg.iterrows()],
                              ref=(float(seg.attrs["ok_rate"]) * 100, f"지금 정상인 고객 평균 {pct(seg.attrs['ok_rate'])}"))))
    ex_blocks += [
        kk("e_now", dict(type="kv", title="지금 연체 여부별 다음 달 연체율 (학습용)", rows=[("지금 연체 중인 고객", f"{num(v['bad_n'])}명 · 연체율 {pct(v['bad_rate'])}"),
                                                                ("지금 연체가 아닌 고객", f"{num(v['ok_n'])}명 · 연체율 {pct(v['ok_rate'])}"),
                                                                ("학습용 전체", f"{num(v['n_tr'])}명 · 연체율 {pct(base)}")])),
        kk("e_seg", dict(type="table", title=f"주목할 고객군: 지금은 연체가 아닌데 연체율이 높은 집단 (지금 정상인 고객 평균 {pct(seg.attrs['ok_rate'])})",
             head=["고객군", "고객 수", "연체율", "평균 대비"], rows=seg_rows or [["뚜렷한 고객군이 보이지 않음", "-", "-", "-"]], align="lrrr"))]
    sec.append(dict(id="explore", no="02", title="데이터 탐색", en="Exploration", step="2단계 데이터 탐색 (학습용만 사용)", blocks=ex_blocks))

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
    vif_top = vif.sort_values(ascending=False).head(8)
    type_rows = [[t_, f"{num(len(g_))}개", f"{num(int((g_['결측 수'] > 0).sum()))}개", ", ".join(str(x_) for x_ in g_["이름"])] for t_, g_ in ov.groupby("유형", sort=False)]
    kind_n = ov.groupby("구분", sort=False).size()
    sec.append(dict(id="prep", no="03", title="전처리, 변수, 가정", en="Preparation", step="3단계 전처리·변수·가정", blocks=[
        kk("p_sum", dict(type="table", title="전처리 요약 (대체값·평균·표준편차는 학습용에서만 계산)", head=["항목", "처리", "결과"], rows=prep_rows, align="lll", wide=True)),
        kk("p_vif", dict(type="hbar", title=f"변수끼리 겹치는 정도 (VIF가 큰 변수 {num(len(vif_top))}개)", unit="", color=BLUE,
             items=[(core.kor(k_), float(x_), f"{float(x_):,.2f}") for k_, x_ in vif_top.items()], ref=(10.0, "10 이상이면 겹침이 큼"))),
        kk("p_comp", dict(type="hbar", title=f"모형에 넣은 변수 {num(len(setup['features']))}개의 구성", unit="개", color=BLUE, ai=False,
             items=[(f"유형: {t_}", float(len(g_)), f"{num(len(g_))}개") for t_, g_ in ov.groupby("유형", sort=False)] + [(f"구분: {k_} 변수", float(n_), f"{num(n_)}개", GRAY) for k_, n_ in kind_n.items()])),
        kk("p_cost", dict(type="table", title="비용·효과 가정", head=["가정", "값"], rows=cost_rows, align="lr")),
        kk("p_types", dict(type="table", title=f"모형에 넣은 변수 {num(len(setup['features']))}개 (유형별, 결측은 학습용 기준)", head=["유형", "변수 수", "결측이 있는 변수", "변수"], rows=type_rows, align="lrrl"))]))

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
    perf_rows = [[r["모형"], r["데이터"], f"{r['정확도']:.2f}", f"{r['정밀도']:.2f}", f"{r['민감도(재현율)']:.2f}", f"{r['특이도']:.2f}", f"{r['F1']:.2f}", f"{r['AUC']:.4f}",
                  "최종 선택" if r["모형"] == core.MODEL_NAMES[D["chosen"]] else ""] for _, r in perf.iterrows()]
    mcolor = dict(zip(["logit", "tree", "mlp"], [BLUE, ORANGE, AQUA]))
    keys = [k_ for k_ in ["logit", "tree", "mlp"] if k_ in best]
    short = lambda k_: core.MODEL_NAMES[k_].split("(")[0]
    roc_series = []
    for k_ in keys:
        fpr, tpr, _ = roc_curve(T["y_te"], T["proba"][k_]["te"])
        roc_series.append((f"{short(k_)} (AUC {auc_te[k_]:.4f})", fpr, tpr, mcolor[k_]))
    pte = perf[perf["데이터"] == "평가용(Test)"].set_index("모형")
    bar_mets = [("정확도", "정확도"), ("정밀도", "정밀도"), ("재현율", "민감도(재현율)"), ("특이도", "특이도"), ("F1", "F1"), ("AUC", "AUC")]
    coef_all = pd.Series(best["logit"]["_est"].coef_[0], index=T["columns"]).sort_values(key=abs, ascending=False).head(8)
    cm_mats = [(f"cut-off {r['cut-off']}", int(r["TP"]), int(r["FN"]), int(r["FP"]), int(r["TN"])) for _, r in ft_te.iterrows()]
    cm_facts = [{"cut-off": r["cut-off"], "실제 연체 고객": f"{num(r['TP'] + r['FN'])}명", "찾아낸 연체(TP)": f"{num(r['TP'])}명", "놓친 연체(FN)": f"{num(r['FN'])}명",
                 "헛된 안내(FP)": f"{num(r['FP'])}명", "맞게 넘긴 정상(TN)": f"{num(r['TN'])}명"} for _, r in ft_te.iterrows()]
    sec.append(dict(id="model", no="04", title="모형 학습과 비교", en="Model", step="4단계 모형 학습·비교 (선택은 검증용으로만)", blocks=[
        kk("m_cmp", dict(type="table", title=f"세 모형 비교 (예상 절감액 단위: {unit})", head=["모형", "선택 설정", "검증용 AUC", "평가용 AUC", "검증용 예상 절감액", "선택"], rows=model_rows, align="llrrrl", wide=True, mark=5)),
        kk("m_roc", plot_line(f"세 모형의 ROC 곡선 (평가용 {num(len(T['y_te']))}명)", roc_series, xlab="1 - 특이도 (정상 고객을 연체로 잘못 본 비율)", ylab="민감도 (연체 고객을 찾아낸 비율)", yr=(0, 1), diag=True, H=300)),
        kk("m_bars", plot_cols("세 모형의 평가용 성과 (cut-off 0.50)", [a_ for a_, _ in bar_mets],
                  [(short(k_), [float(pte.loc[core.MODEL_NAMES[k_], c_]) for _, c_ in bar_mets], mcolor[k_]) for k_ in keys], ylab="지표 값 (0~1)", yfmt=lambda t: f"{t:.1f}", ymax=1.0, H=300)),
        kk("m_save", dict(type="hbar", title=f"세 모형의 검증용 예상 절감액 (모형을 고른 기준, 단위: {unit})", unit=unit, color=BLUE,
             items=[(r["모형"], max(float(r["검증용 예상 절감액"]), 0.0), m(r["검증용 예상 절감액"]) + (" · 최종 선택" if r["key"] == D["chosen"] else ""), BLUE if r["key"] == D["chosen"] else GRAY) for _, r in sm.iterrows()])),
        kk("m_coef", dict(type="hbar", title=f"로지스틱 회귀에서 영향이 큰 변수 {num(len(coef_all))}개 (표준화 계수, +는 연체 확률을 올림)", unit="", color=BLUE,
             items=[(core.kor(k_), abs(float(c_)), f"{float(c_):+.2f}", BLUE if c_ >= 0 else GRAY) for k_, c_ in coef_all.items()])),
        kk("m_perf", dict(type="table", title="세 모형의 학습용·평가용 성과 (cut-off 0.50)", head=["모형", "데이터", "정확도", "정밀도", "재현율(민감도)", "특이도", "F1", "AUC", "선택"], rows=perf_rows, align="llrrrrrrl", wide=True, mark=8, ai=False)),
        kk("m_hl", dict(type="table", title=f"Performance Highlight · 최종 모형 {chosen_name} (cut-off " + " / ".join(cuts) + ")", head=hl_head, rows=hl_rows, align="l" + "r" * (len(hl_head) - 1), wide=True)),
        kk("m_cm", plot_cm(f"최종 모형의 혼동행렬 (평가용 {num(len(T['y_te']))}명)", cm_mats, facts=cm_facts))]))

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
    fx = fine["cut-off"].to_numpy(float)
    cost_y = [cv(x_) for x_ in fine["총 예상 비용"]]
    cut_cost = cv(fine.loc[(fine["cut-off"] - S["cut"]).abs().idxmin(), "총 예상 비용"])
    sec.append(dict(id="strategy", no="05", title="cut-off와 전략 비교", en="Strategy", step="5단계 cut-off·전략 비교 (평가용)", blocks=[
        kk("s_cost", dict(type="kv", title="두 가지 실수의 비용 (검증용)", rows=[("놓친 연체 1명의 평균 손해", m(S["avg_fn"])), ("헛된 안내 1명의 손해", m(S["fp_cost"])),
                                                            ("두 실수의 비용 차이", f"{S['ratio']:,.2f}배" if np.isfinite(S["ratio"]) else "-"), ("비용이 가장 낮은 cut-off", f"{S['cut']:.2f}"),
                                                            ("아무 연락도 안 할 때 예상 손실", m(S["base_loss"]))])),
        kk("s_save", dict(type="hbar", title=f"예상 절감액 비교 (평가용 {num(S['n_te'])}명, 개별 안내 {num(S['K'])}명 한도)", unit=unit, color=BLUE,
             items=[("현재 방식", max(cur["예상 절감액"], 0), m(cur["예상 절감액"]), GRAY), ("제안 방식", max(new["예상 절감액"], 0), m(new["예상 절감액"]), BLUE)])),
        kk("s_costline", plot_line(f"cut-off별 총 예상 비용 (검증용 {num(S['n_va'])}명, 낮을수록 좋음)", [("총 예상 비용", fx, cost_y, BLUE)], xlab="cut-off (이 확률 이상이면 개별 안내)", ylab=f"총 예상 비용 ({unit})",
                  yfmt=axis_money, vline=(float(S["cut"]), f"비용 최소 {S['cut']:.2f}"), dots=[(float(S["cut"]), cut_cost, "", INK)], H=290)),
        kk("s_metric", plot_line(f"cut-off별 성과 지표 (검증용 {num(S['n_va'])}명)", [("재현율(민감도)", fx, fine["민감도(재현율)"], BLUE), ("특이도", fx, fine["특이도"], ORANGE), ("정밀도", fx, fine["정밀도"], AQUA), ("F1", fx, fine["F1"], "#8a94a0")],
                  xlab="cut-off", ylab="지표 값 (0~1)", yr=(0, 1), vline=(float(S["cut"]), f"비용 최소 {S['cut']:.2f}"), H=290)),
        kk("s_cut", dict(type="table", title=f"cut-off별 지표와 총 예상 비용 (검증용 {num(S['n_va'])}명, 금액 단위: {unit})",
             head=["cut-off", "개별 안내 인원", "재현율(민감도)", "특이도", "정밀도", "정확도", "F1", "놓친 연체(FN)", "헛된 안내(FP)", "총 예상 비용", "비고"], rows=cut_rows, align="lrrrrrrrrrl", wide=True, mark=10)),
        kk("s_cmp", dict(type="table", title=f"현재 방식과 제안 방식 (금액 단위: {unit})", head=["방식", "문자 인원", "개별 안내 인원", "안내 중 실제 연체", "막은 손실", "연락 비용", "예상 절감액"], rows=strat_rows, align="lrrrrrr", wide=True)),
        kk("s_capbar", plot_cols(f"개별 안내 가능 인원별 예상 절감액 (평가용, 단위: {unit})", [f"{pc_:g}%" for pc_, *_ in S["cap"]],
                  [("현재 방식", [cv(max(c_[2], 0)) for c_ in S["cap"]], GRAY), ("제안 방식", [cv(max(c_[3], 0)) for c_ in S["cap"]], BLUE)], ylab=f"예상 절감액 ({unit})", yfmt=axis_money, xlab="개별 안내 한도 (고객 대비)", H=290)),
        kk("s_sens", dict(type="hbar", title=f"가정을 바꿀 때 제안 방식과 현재 방식의 예상 절감액 차이 (평가용, 단위: {unit})", unit=unit, color=BLUE, ai=False,
             items=[(nm_, max(float(d_), 0.0), money(d_) + (" · 기준" if nm_ == "지금 설정" else ""), BLUE if d_ > 0 else GRAY) for nm_, _, _, d_ in S["sens"]])),
        kk("s_cap", dict(type="table", title=f"개별 안내 가능 인원이 달라지면 (평가용, 예상 절감액, 단위: {unit})", head=["개별 안내 한도", "개별 안내 가능 인원", "현재 방식", "제안 방식", "차이", "비고"], rows=cap_rows, align="lrrrrl", wide=True, mark=5))]))

    # ── 06 이번 달 명단 ──
    if month:
        top_rows = [[num(r["rank"]), str(r["id"]), r["stage"], pct(r["p"]), money(r["bill"]), money(r["gain"]), r["why"]] for r in month["rows"]]
        psi_top = month["psi"].head(8)
        pv = month["full"]["연체 확률"].to_numpy(float)
        hist = np.histogram(np.clip(pv, 0, 0.999999), bins=np.linspace(0, 1, 11))[0]
        sec.append(dict(id="month", no="06", title="이번 달 관리 명단", en="Action List", step=f"6단계 이번 달 관리 명단 · {month_name}", blocks=[
            kk("o_plan", dict(type="kv", title="이번 달 연락 계획", rows=[("이번 달 파일의 고객", f"{num(month['n'] + month['lack'])}명"), ("정보 부족으로 뺀 고객", f"{num(month['lack'])}명"), ("확률을 계산한 고객", f"{num(month['n'])}명"), ("문자·앱 알림 대상", f"{num(month['sms'])}명 (그중 지금 연체가 아닌 고객 {num(month['sms_ok'])}명)"),
                                                       ("담당자 개별 안내 대상", f"{num(month['call'])}명 (한도 {num(month['K'])}명)"), ("기대 절감액", m(month["saving"])),
                                                       ("현재 방식의 기대 절감액", m(month["cur_saving"])), ("분포 변화 판정", f"{month['verdict']} ({month['worst']} PSI {month['worst_psi']:.2f})")])),
            kk("o_stage", dict(type="hbar", title=f"연락 단계별 인원 (이번 달 {num(month['n'])}명)", unit="명", color=BLUE,
                 items=[(nm_, float(n_), f"{num(n_)}명 ({pct(n_ / max(month['n'], 1))})", c_) for nm_, n_, c_ in
                        [("담당자 개별 안내", month["call"], BLUE), ("문자·앱 알림만 (개별 안내 대상 제외)", month["sms"] - month["call"], AQUA), ("연락 없음", month["n"] - month["sms"], GRAY)]])),
            kk("o_hist", plot_cols(f"이번 달 고객의 연체 확률 분포 ({num(month['n'])}명)", [f"{i_ / 10:.1f}~" for i_ in range(10)], [("", [float(h_) for h_ in hist], BLUE)], ylab="고객 수 (명)",
                      labels=[num(h_) for h_ in hist], xlab="연체 확률 구간 (예: 0.2~ 는 0.2 이상 0.3 미만)", ai=False)),
            kk("o_psi", dict(type="hbar", title=f"분포 변화 점검: PSI가 큰 변수 {num(len(psi_top))}개 (판정: {month['verdict']})", unit="", color=BLUE,
                 items=[(str(r["변수"]), float(r["PSI"]), f"{float(r['PSI']):.2f} · {r['판정']}") for _, r in psi_top.iterrows()], refs=[(0.10, "0.10 주의"), (0.25, "0.25 재학습 권장")])),
            kk("o_top", dict(type="table", title=f"개별 안내 기대 절감액이 큰 고객 {num(len(top_rows))}명 (금액 단위: {unit})", head=["순위", "고객번호", "연락 단계", "연체 확률", "최근 청구액", "기대 절감액", "주요 사유"], rows=top_rows, align="rllrrrl", wide=True))]))
    else:
        sec.append(dict(id="month", no="06", title="이번 달 관리 명단", en="Action List", step="6단계 이번 달 관리 명단", blocks=[
            kk("o_none", dict(type="note", text="이번 달 고객 파일이 아직 없습니다. 6단계에서 이번 달 파일을 올린 뒤 보고서를 다시 만들면, 연락 대상 인원과 기대 절감액, 개별 안내 상위 고객이 이 자리에 들어갑니다."))]))


    # ── 추가 항목: 단계 화면에서 사용자가 체크한 것만 만든다 ──
    skipped = []
    names = {k_: nm_ for items_ in ITEMS.values() for k_, nm_, _ in items_}

    def add(sec_id, key, make):
        if not picks.get(key) or (sec_id == "month" and not month):     # 이번 달 파일이 없으면 6단계 항목은 조용히 건너뜀
            return
        try:
            made = make()
        except Exception:
            made = None                                   # 추가 항목 하나 때문에 보고서 전체가 멈추지 않게 함
        if not made:
            skipped.append(names[key]); return
        next(s_ for s_ in sec if s_["id"] == sec_id)["blocks"].append(kk(key, made))

    cls1 = (yv == 1)
    two = [("정상 납부", ~cls1, BLUE), ("연체 발생", cls1, ORANGE)]
    rate_items = lambda t_: [(str(r["구간"]), float(r["연체율"]) * 100, f"{pct(r['연체율'])} · {num(r['고객 수'])}명") for _, r in t_.iterrows()]

    def b_desc():
        cols = [c_ for c_ in ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1"] if c_ in T["R_tr"].columns]
        R = T["R_tr"][cols].apply(pd.to_numeric, errors="coerce")
        return dict(type="table", title=f"주요 금액 열의 수치 요약 (학습용 {num(len(R))}명, 파일의 금액 단위 그대로)", head=["열", "평균", "중앙값", "최솟값", "최댓값"],
                    rows=[[core.kor(c_), f"{R[c_].mean():,.2f}", f"{R[c_].median():,.2f}", f"{R[c_].min():,.2f}", f"{R[c_].max():,.2f}"] for c_ in cols], align="lrrrr")

    def b_vars():
        o2 = ov.assign(c=ov["변수"].map(corr))
        return dict(type="table", title=f"변수 목록과 자료형 (모형에 넣은 변수 {num(len(o2))}개, 학습용 기준)", head=["변수", "구분", "유형", "자료형", "결측 수", "고유값 수", "정답과의 상관계수"],
                    rows=[[r["이름"], r["구분"], r["유형"], r["자료형"], num(r["결측 수"]), num(r["고유값 수"]), "" if pd.isna(r["c"]) else f"{r['c']:+.2f}"] for _, r in o2.iterrows()],
                    align="llllrrr", wide=True, ai=False)

    def b_pick():
        var = extra.get("rate_var")
        if var not in F.columns:
            return None
        return dict(type="hbar", title=f"{core.kor(var)} 구간별 다음 달 연체율 (2단계에서 고른 변수)", unit="%", color=BLUE, items=rate_items(core.bin_rates(F[var], y)), ref=(base * 100, f"학습용 평균 {pct(base)}"))

    def b_draw():
        d = extra.get("draw") or {}
        kind, gx, gy = d.get("kind"), d.get("x"), d.get("y")
        if kind == "선 그래프":
            what = d.get("line") or "월별 연체 중인 고객 비율"
            cols = {"월별 연체 중인 고객 비율": core.PAY[::-1], "월별 평균 청구액": core.BILL[::-1], "월별 평균 상환액": core.PAID[::-1]}.get(what)
            if not cols or any(c_ not in F.columns for c_ in cols):
                return None
            months = ["5개월 전", "4개월 전", "3개월 전", "2개월 전", "1개월 전", "최근 달"]
            is_rate = what == "월별 연체 중인 고객 비율"
            ser = [(nm_, [float(i_) for i_ in range(6)], ((F.loc[mk_, cols] > 0).mean() * 100 if is_rate else F.loc[mk_, cols].astype(float).mean()).to_numpy(), c_) for nm_, mk_, c_ in two]
            return plot_line(f"직접 그린 그래프: {what} (학습용, 다음 달 결과별)", ser, ylab="연체 중인 고객 비율 (%)" if is_rate else "평균 금액 (파일의 금액 단위)",
                             yfmt=(lambda t: f"{t:,.1f}") if is_rate else short_num, xticks=list(zip([float(i_) for i_ in range(6)], months)), marks=True, H=290, ai=False)
        if gx not in F.columns:
            return None
        x = F[gx].astype(float).to_numpy()
        if kind == "히스토그램":
            keep = np.isfinite(x)
            if d.get("trim", True):
                lo_, hi_ = np.nanpercentile(x, [1, 99])
                keep &= (x >= lo_) & (x <= hi_)
            nb = int(min(d.get("bins", 30), 24))
            edges = np.histogram_bin_edges(x[keep], bins=nb)
            ser = [(nm_, np.histogram(x[keep & mk_], edges)[0].astype(float), c_) for nm_, mk_, c_ in two] if d.get("split", True) else [("", np.histogram(x[keep], edges)[0].astype(float), BLUE)]
            return plot_cols(f"직접 그린 그래프: {core.kor(gx)}의 분포 (학습용" + (", 양 끝 1% 제외)" if d.get("trim", True) else ")"), [short_num(e_) for e_ in edges[:-1]], ser,
                             ylab="고객 수 (명)", xlab=f"{core.kor(gx)} (구간이 시작하는 값)", xstep=max(1, nb // 6), H=290, ai=False)
        if kind == "상자 그림":
            return plot_box(f"직접 그린 그래프: {core.kor(gx)}의 상자 그림 (학습용, 다음 달 결과별)", [(nm_, box_stats(x[mk_]), c_) for nm_, mk_, c_ in two], xlab=core.kor(gx), ai=False)
        if kind == "산점도":
            if gy not in F.columns:
                return None
            idx = F.sample(min(600, len(F)), random_state=42).index
            pos = F.index.get_indexer(idx)
            yy_ = F[gy].astype(float).to_numpy()
            return plot_scatter(f"직접 그린 그래프: {core.kor(gx)}와 {core.kor(gy)} (학습용에서 무작위로 뽑은 {num(len(idx))}명)",
                                [(nm_, x[pos][mk_[pos]], yy_[pos][mk_[pos]], c_) for nm_, mk_, c_ in two], xlab=core.kor(gx), ylab=core.kor(gy), ai=False)
        if kind == "막대 그래프":
            t_ = core.bin_rates(F[gx], y)
            if d.get("bar") == "다음 달 연체율":
                return dict(type="hbar", title=f"직접 그린 그래프: {core.kor(gx)} 구간별 다음 달 연체율 (학습용)", unit="%", color=BLUE, items=rate_items(t_), ref=(base * 100, f"학습용 평균 {pct(base)}"), ai=False)
            return dict(type="hbar", title=f"직접 그린 그래프: {core.kor(gx)} 구간별 고객 수 (학습용)", unit="명", color=BLUE, ai=False,
                        items=[(str(r["구간"]), float(r["고객 수"]), f"{num(r['고객 수'])}명 · 연체율 {pct(r['연체율'])}") for _, r in t_.iterrows()])
        return None

    def b_na():
        fill = T["fill"]
        return dict(type="table", title=f"결측치를 채우는 방법 (비어 있던 칸 {num(n_blank)}칸, 대체값은 학습용에서만 계산)", head=["대상", "채우는 방법", "이유", "학습용에서 구한 값"], align="lllr", wide=True, rows=[
            ["신용한도", "학습용 중앙값", "치우친 금액이라 평균은 고액 고객에게 끌려감", f"{fill['LIMIT_BAL']:,.2f}"],
            ["청구액 6개", "학습용 중앙값", "크게 치우친 금액", f"최근 달 {fill['BILL_AMT1']:,.2f}"],
            ["상환액 6개", "학습용 중앙값", "크게 치우친 금액", f"최근 달 {fill['PAY_AMT1']:,.2f}"],
            ["상환상태 6개", "학습용 최빈값", "순서가 있는 코드라 평균은 뜻이 없음", f"최근 달 {fill['PAY_0']:,.0f}"],
            ["핵심 항목의 절반 이상이 빈 고객", "채우지 않고 '정보 부족'으로 분리", "추측한 값으로 연락 순서를 정하지 않기 위함", f"{num(len(T['lack']))}명 분리"]])

    def b_out():
        rows = []
        for c_ in [c_ for c_ in ["BILL_AMT1", "LIMIT_BAL", "PAY_AMT1", "UTIL", "BILL_TREND", "PAY_RATIO", "PAY_RATIO6"] if c_ in F.columns]:
            o_ = core.iqr_outliers(F[c_])
            rows.append([core.kor(c_), f"{o_['중앙값']:,.2f}", f"{o_['위 경계']:,.2f}", f"{o_['최댓값']:,.2f}", f"{num(o_['경계 밖 고객 수'])}명 ({pct(o_['경계 밖 비율'])})",
                         "1을 넘는 값은 1로 맞춤" if c_ in ("PAY_RATIO", "PAY_RATIO6") else "실제 고객의 값이라 그대로 둠"])
        return dict(type="table", title=f"이상치 점검 (학습용 {num(len(F))}명, 경계 = 사분위 범위의 1.5배 밖)", head=["변수", "중앙값", "위 경계", "최댓값", "경계 밖 고객", "처리"], rows=rows, align="lrrrrl", wide=True)

    def b_depth():
        tr_ = T["tried"]
        leaf, dep = best["tree"]["_params"]["잎 최소 고객"], best["tree"]["_params"]["깊이"]
        t_ = tr_[(tr_["key"] == "tree") & tr_["_params"].map(lambda p_: p_.get("잎 최소 고객") == leaf)]
        ds = [float(p_["깊이"]) for p_ in t_["_params"]]
        sel = float(t_[t_["_params"].map(lambda p_: p_["깊이"] == dep)]["검증용 AUC"].iloc[0])
        return plot_line(f"의사결정나무 깊이별 AUC (잎 최소 고객 {num(leaf)}명)", [("검증용 AUC", ds, t_["검증용 AUC"], BLUE), ("학습용 AUC", ds, t_["학습용 AUC"], "#8a94a0")],
                         xlab="나무 깊이", ylab="AUC", yfmt=lambda t: f"{t:.3f}", xticks=[(d_, f"{d_:.0f}") for d_ in ds], marks=True, dots=[(float(dep), sel, f"선택한 깊이 {dep}", INK)], H=290,
                         facts={"선택한 설정": best["tree"]["설정"], "깊이별 AUC": [{"깊이": f"{d_:.0f}", "학습용 AUC": f"{a_:.4f}", "검증용 AUC": f"{b_:.4f}"} for d_, a_, b_ in zip(ds, t_["학습용 AUC"], t_["검증용 AUC"])]})

    def b_tried():
        tr_ = T["tried"]
        pick_set = {(k_, best[k_]["설정"]) for k_ in best}
        return dict(type="table", title=f"설정별 검증용 성능 (전체 {num(len(tr_))}가지, 선택은 검증용으로만)", head=["모형", "설정", "학습용 AUC", "검증용 AUC", "차이(학습-검증)", "선택"],
                    rows=[[r["모형"], r["설정"], f"{r['학습용 AUC']:.4f}", f"{r['검증용 AUC']:.4f}", f"{r['학습용 AUC'] - r['검증용 AUC']:.4f}", "선택" if (r["key"], r["설정"]) in pick_set else ""] for _, r in tr_.iterrows()],
                    align="llrrrl", wide=True, small=True, mark=5, ai=False)

    def b_stage():
        a_, b_ = cur["예상 절감액"] - S["cur_sms"], new["예상 절감액"] - S["new_sms"]
        return plot_cols(f"예상 절감액의 구성: 문자 단계와 개별 안내의 추가분 (평가용, 단위: {unit})", ["현재 방식", "제안 방식"],
                         [("문자 단계", [cv(max(S["cur_sms"], 0)), cv(max(S["new_sms"], 0))], BLUE), ("개별 안내의 추가분", [cv(max(a_, 0)), cv(max(b_, 0))], ORANGE)],
                         ylab=f"예상 절감액 ({unit})", yfmt=axis_money, H=290,
                         facts={"현재 방식": {"문자 단계": m(S["cur_sms"]), "개별 안내의 추가분": m(a_)}, "제안 방식": {"문자 단계": m(S["new_sms"]), "개별 안내의 추가분": m(b_)}})

    def b_roc():
        y_, p_ = T["y_va"].to_numpy(), np.asarray(D["p_va"], float)
        fpr, tpr, _ = roc_curve(y_, p_)
        at = lambda c_: (float(((p_ >= c_) & (y_ == 0)).sum() / max((y_ == 0).sum(), 1)), float(((p_ >= c_) & (y_ == 1)).sum() / max((y_ == 1).sum(), 1)))
        dots = [(*at(0.5), "cut-off 0.50", INK)] + ([(*at(S["cut"]), f"cut-off {S['cut']:.2f} (비용 최소)", INK)] if abs(S["cut"] - 0.5) > 1e-9 else [])
        return plot_line(f"최종 모형 {chosen_name}의 ROC 곡선과 cut-off 위치 (검증용 {num(len(y_))}명)", [(chosen_name, fpr, tpr, BLUE)], xlab="1 - 특이도 (정상 고객을 연체로 잘못 본 비율)",
                         ylab="민감도 (연체 고객을 찾아낸 비율)", yr=(0, 1), diag=True, dots=dots, H=300, ai=False)

    def b_psitab():
        if not month:
            return None
        return dict(type="table", title=f"분포 변화 점검: 변수별 PSI 전체 (판정: {month['verdict']})", head=["변수", "PSI", "판정"],
                    rows=[[str(r["변수"]), f"{float(r['PSI']):.2f}", str(r["판정"])] for _, r in month["psi"].iterrows()], align="lrl")

    for sec_id_, key_, make_ in [("data", "d_desc", b_desc), ("explore", "e_vars", b_vars), ("explore", "e_pick", b_pick), ("explore", "e_draw", b_draw), ("prep", "p_na", b_na), ("prep", "p_out", b_out),
                                 ("model", "m_depth", b_depth), ("model", "m_tried", b_tried), ("strategy", "s_stage", b_stage), ("strategy", "s_roc", b_roc), ("month", "o_psitab", b_psitab)]:
        add(sec_id_, key_, make_)

    # 체크하지 않은 항목은 뺀다. 표 전체(엑셀)를 만들 때 쓰도록 모든 블록은 따로 남겨 둠
    all_blocks = [b_ for s_ in sec for b_ in s_["blocks"]]
    for s_ in sec:
        s_["blocks"] = [b_ for b_ in s_["blocks"] if picks.get(b_["key"], True)]
        on = {b_["key"] for b_ in s_["blocks"]}
        s_["read"] = "" if (s_["id"] == "month" and not month) else " ".join(t_ for ks_, t_ in READS[s_["id"]] if ks_ is None or any(k_ in on for k_ in ks_))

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
                sections=sec, notes=notes, v=v, all_blocks=all_blocks, skipped=skipped)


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
    mods = v["models"]
    cmp_txt = ("평가용 AUC는 " + ", ".join(f"{x['name']} {x['auc_te']:.4f}" for x in mods) + "입니다. "
               "모형을 고른 기준인 검증용 예상 절감액은 " + ", ".join(f"{x['name']} {m(x['save'])}" for x in mods) + "입니다.")
    final_txt = f"최종 모형으로는 {josa(v['chosen'], '을', '를')} 골랐고, 선택 이유는 '{v['why']}'입니다."
    summary = [
        f"분석한 고객 {num(v['n_used'])}명 중 다음 달 연체 고객은 {num(v['n_pos'])}명({pct(v['rate'])})입니다. 학습용 {num(v['n_tr'])}명, 검증용 {num(v['n_va'])}명, 평가용 {num(v['n_te'])}명으로 나눴습니다.",
        "지금은 연체가 아니어서 현재 방식에서는 빠지는 고객 중에도 위험한 집단이 있습니다. " + seg_txt,
        "세 모형의 평가용 AUC는 " + ", ".join(f"{x['name']} {x['auc_te']:.4f}" for x in mods) + f"입니다. {final_txt}",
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
        "model": f"로지스틱 회귀, 의사결정나무, 신경망을 같은 조건에서 학습했습니다. {cmp_txt} {final_txt} "
                 f"평가용에서 cut-off 0.50일 때 최종 모형이 연체 고객 중 찾아낸 비율(민감도)은 {v['te_recall']:.2f}, 정확도는 {v['te_acc']:.2f}입니다. 이때 실제 연체 고객 {num(v['cm_tp'] + v['cm_fn'])}명 중 {num(v['cm_tp'])}명을 찾았고 {num(v['cm_fn'])}명을 놓쳤습니다. cut-off를 낮추면 더 많은 연체 고객을 찾습니다.",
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
    return dict(headline=headline, summary=summary, sections=sections, actions=actions, ai=False,
                cmp=cmp_txt, final=final_txt, chosen=v["chosen"], model_names=[x["name"] for x in mods])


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
            elif b["type"] == "plot" and b.get("facts"):
                blocks[b["title"]] = b["facts"]               # 그래프는 그림 대신 그 그래프의 숫자(집계값)만 보냄
        out["단계별 결과"][s["id"] + " · " + s["title"]] = blocks
    for key in ("overview", "highlight", "triggers", "watch"):
        b = doc[key]
        out[b["title"]] = [dict(zip(b["head"], r)) for r in b["rows"]]
    v = doc["v"]
    out["모형 비교"] = {x["name"]: {"검증용 AUC": f"{x['auc_va']:.4f}", "평가용 AUC": f"{x['auc_te']:.4f}", "검증용 예상 절감액": v["m"](x["save"]), "최종 선택": "예" if x["chosen"] else "아니오"} for x in v["models"]}
    out["최종 모형"] = v["chosen"]
    out["최종 모형 선택 이유"] = v["why"]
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
        "11. 서로 다른 줄의 숫자를 빼거나 더해 설명하지 않습니다. 한 문장에는 표의 한 줄에서 나온 숫자만 쓰되, 같은 지표를 모형별로 나란히 적는 문장은 괜찮습니다. 분할 비율은 표에 적힌 표기 그대로 씁니다.\n"
        "12. summary의 한 문장과 sections의 model에서는 [모형 비교]의 세 모형(로지스틱 회귀, 의사결정나무, 신경망) 이름을 모두 적어 평가용 AUC와 검증용 예상 절감액을 짧게 비교한 다음, 최종 모형과 선택 이유를 말합니다. "
        "선택 이유는 [최종 모형 선택 이유]에 적힌 내용만 씁니다. 최종 모형이 아닌 모형을 더 낫다고 평가하지 않습니다.\n"
        "13. sections의 각 해석은 그 단계의 표와 그래프에서 나온 결과가 이 데이터에서 무엇을 뜻하는지 풀어 씁니다. 용어의 뜻이나 그래프 보는 방법은 따로 적혀 있으므로 되풀이하지 않습니다.\n"
        "14. 표의 칸 이름과 값을 그대로 이어 붙이지 말고 자연스러운 문장으로 씁니다. 한 부분 안에서 같은 숫자를 두 번 말하지 않습니다. "
        "값을 채운 고객이 0명이면 결측치를 '채웠다'고 쓰지 말고 빈칸이 없어 채운 값이 없다고 씁니다. 이번 달 파일의 고객 수를 '명단 인원'이라고 부르지 않습니다.\n"
        "15. 아래 JSON 형식으로만 답합니다. 다른 글은 붙이지 않습니다.\n\n"
        "[답 형식]\n"
        '{"headline": "가장 중요한 결론 한 문장",\n'
        ' "summary": ["핵심 요약 문장 3~4개"],\n'
        ' "sections": {"data": "데이터 현황 해석 3~4문장", "explore": "데이터 탐색 해석 3~5문장", "prep": "전처리·변수·가정 해석 3~4문장",\n'
        '              "model": "세 모형 비교와 최종 모형 해석 4~5문장", "strategy": "cut-off와 전략 비교 해석 4~5문장", "month": "이번 달 관리 명단 해석 3~4문장"},\n'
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
    mods = doc["v"].get("models") or []
    named = [x for x in mods if x["name"].split()[0] in sent]
    if len(named) == 1 and len(mods) > 1:                    # 한 모형만 가리켜 '가장 높다/낮다'고 한 문장은 표와 맞아야 함
        for word, pick in (("가장 높|가장 큽|가장 크|가장 많|가장 좋|가장 우수", max), ("가장 낮|가장 작|가장 적", min)):
            if not re.search(word, sent):
                continue
            if "절감액" in sent:
                ok = {pick(mods, key=lambda x: x["save"])["name"]}
            elif "AUC" in sent:
                ok = ({pick(mods, key=lambda x: x["auc_va"])["name"]} if "평가용" not in sent else set()) | ({pick(mods, key=lambda x: x["auc_te"])["name"]} if "검증용" not in sent else set())
            else:
                continue
            if named[0]["name"] not in ok:
                return "모형 비교가 표와 다름"
    chosen = doc["v"]["chosen"]
    if ("최종" in sent or "골랐" in sent or "선택" in sent) and not any(mn in sent for mn in _MODELS if mn in chosen) and any(mn in sent for mn in _MODELS if mn not in chosen):
        return "최종 모형이 다름"
    if doc["v"].get("filled", 1) == 0 and re.search(r"결측|빈칸|비어", sent) and re.search(r"채웠|채워 넣|대체했|메웠", sent) and not re.search(r"없|않|0\s*명|0\s*칸", sent):
        return "빈칸이 없는데 채웠다고 함"                     # 채우는 방법만 정했고 실제로 채운 값은 없음
    if " / " in sent or re.search(r"명단\s*[\d,]+\s*명\s*중", sent):
        return "표와 다른 표현"                               # 표의 칸을 그대로 이어 붙였거나, 올린 파일 인원을 명단 인원처럼 씀
    cnt = re.findall(r"(?<![\d,.])(\d[\d,]{2,})\s*명", sent)
    if len(cnt) != len(set(cnt)) and "," not in re.sub(r"\d[\d,]*", "", sent) and not re.search(r"각각|모두|똑같|같은|와 |과 ", sent):
        return "같은 인원을 되풀이"                           # 'N명을 … N명으로' 같은 겹말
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
        keep, seen = [], set()
        for sent in _split(txt):
            sent = re.sub(r"(?<=[%명개배원$\d])(이고|이며)(?=[가-힣])", r"\1 ", sent)      # '50.60%이고지금' 같은 붙여 쓰기 바로잡기
            why = check_sentence(sent, units, doc)
            nums = {_norm(n) for n, _ in _NUM_UNIT.findall(sent) if sum(ch.isdigit() for ch in n) >= 4}
            if not why and len(nums) >= 2 and nums <= seen:
                why = "앞 문장의 숫자만 되풀이"                 # 같은 부분에서 이미 말한 숫자만 다시 늘어놓은 문장
            if why:
                dropped.append((name, why, sent))
            else:
                keep.append(sent); seen |= nums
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
    names = fallback.get("model_names") or []
    if len(names) > 1:
        has = lambda t: all(n in t for n in names)
        if not has(secs["model"]):                            # 세 모형 비교가 빠졌으면 기본 문장의 비교를 앞에 붙임
            secs["model"] = fallback["cmp"] + " " + secs["model"]
        if fallback["chosen"] not in secs["model"] or not re.search("최종|골랐|선택", secs["model"]):
            secs["model"] += " " + fallback["final"]
        summ2 = list(out["summary"])
        if not any(has(x) for x in summ2):                    # 분석 의견에도 비교 문장 하나
            i = next((i for i, x in enumerate(summ2) if fallback["chosen"] in x and re.search("최종|골랐|선택", x)), None)
            if i is None:
                summ2.insert(min(2, len(summ2)), fallback["summary"][2])
            else:
                summ2[i] = fallback["summary"][2]
            out["summary"] = summ2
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

    shown = {b["key"] for s in doc["sections"] for b in s["blocks"]}

    def add(sheet, title, step, df, kinds=None, body=False):
        """body = 본문에 이미 있는 표(부록에서 뺌). 항목 키를 주면 그 항목이 본문에 있을 때만 True"""
        body = (body in shown) if isinstance(body, str) else body
        out.append(dict(sheet=sheet, title=title, step=step, df=df.reset_index(drop=True), kinds=kinds or {}, body=body, money_fmt=money_fmt))

    def from_block(sec_id, prefix):
        b = next(b for b in doc["all_blocks"] if b.get("title", "").startswith(prefix))
        return pd.DataFrame(b["rows"], columns=b.get("head") or ["항목", "값"])

    add("1 데이터 분할", f"데이터 분할 (학습 : 검증 : 평가 = {v['split']}, 층화 추출)", "1단계",
        pd.DataFrame([[nm, role, len(yy), int(yy.sum()), float(yy.mean())] for nm, role, yy in
                      [("학습용(Train)", "모형 학습, 탐색, 전처리 값 계산", T["y_tr"]), ("검증용(Valid)", "모형·설정·cut-off 선택", T["y_va"]), ("평가용(Test)", "마지막에 한 번만 확인", T["y_te"])]],
                     columns=["세트", "역할", "고객 수", "연체 고객", "연체율"]), {"고객 수": "int", "연체 고객": "int", "연체율": "pct"}, body="d_split")

    ov = core.var_overview(T["R_tr"], F, setup["features"])
    ov["정답과의 상관계수"] = ov["변수"].map(v["corr"])
    add("2 변수 목록", f"모형에 넣은 변수 {len(setup['features'])}개 (학습용 기준)", "2~3단계", ov,
        {"결측 수": "int", "결측 비율": "pct", "고유값 수": "int", "정답과의 상관계수": "f2"}, body="e_vars")
    add("2 연체 개월별 연체율", "최근 달 연체 개월별 다음 달 연체율 (학습용)", "2단계", v["pay0"][["구간", "고객 수", "연체율"]].rename(columns={"구간": "최근 달 연체 개월"}),
        {"고객 수": "int", "연체율": "pct"})
    add("2 주목할 고객군", "주목할 고객군: 지금은 연체가 아닌데 연체율이 높은 집단 (학습용)", "2단계", pd.DataFrame(v["seg"]),
        {"고객 수": "int", "연체율": "pct", "지금 정상인 고객 평균 대비": "f2"}, body="e_seg")
    add("3 전처리 요약", "전처리 요약 (대체값·평균·표준편차는 학습용에서만 계산)", "3단계", from_block("prep", "전처리 요약"), body="p_sum")
    add("3 비용 효과 가정", "비용·효과 가정", "3단계", from_block("prep", "비용·효과 가정"), body="p_cost")

    sm = D["summary"].copy()
    sm["평가용 AUC"] = sm["key"].map(v["auc_te"])
    sm["검증용 예상 절감액"] = conv(sm["검증용 예상 절감액"])
    sm["선택"] = np.where(sm["key"] == D["chosen"], "최종 선택", "")
    add("4 세 모형 비교", f"세 모형 비교 (선택은 검증용으로만, 금액 단위: {unit})", "4단계",
        sm[["모형", "선택 설정", "검증용 AUC", "평가용 AUC", "검증용 예상 절감액", "선택"]].rename(columns={"검증용 예상 절감액": f"검증용 예상 절감액({unit})"}),
        {"검증용 AUC": "f4", "평가용 AUC": "f4", f"검증용 예상 절감액({unit})": "money"}, body="m_cmp")
    met = {c: "f2" for c in ["정확도", "정밀도", "민감도(재현율)", "재현율(민감도)", "특이도", "F1"]} | {"AUC": "f4"}
    add("4 모형별 성과", "세 모형의 학습용·평가용 성과 (cut-off 0.50)", "4단계", D["perf"], met, body="m_perf")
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
        {c: "int" for c in keys[:3]} | {f"{c}({unit})": "money" for c in keys[3:]}, body="s_cmp")
    rows = [[f"고객의 {pc:g}%", kk, conv(a), conv(b), conv(d)] for pc, kk, a, b, d, _ in S["cap"]]
    add("5 안내 인원별 절감액", "개별 안내 가능 인원이 달라지면 (평가용, 예상 절감액)", "5단계",
        pd.DataFrame(rows, columns=["개별 안내 한도", "개별 안내 가능 인원", f"현재 방식({unit})", f"제안 방식({unit})", f"차이({unit})"]),
        {"개별 안내 가능 인원": "int", f"현재 방식({unit})": "money", f"제안 방식({unit})": "money", f"차이({unit})": "money"}, body="s_cap")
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
        add("6 분포 변화 점검", f"분포 변화 점검 (PSI, 판정: {mo['verdict']})", "6단계", mo["psi"], {"PSI": "f2"}, body="o_psitab")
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
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 18px;align-items:start}.grid .wide{grid-column:1/-1}.grid>div,.pair{break-inside:avoid}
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
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0 0;align-items:stretch}.pair.one{grid-template-columns:1fr}
.cmt,.read{padding:9px 13px;border-radius:6px;background:#f3f6f9;border:1px solid #e1e8ef}
.read{background:#fbfdff;border:1px dashed #b9d9f3;color:#3b4a59}
.cmt b,.read b{display:block;color:#1f6fb5;margin-bottom:3px}.read b{color:#16324a}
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
@media (max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.two,.grid,.act,.rs,.pair{grid-template-columns:1fr}.top{flex-direction:column}.meta{text-align:left}}
"""


def _svg_hbar(b: dict) -> str:
    """가로 막대 그래프(SVG). 이름은 막대 위, 값은 막대 끝에 글자로 적어 색에만 기대지 않게 함"""
    items = b["items"]
    refs = b.get("refs") or ([b["ref"]] if b.get("ref") else [])
    vmax = max([it[1] for it in items] + [r[0] for r in refs] + [1e-9])
    W, row, pad_r = 460, 34, 150
    H = row * len(items) + 6 + 14 * len(refs)
    bar_w = W - pad_r
    out = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='{esc(b['title'])}'>"]
    halo = " paint-order='stroke' stroke='#fff' stroke-width='3' stroke-linejoin='round'"
    for j, (rv, rl) in enumerate(refs):                       # 기준선: 선은 점선, 이름은 그래프 아래에 한 줄씩. 글자보다 먼저 그려 글자 뒤에 놓음
        x = bar_w * rv / vmax
        y2 = row * len(items) + 14 * j + 3
        left = x + 4 + _tw(rl, 10.5) > W
        out.append(f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{y2}' stroke='#98a3af' stroke-dasharray='4 3'/>")
        out.append(f"<text x='{x - 4 if left else x + 4:.1f}' y='{y2 + 11}' font-size='10.5' fill='#5d6b79' text-anchor='{'end' if left else 'start'}'>{esc(rl)}</text>")
    for i, it in enumerate(items):
        y = i * row
        w = max(2.0, bar_w * it[1] / vmax)
        color = it[3] if len(it) > 3 else b.get("color", BLUE)
        out.append(f"<text x='0' y='{y + 11}' font-size='11' fill='#3b4a59'{halo}>{esc(it[0])}</text>")
        out.append(f"<rect x='0' y='{y + 15}' width='{w:.1f}' height='12' rx='3' fill='{color}'><title>{esc(it[0])}: {esc(it[2])}</title></rect>")
        out.append(f"<text x='{w + 6:.1f}' y='{y + 25}' font-size='11' font-weight='700' fill='#16324a'{halo}>{esc(it[2])}</text>")
    out.append("</svg>")
    return "".join(out)


def _svg_plot(b: dict) -> str:
    """그림 조각 목록을 SVG로 그린다. 막대·칸·선 위의 자리에 마우스를 올리면 값이 보인다"""
    out = [f"<svg viewBox='0 0 {b['W']} {b['H']:.0f}' width='100%' role='img' aria-label='{esc(b['title'])}'>"]
    hits = []
    for q in b["prims"]:
        k = q[0]
        if k == "line":
            _, x1, y1, x2, y2, c, w, dash = q
            out.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{c}' stroke-width='{w}'" + (" stroke-dasharray='4 3'" if dash else "") + "/>")
        elif k == "poly":
            _, pts, c, w = q
            out.append(f"<polyline points='{' '.join(f'{x},{y}' for x, y in pts)}' fill='none' stroke='{c}' stroke-width='{w}' stroke-linejoin='round' stroke-linecap='round'/>")
        elif k == "bar":                                      # 위쪽만 둥근 세로 막대(아래는 기준선에 붙음)
            _, x, y, w, h, c, t = q
            r = min(4.0, w / 2, h)
            out.append(f"<path d='M{x:.1f},{y + h:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}H{x + w - r:.1f}Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y + h:.1f}Z' fill='{c}'><title>{esc(t)}</title></path>")
        elif k == "rect":
            _, x, y, w, h, c, t = q
            out.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='2' fill='{c}'>" + (f"<title>{esc(t)}</title>" if t else "") + "</rect>")
        elif k == "dot":
            out.append(f"<circle cx='{q[1]:.1f}' cy='{q[2]:.1f}' r='{q[3]}' fill='{q[4]}' stroke='#fff' stroke-width='2'/>")
        elif k == "pt":
            out.append(f"<circle cx='{q[1]}' cy='{q[2]}' r='{q[3]}' fill='{q[4]}' fill-opacity='.5'/>")
        elif k == "hit":
            hits.append(f"<circle cx='{q[1]:.1f}' cy='{q[2]:.1f}' r='7' fill='transparent'><title>{esc(q[3])}</title></circle>")
        elif k == "text":
            _, x, y, t, size, c, anchor, bold = q
            out.append(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{c}' text-anchor='{anchor}'" + (" font-weight='700'" if bold else "") + f">{esc(t)}</text>")
    return "".join(out + hits) + "</svg>"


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
    elif b["type"] == "plot":
        body = _svg_plot(b)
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
        read = f"<div class='read'><b>읽는 법</b>{esc(s['read'])}</div>" if s.get("read") else ""
        secs += (f"<section style='break-inside:auto'><h2><span class='no'>{esc(s['no'])}</span>{esc(s['title'])}<span class='en'>{esc(s['en'])}</span><span class='step'>{esc(s['step'])}</span></h2>"
                 + (f"<div class='grid'>{blocks}</div>" if blocks else "")
                 + f"<div class='pair{'' if read else ' one'}'>{read}<div class='cmt'><b>해석</b>{esc(text['sections'].get(s['id'], ''))}</div></div></section>")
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
        refs = b.get("refs") or ([b["ref"]] if b.get("ref") else [])
        vmax = max([it[1] for it in items] + [r[0] for r in refs] + [1e-9])
        bw = 110
        need(len(items) * 8.2 + 4 + 4.5 * len(refs))
        y_top = pdf.get_y()
        for it in items:
            y = pdf.get_y()
            font("", 7.4, "#3b4a59"); pdf.set_xy(L, y); pdf.cell(60, 3.6, str(it[0]))
            w = max(0.8, bw * it[1] / vmax)
            pdf.set_fill_color(*_rgb(it[3] if len(it) > 3 else b.get("color", BLUE)))
            pdf.rect(L, y + 3.9, w, 3.0, style="F", round_corners=True, corner_radius=0.8)
            font("B", 7.4, INK); pdf.set_xy(L + w + 1.5, y + 3.4); pdf.cell(70, 4, str(it[2]))
            pdf.set_y(y + 8.2)
        for rv, rl in refs:
            x = L + bw * rv / vmax
            pdf.set_draw_color(*_rgb("#98a3af")); pdf.set_line_width(0.2); pdf.set_dash_pattern(dash=1, gap=0.8); pdf.line(x, y_top, x, pdf.get_y() + 0.5); pdf.set_dash_pattern()
            font("", 7, "#5d6b79"); pdf.set_xy(x + 1, pdf.get_y()); pdf.cell(60, 3.6, rl); pdf.ln(4.2)
        pdf.ln(1.5)

    def plot_w(b):
        return W if b.get("wide") else 116

    def plot(b):
        """그림 조각 목록을 PDF에 그린다(HTML과 같은 그래프). 1px = k mm"""
        w = plot_w(b)
        k = w / b["W"]
        need(b["H"] * k + 3)
        y_top = pdf.get_y() + 1
        X, Y = (lambda v: L + v * k), (lambda v: y_top + v * k)
        for q in b["prims"]:
            kind = q[0]
            if kind == "line":
                _, x1, y1, x2, y2, c, lw, dash = q
                pdf.set_draw_color(*_rgb(c)); pdf.set_line_width(max(0.12, lw * k * 0.8))
                if dash:
                    pdf.set_dash_pattern(dash=1, gap=0.8)
                pdf.line(X(x1), Y(y1), X(x2), Y(y2))
                if dash:
                    pdf.set_dash_pattern()
            elif kind == "poly":
                _, pts, c, lw = q
                pdf.set_draw_color(*_rgb(c)); pdf.set_line_width(lw * k)
                pdf.polyline([(X(a_), Y(b_)) for a_, b_ in pts])
            elif kind == "bar":
                _, x, y, bw_, bh, c, _t = q
                pdf.set_fill_color(*_rgb(c))
                r = min(4 * k, bw_ * k / 2, bh * k)
                if r > 0.15:
                    pdf.rect(X(x), Y(y), bw_ * k, bh * k, style="F", round_corners=("TOP_LEFT", "TOP_RIGHT"), corner_radius=r)
                else:
                    pdf.rect(X(x), Y(y), bw_ * k, bh * k, style="F")
            elif kind == "rect":
                _, x, y, bw_, bh, c, _t = q
                pdf.set_fill_color(*_rgb(c)); pdf.rect(X(x), Y(y), bw_ * k, bh * k, style="F")
            elif kind in ("dot", "pt"):
                _, x, y, r, c = q
                if kind == "dot":
                    pdf.set_fill_color(255, 255, 255); pdf.ellipse(X(x - r - 2), Y(y - r - 2), (r + 2) * 2 * k, (r + 2) * 2 * k, style="F")
                pdf.set_fill_color(*_rgb(c)); pdf.ellipse(X(x - r), Y(y - r), r * 2 * k, r * 2 * k, style="F")
            elif kind == "text":
                _, x, y, t_, size, c, anchor, bold = q
                font("B" if bold else "", size * k / 0.3528, c)
                sw = pdf.get_string_width(str(t_))
                pdf.text(X(x) - (sw if anchor == "end" else sw / 2 if anchor == "middle" else 0), Y(y), str(t_))
        pdf.set_line_width(0.2)
        pdf.set_y(y_top + b["H"] * k + 2.5)

    def pair(read, txt):
        """단계 끝의 [읽는 법 | 해석]. 읽는 법이 없으면 해석만 한 칸으로"""
        boxes = ([("읽는 법", read, "#fbfdff", "#b9d9f3", INK)] if read else []) + [("해석", txt, "#f3f6f9", "#e1e8ef", "#1f6fb5")]
        bw_ = (W - 4 * (len(boxes) - 1)) / len(boxes)
        hh = max(height_of(t_, bw_ - 8, 8.1, "", 4.3) for _, t_, *_ in boxes) + 10.5
        pdf.ln(1.5)
        need(hh + 2)
        y = pdf.get_y()
        for i, (label, t_, bg, line_c, label_c) in enumerate(boxes):
            x = L + i * (bw_ + 4)
            pdf.set_fill_color(*_rgb(bg)); pdf.set_draw_color(*_rgb(line_c)); pdf.set_line_width(0.2)
            pdf.rect(x, y, bw_, hh, style="DF", round_corners=True, corner_radius=1.2)
            pdf.set_xy(x + 4, y + 2.5); font("B", 8.3, label_c); pdf.cell(20, 4.4, label)
            pdf.set_xy(x + 4, y + 7.4); font("", 8.1, "#1f2d3a")
            pdf.multi_cell(bw_ - 8, 4.3, t_, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT, wrapmode="WORD")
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
    def first_h(b0):
        return (min(len(b0["rows"]) + 1, 13) * 6.2 + 8 if b0["type"] in ("table", "kv") else len(b0["items"]) * 8.2 + 14 if b0["type"] == "hbar"
                else b0["H"] * plot_w(b0) / b0["W"] + 10 if b0["type"] == "plot" else 14)

    for s in doc["sections"]:
        need(16 + (first_h(s["blocks"][0]) if s["blocks"] else 30))   # 단계 제목만 쪽 끝에 남지 않게, 첫 블록이 들어갈 자리까지 확인
        h2(s["no"], s["title"], s["en"], s["step"])
        for b in s["blocks"]:
            if b.get("title"):
                rows_h = ((len(b["rows"]) + 1) * 6.2 + 3 if b["type"] == "table" and len(b["rows"]) <= 12 else b["H"] * plot_w(b) / b["W"] + 3 if b["type"] == "plot"
                          else len(b["items"]) * 8.2 + 6 if b["type"] == "hbar" and len(b["items"]) <= 12 else 8)    # 제목만 쪽 끝에 남지 않게
                need(rows_h + 6); block_title(b["title"])
            if b["type"] == "kv":
                kv_table(b["rows"]); pdf.ln(2)
            elif b["type"] == "table":
                table(b)
            elif b["type"] == "hbar":
                hbar(b)
            elif b["type"] == "plot":
                plot(b)
            elif b["type"] == "tags":
                para(" · ".join(b["items"]), size=7.8, color="#2a6fa8"); pdf.ln(1.5)
            else:
                para(b["text"], size=8.2, color="#3b4a59"); pdf.ln(1.5)
        pair(s.get("read", ""), text["sections"].get(s["id"], ""))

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

