"""
연체 예방 우선관리 - 분석 엔진 (engine.py)

웹앱(app.py)이 쓰는 분석 함수 모음. 분석 검증 노트북(연체예방_분석검증.ipynb)에서
단계별로 의논해 정한 내용을 그대로 함수로 옮겼다. 노트북과 앱의 수치가 같아야 하므로
분할·전처리·모형·비용 계산 방식은 노트북과 동일하다.

[분석 흐름]
 1 문제·목표 정의 → 2 데이터 이해 → 3 분할(6:2:2, 층화 추출) → 4 학습용 탐색·변수 선정(14개)
 → 5 전처리(학습용에서만 값 학습) → 6 학습·검증·튜닝 → 7 평가용 성과 평가 → 8 전략

[웹앱에서 사용자가 바꿀 수 있는 것] 분할 비율과 입력 변수. 기본값은 노트북에서 정한 값(6:2:2, 14개)이라
 기본값으로 실행하면 노트북과 같은 숫자가 나온다. 바꾸면 같은 절차로 처음부터 다시 계산한다.

[정답] 1 = 다음 달 연체(결제 불이행) 발생, 0 = 정상 납부
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42                                # 난수 고정 → 다시 돌려도 같은 결과
DEFAULT_TARGET = "default payment next month"    # 정답 열 기본 이름

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]   # 상환상태: 최근 달 ~ 5개월 전
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]                   # 청구액: 최근 달 ~ 5개월 전
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]                    # 상환액: 최근 달 ~ 5개월 전
RAW_NEED = ["LIMIT_BAL"] + PAY + BILL + PAID                    # 분석에 필요한 원본 열 19개
ID_LIKE = ["ID", "id", "고객번호"]

# 4장에서 확정한 입력 변수 14개 (원본 23개 + 파생 후보 10개 = 33개 중 선정)
FEATURES = ["LIMIT_BAL", "PAY_0", "PAY_2", "MAX_DELAY", "RECENT_WORSE", "BILL_AMT1", "UTIL",
            "OVER_LIMIT_N", "BILL_TREND", "PAY_AMT1", "PAY_RATIO", "PAY_RATIO6", "NOPAY_N", "INACTIVE"]

# 사용자가 넣고 뺄 수 있는 후보: 원본 23개 + 파생 9개 = 32개 (FEATURES 14개가 추천 기본값)
DEMOG = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]                 # 인구통계 변수(추천에서 제외한 변수)
NOMINAL = ["SEX", "EDUCATION", "MARRIAGE"]                      # 순서가 없는 코드 → 넣을 때는 원-핫 인코딩
DERIVED = ["MAX_DELAY", "RECENT_WORSE", "UTIL", "OVER_LIMIT_N", "BILL_TREND", "PAY_RATIO", "PAY_RATIO6", "NOPAY_N", "INACTIVE"]
ORIGINAL = ["LIMIT_BAL"] + DEMOG + PAY + BILL + PAID            # 원본 설명 변수 23개
CANDIDATES = ORIGINAL + DERIVED
VALUE_NAMES = {"SEX": {1: "남", 2: "여"}, "EDUCATION": {1: "대학원", 2: "대학", 3: "고교", 4: "기타"},
               "MARRIAGE": {1: "기혼", 2: "미혼", 3: "기타"}}

KOR = {
    "LIMIT_BAL": "신용한도", "PAY_0": "최근 달 연체 개월", "PAY_2": "1개월 전 연체 개월",
    "MAX_DELAY": "최근 6개월 최장 연체 개월", "RECENT_WORSE": "상환상태 악화폭(최근 달−2개월 전)",
    "BILL_AMT1": "최근 청구액", "UTIL": "한도 사용률(최근 청구액÷한도)",
    "OVER_LIMIT_N": "한도 초과 달 수", "BILL_TREND": "청구액 증가폭(한도 대비)",
    "PAY_AMT1": "최근 상환액", "PAY_RATIO": "최근 상환 비율", "PAY_RATIO6": "6개월 누적 상환 비율",
    "NOPAY_N": "무상환 달 수", "INACTIVE": "6개월 미사용 여부",
    "SEX": "성별", "EDUCATION": "학력", "MARRIAGE": "결혼 여부", "AGE": "나이",
    **{f"PAY_{i}": f"{i - 1}개월 전 연체 개월" for i in range(3, 7)},
    **{f"BILL_AMT{i}": f"{i - 1}개월 전 청구액" for i in range(2, 7)},
    **{f"PAY_AMT{i}": f"{i - 1}개월 전 상환액" for i in range(2, 7)},
}
# 명단의 '주요 사유'에 쓰는 짧은 이름
KOR_SHORT = {"MAX_DELAY": "최장 연체 개월", "RECENT_WORSE": "상환상태 악화폭", "UTIL": "한도 사용률", "BILL_TREND": "청구액 증가폭"}
MODEL_NAMES = {"logit": "로지스틱 회귀(기준 모형)", "tree": "의사결정나무", "mlp": "신경망(MLP)"}


def kor(c: str) -> str:
    if "=" in c:                                   # 원-핫 인코딩으로 생긴 열. 예: EDUCATION=2 → 학력: 대학
        f, v = c.split("=")
        return f"{KOR.get(f, f)}: {VALUE_NAMES.get(f, {}).get(int(float(v)), v)}"
    return KOR.get(c, c)


# ══════════════════════════════════════════════════════════════
# 1. 불러오기
# ══════════════════════════════════════════════════════════════
def load_table(file) -> pd.DataFrame:
    """CSV·XLSX·XLS 읽기. UCI 원본 xls는 첫 줄이 X1..X23이라 둘째 줄을 열 이름으로 쓴다."""
    name = getattr(file, "name", str(file)).lower()
    if name.endswith((".xls", ".xlsx")):
        df = pd.read_excel(file)
        if "X1" in df.columns and "Y" in df.columns:
            if hasattr(file, "seek"):
                file.seek(0)
            df = pd.read_excel(file, header=1)
    else:
        try:
            df = pd.read_csv(file)
        except UnicodeDecodeError:          # 엑셀에서 저장한 한글 CSV 대비
            file.seek(0)
            df = pd.read_csv(file, encoding="cp949")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_target(df: pd.DataFrame) -> str | None:
    for c in [DEFAULT_TARGET, "default.payment.next.month", "Y", "target", "연체여부"]:
        if c in df.columns:
            return c
    return None


def missing_columns(df: pd.DataFrame) -> list[str]:
    """필요한 원본 열 중 파일에 없는 열."""
    return [c for c in RAW_NEED if c not in df.columns]


# ══════════════════════════════════════════════════════════════
# 2. 행 단위 정리 (데이터에서 배우는 값이 없는 규칙 → 분할 전에 적용해도 누수 없음)
# ══════════════════════════════════════════════════════════════
def clean_rows(df: pd.DataFrame, target: str | None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """반환: (분석 대상, 정보 부족 고객, 기록)
    - 정답이 0/1이 아닌 행은 삭제
    - 고객번호만 다르고 값이 같은 행은 삭제하지 않음(나의 판단: 고객번호가 다르면 다른 고객)
    - 핵심 열(상환상태 6개 + 청구액 6개) 중 절반 이상이 비어 있으면 '정보 부족'으로 따로 분리
      (추측으로 채운 값으로 연락 순서를 정하면 안 되기 때문)"""
    log, out = [], df.copy()
    for c in RAW_NEED + [d for d in DEMOG if d in out.columns]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "EDUCATION" in out.columns:                 # 설명서에 없는 값 0·5·6은 '기타(4)'로 묶음(노트북 2-4)
        out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in out.columns:                  # 설명서에 없는 값 0은 '기타(3)'로 묶음
        out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    if target is not None:
        n0 = len(out)
        out = out[pd.to_numeric(out[target], errors="coerce").isin([0, 1])].copy()
        out[target] = out[target].astype(int)
        if len(out) != n0:
            log.append(f"정답 열이 0/1이 아닌 행 {n0 - len(out):,}개 삭제 ({n0:,} → {len(out):,})")
    core_na = out[PAY + BILL].isna().sum(axis=1)
    lack = out[core_na >= 6].copy()
    lack["비어 있는 핵심 항목 수"] = core_na[core_na >= 6]
    out = out[core_na < 6].copy()
    if len(lack):
        log.append(f"핵심 열 절반 이상이 비어 있는 '정보 부족' 고객 {len(lack):,}명 분리 (확률 계산 제외)")
    return out, lack, log


# ══════════════════════════════════════════════════════════════
# 3. 분할: 층화 추출로 평가용을 먼저 떼고, 남은 데이터를 학습용과 검증용으로 나눔
#    권장(기본) 비율은 학습 60 / 검증 20 / 평가 20. 웹앱에서 사용자가 바꿀 수 있음
# ══════════════════════════════════════════════════════════════
def split_data(df: pd.DataFrame, target: str, test_size: float = 0.20, valid_size: float = 0.20):
    X, y = df.drop(columns=[target]), df[target]
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    valid_in_rest = round(valid_size / (1 - test_size), 10)          # 기본값이면 0.20 ÷ 0.80 = 0.25
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=valid_in_rest, stratify=y_tv, random_state=RANDOM_STATE)
    a, b, c = set(X_tr.index), set(X_va.index), set(X_te.index)
    assert not (a & b) and not (a & c) and not (b & c), "분할 세트끼리 겹치는 행이 있음"
    assert (a | b | c) == set(df.index), "분할 후 합집합이 원래 데이터와 다름"
    for Xp, yp in [(X_tr, y_tr), (X_va, y_va), (X_te, y_te)]:
        assert (Xp.index == yp.index).all(), "X와 y의 순서가 다름"
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# ══════════════════════════════════════════════════════════════
# 4. 전처리: 결측 대체값·표준화 값은 학습용에서만 배운다
# ══════════════════════════════════════════════════════════════
def fit_imputer(X_train: pd.DataFrame) -> dict:
    """변수 특성별 결측 대체값(학습용에서만 계산).
    - 신용한도·청구액·상환액: 중앙값 (금액이 한쪽으로 치우쳐 평균은 고액 고객에게 끌려감)
    - 상환상태: 최빈값 (순서가 있는 코드라 평균은 뜻이 없음)"""
    fill = {c: float(X_train[c].median()) for c in ["LIMIT_BAL"] + BILL + PAID}
    fill.update({c: float(X_train[c].mode().iloc[0]) for c in PAY})
    if "AGE" in X_train.columns and X_train["AGE"].notna().any():
        fill["AGE"] = float(X_train["AGE"].median())
    for c in NOMINAL:                                                # 순서 없는 코드는 최빈값
        if c in X_train.columns and X_train[c].notna().any():
            fill[c] = float(X_train[c].mode().iloc[0])
    return fill


def apply_imputer(X: pd.DataFrame, fill: dict) -> tuple[pd.DataFrame, pd.Series]:
    """대체값 적용. 반환: (채운 표, 고객별 채운 칸 수)."""
    n_filled = X[RAW_NEED].isna().sum(axis=1)
    return X.fillna(value=fill), n_filled


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생변수(고객 한 명의 값만으로 계산 → 다른 고객 정보를 쓰지 않아 누수 없음)."""
    o = df.copy()
    lim = o["LIMIT_BAL"].replace(0, np.nan)
    delay = o[PAY].clip(lower=0)            # -2·-1·0은 모두 '연체 없음(0)'으로 합침 → 연체 개월 수
    o["MAX_DELAY"] = delay.max(axis=1)                              # 6개월 중 가장 길었던 연체
    o["RECENT_WORSE"] = delay["PAY_0"] - delay["PAY_3"]             # 최근 달 − 2개월 전: 나빠지는 방향
    o["UTIL"] = (o["BILL_AMT1"] / lim).fillna(0)                    # 한도 사용률(과납이면 음수 그대로 유지)
    o["OVER_LIMIT_N"] = o[BILL].gt(o["LIMIT_BAL"], axis=0).sum(axis=1)   # 청구액이 한도를 넘은 달 수
    o["BILL_TREND"] = ((o["BILL_AMT1"] - o["BILL_AMT6"]) / lim).fillna(0)  # 빚이 불어나는 속도
    # 상환 비율: 1 = 청구액 전액 이상 상환. 직전 청구액이 0 이하면 '갚을 것이 없음' = 1
    b2 = o["BILL_AMT2"]
    o["PAY_RATIO"] = np.where(b2 <= 0, 1.0, (o["PAY_AMT1"] / b2.where(b2 > 0, 1)).clip(upper=1))
    sb = o[BILL].clip(lower=0).sum(axis=1)
    o["PAY_RATIO6"] = np.where(sb <= 0, 1.0, (o[PAID].sum(axis=1) / sb.where(sb > 0, 1)).clip(upper=1))
    nopay = np.zeros(len(o))
    for i in range(1, 6):                   # i번째 상환액은 그 전달 청구분에 대한 납부
        nopay += ((o[f"PAY_AMT{i}"] == 0) & (o[f"BILL_AMT{i + 1}"] > 0)).astype(int)
    o["NOPAY_N"] = nopay.astype(int)                                # 청구가 있었는데 한 푼도 안 낸 달 수
    o["INACTIVE"] = (o[BILL + PAID] == 0).all(axis=1).astype(int)   # 6개월간 청구·상환 모두 0
    for c in PAY:                           # 원래 코드는 _RAW로 보관(현재 방식 비교·인코딩 설명용), 모형에는 연체 개월 수를 씀
        o[c + "_RAW"] = o[c]
        o[c] = delay[c]
    return o


def design_columns(F_train: pd.DataFrame, features: list[str]) -> tuple[list[str], dict]:
    """모형에 실제로 들어가는 열 이름. 순서 없는 코드(성별·학력·결혼)는 값별 0/1 열로 펼친다(원-핫 인코딩).
    값 목록은 학습용에서만 정하고, 첫 값은 기준으로 두어 열을 만들지 않는다."""
    cols, levels = [], {}
    for f in features:
        if f in NOMINAL:
            levels[f] = sorted(F_train[f].dropna().unique().tolist())
            cols += [f"{f}={int(v)}" for v in levels[f][1:]]
        else:
            cols.append(f)
    return cols, levels


def design(F: pd.DataFrame, features: list[str], levels: dict) -> pd.DataFrame:
    """선택한 변수를 모형 입력 표로 만든다(학습용·검증용·평가용·이번 달 파일에 같은 규칙 적용)."""
    out = {}
    for f in features:
        if f in NOMINAL:
            for v in levels[f][1:]:
                out[f"{f}={int(v)}"] = (F[f] == v).astype(float)
        else:
            out[f] = F[f].astype(float)
    return pd.DataFrame(out, index=F.index)


def exposure_of(df: pd.DataFrame) -> np.ndarray:
    """손실 계산의 기준 금액 = 최근 청구액(과납으로 음수면 0)."""
    return df["BILL_AMT1"].clip(lower=0).to_numpy(dtype=float)


# ══════════════════════════════════════════════════════════════
# 5. 모형 후보 (같은 분할·같은 전처리에서 비교)
# ══════════════════════════════════════════════════════════════
def candidate_grid():
    grid = [("logit", {"C": C}, LogisticRegression(C=C, max_iter=5000)) for C in [0.01, 0.1, 1, 10]]
    for d in [3, 4, 5, 6, 8, 10]:
        for leaf in [50, 100, 200]:
            grid.append(("tree", {"깊이": d, "잎 최소 고객": leaf},
                         DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=RANDOM_STATE)))
    for h in [(8,), (16,), (32,), (32, 16)]:
        for alpha in [1e-4, 1e-2, 1]:
            grid.append(("mlp", {"은닉층": h, "alpha": alpha},
                         MLPClassifier(hidden_layer_sizes=h, alpha=alpha, max_iter=500, early_stopping=True,
                                       random_state=RANDOM_STATE)))
    return grid


def make_estimator(key: str, params: dict):
    """사용자가 직접 고른 설정으로 모형 하나를 만든다(4단계 '직접 조정' 탭)."""
    if key == "logit":
        return LogisticRegression(C=params["C"], max_iter=5000)
    if key == "tree":
        return DecisionTreeClassifier(max_depth=params["깊이"], min_samples_leaf=params["잎 최소 고객"], random_state=RANDOM_STATE)
    return MLPClassifier(hidden_layer_sizes=tuple(params["은닉층"]), alpha=params["alpha"], max_iter=500,
                         early_stopping=True, random_state=RANDOM_STATE)


def fit_custom(P: dict, key: str, params: dict) -> dict:
    """직접 고른 설정으로 학습용에서 학습하고 학습용·검증용 확률을 돌려준다. 평가용은 쓰지 않는다."""
    A_tr, A_va = (P["scaler"].transform(design(P[k], P["features"], P["levels"])) for k in ("F_tr", "F_va"))
    est = make_estimator(key, params).fit(A_tr, P["y_tr"])
    return dict(est=est, p_tr=est.predict_proba(A_tr)[:, 1], p_va=est.predict_proba(A_va)[:, 1])


def fit_models(A_tr, y_tr, A_va, y_va):
    """학습용으로 학습 → 검증용 AUC로 모형별 설정 선택.
    - 로지스틱·신경망: 검증용 AUC가 가장 높은 설정
    - 의사결정나무: 설명 가능성도 기준. 검증용 AUC가 최고값에서 0.005 이내인 설정 중
      가장 얕은 깊이(같으면 잎 최소 고객이 큰 쪽)를 고른다."""
    rows = []
    for key, params, est in candidate_grid():
        est.fit(A_tr, y_tr)
        tr_auc = roc_auc_score(y_tr, est.predict_proba(A_tr)[:, 1])
        va_auc = roc_auc_score(y_va, est.predict_proba(A_va)[:, 1])
        rows.append({"key": key, "모형": MODEL_NAMES[key], "설정": ", ".join(f"{k}={v}" for k, v in params.items()),
                     "학습용 AUC": tr_auc, "검증용 AUC": va_auc, "차이(학습−검증)": tr_auc - va_auc,
                     "_params": params, "_est": est})
    tried = pd.DataFrame(rows)
    best = {}
    for key in ["logit", "tree", "mlp"]:
        g = tried[tried["key"] == key]
        if key == "tree":
            ok = g[g["검증용 AUC"] >= g["검증용 AUC"].max() - 0.005].copy()
            ok["d"] = ok["_params"].map(lambda p: p["깊이"])
            ok["l"] = ok["_params"].map(lambda p: p["잎 최소 고객"])
            row = ok.sort_values(["d", "l"], ascending=[True, False]).iloc[0]
        else:
            row = g.sort_values("검증용 AUC", ascending=False, kind="stable").iloc[0]
        best[key] = row
    return tried, best


# ══════════════════════════════════════════════════════════════
# 6. 성과 지표
# ══════════════════════════════════════════════════════════════
def metrics_at(y, p, cut) -> dict:
    pred = (np.asarray(p) >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"정확도": accuracy_score(y, pred), "정밀도": precision_score(y, pred, zero_division=0),
            "민감도(재현율)": recall_score(y, pred, zero_division=0),
            "특이도": tn / max(tn + fp, 1), "F1": f1_score(y, pred, zero_division=0),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def confusion_df(y, pred) -> pd.DataFrame:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["실제: 정상 납부(0)", "실제: 연체 발생(1)"],
                        columns=["예측: 정상(0) → 개별 안내 안 함", "예측: 연체(1) → 개별 안내"])


# ══════════════════════════════════════════════════════════════
# 7. 비용 가정과 2단계 연락 전략 ("문자는 넓게, 개별 안내는 좁게")
#    금액 단위는 데이터와 같은 단위(예시 데이터는 NT$). 가정값은 공개 자료·해외 연구를 참고한
#    분석용 값이며, 실제 도입 시 협력 금융사 자료에 맞춰 조정할 부분임.
# ══════════════════════════════════════════════════════════════
KRW_PER_UNIT = 40.6          # 1 NT$ ≈ 40.6원 (2026년 12월 기준 약 40.55원, 계산용 고정값)
DEFAULT_COST = dict(
    sms_cost=30 / KRW_PER_UNIT,     # 문자 1건 30원 (삼성SDS 기업 요금표 LMS 최저 27.1~29.6원 참고)
    call_cost=1500 / KRW_PER_UNIT,  # 담당자 개별 안내 1명 1,500원 (5분 × 시간당 18,000원 가정)
    loss_rate=0.09,          # 연체 시 손실률: 1개월 연체 → '요주의' 분류로 충당금 1%→10% (추가 9%)
    sms_effect=0.10,         # 문자로 연체를 막는 비율(해외 실험 약 7~14%)
    call_mult=2.0,           # 개별 안내 효과 = 문자의 몇 배(간접 근거 범위 1~4배 안의 가정)
    false_alarm=0.0,         # 정상 고객에게 개별 안내했을 때의 추가 손해(근거 없음 → 0, 조정 가능)
)


def call_effect(c: dict) -> float:
    # 개별 안내 효과 = 문자 효과 × 배수 (직접 지정한 값 call_effect_abs가 있으면 그 값)
    return c.get("call_effect_abs", min(c["sms_effect"] * c["call_mult"], 1.0))


def call_gain(p, e, c) -> np.ndarray:
    """개별 안내를 추가했을 때 고객 1명의 기대 절감액(문자만 보냈을 때 대비)."""
    return p * e * c["loss_rate"] * (call_effect(c) - c["sms_effect"]) - c["call_cost"] - (1 - p) * c["false_alarm"]


def breakeven_prob(e, c) -> np.ndarray:
    """고객별 손익분기 확률: 이 확률 이상이면 개별 안내가 이득. 청구액이 클수록 낮아진다."""
    gain = e * c["loss_rate"] * (call_effect(c) - c["sms_effect"]) + c["false_alarm"]
    return np.where(gain > 0, np.minimum((c["call_cost"] + c["false_alarm"]) / np.maximum(gain, 1e-9), 1.0), 1.0)


def make_plan(p, e, c, capacity: int | None) -> tuple[np.ndarray, np.ndarray]:
    """제안 방식. 반환: (문자 대상, 개별 안내 대상)
    - 문자: 기대 절감액(연체 확률×청구액×손실률×문자 효과)이 문자 비용보다 큰 고객 전부
    - 개별 안내: 추가 기대 절감액이 0보다 큰 고객 중, 큰 순서로 인원 한도까지"""
    sms = p * e * c["loss_rate"] * c["sms_effect"] > c["sms_cost"]
    g = call_gain(p, e, c)
    call = np.zeros(len(p), bool)
    k = len(p) if capacity is None else int(min(capacity, len(p)))
    idx = np.argsort(-g, kind="stable")[:k]
    call[idx] = g[idx] > 0
    return sms | call, call


def current_plan(pay0_raw, e, capacity: int | None) -> tuple[np.ndarray, np.ndarray]:
    """현재 방식(비교 기준): 이미 1개월 이상 연체 중인 고객에게만 문자.
    개별 안내는 그중 연체가 긴 순서(같으면 청구액 큰 순)로 인원 한도까지."""
    pay0_raw = np.asarray(pay0_raw)
    sms = pay0_raw >= 1
    call = np.zeros(len(sms), bool)
    idx = np.flatnonzero(sms)
    order = idx[np.lexsort((-e[idx], -pay0_raw[idx]))]
    k = len(order) if capacity is None else int(min(capacity, len(order)))
    call[order[:k]] = True
    return sms, call


def realized_saving(y, e, sms, call, c) -> dict:
    """실제 정답으로 계산한 예상 절감액(무대응 대비). '실제 절감액'이 아니라 가정에 따른 예상값임."""
    y = np.asarray(y)
    eff = np.where(call, call_effect(c), np.where(sms, c["sms_effect"], 0.0))
    prevented = (eff * e * c["loss_rate"] * (y == 1)).sum()
    cost = sms.sum() * c["sms_cost"] + call.sum() * c["call_cost"] + (call & (y == 0)).sum() * c["false_alarm"]
    return {"문자 인원": int(sms.sum()), "개별 안내 인원": int(call.sum()),
            "개별 안내 중 실제 연체": int((call & (y == 1)).sum()),
            "막은 손실": float(prevented), "연락 비용": float(cost), "예상 절감액": float(prevented - cost)}


def baseline_loss(y, e, c) -> float:
    """아무 연락도 하지 않을 때의 예상 손실."""
    return float((e * c["loss_rate"])[np.asarray(y) == 1].sum())


def call_cutoff_table(y, p, e, c, cutoffs) -> pd.DataFrame:
    """개별 안내 대상을 '확률 ≥ cut-off' 하나로 정할 때의 지표와 비용.
    비용 = 놓친 연체(FN)가 개별 안내를 받았다면 추가로 막았을 손실 + 개별 안내 비용 + 정상 고객 추가 손해"""
    y = np.asarray(y)
    extra = e * c["loss_rate"] * (call_effect(c) - c["sms_effect"])
    rows = []
    for cut in cutoffs:
        s = p >= cut
        m = metrics_at(y, p, cut)
        cost = extra[(~s) & (y == 1)].sum() + s.sum() * c["call_cost"] + (s & (y == 0)).sum() * c["false_alarm"]
        rows.append({"cut-off": cut, "개별 안내 인원": int(s.sum()),
                     **{k: m[k] for k in ["민감도(재현율)", "특이도", "정확도", "정밀도", "F1"]},
                     "놓친 연체(FN)": m["FN"], "헛된 안내(FP)": m["FP"], "총 예상 비용": cost})
    return pd.DataFrame(rows)


def best_single_cutoff(y, p, e, c) -> float:
    grid = np.round(np.arange(0.01, 0.91, 0.01), 2)
    t = call_cutoff_table(y, p, e, c, grid)
    return float(t.loc[t["총 예상 비용"].idxmin(), "cut-off"])


# ══════════════════════════════════════════════════════════════
# 8. 고객별 사유(로지스틱 회귀 기여도)와 분포 변화 점검
# ══════════════════════════════════════════════════════════════
def reasons(R: dict, F: pd.DataFrame, top=3) -> list[str]:
    """계수 × 표준화 값 = 각 변수가 연체 확률을 평균 고객보다 얼마나 올렸는지. 큰 순서로 3개."""
    X = design(F, R["features"], R["levels"])
    cols = list(X.columns)
    contrib = R["scaler"].transform(X) * R["best"]["logit"]["_est"].coef_[0]
    out = []
    vals = X.to_numpy()
    for i in range(len(X)):
        parts = []
        for j in np.argsort(-contrib[i])[:top]:
            if contrib[i, j] <= 0:
                continue
            v = vals[i, j]
            f = cols[j]
            if f == "INACTIVE":
                parts.append("6개월간 이용 없음")
            elif "=" in f:
                parts.append(kor(f))
            elif f in ("UTIL", "PAY_RATIO", "PAY_RATIO6", "BILL_TREND"):
                parts.append(f"{KOR_SHORT.get(f, kor(f))} {v:.2f}")
            else:
                parts.append(f"{KOR_SHORT.get(f, kor(f))} {v:,.0f}")
        out.append(" · ".join(parts) if parts else "뚜렷한 위험 요인 없음")
    return out


def psi(a: pd.Series, b: pd.Series, bins=10) -> float:
    """PSI: 학습 때 분포와 새 파일 분포의 차이. 구간 경계는 학습용에서만 정한다.
    0.10 미만 안정 / 0.10~0.25 주의 / 0.25 이상 재학습 권장."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if a.nunique() <= 1 or len(b) == 0:
        return 0.0
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.clip(np.histogram(a, edges)[0] / len(a), 1e-4, None)
    pb = np.clip(np.histogram(b, edges)[0] / len(b), 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def psi_table(X_train: pd.DataFrame, X_new: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    rows = [{"변수": kor(f), "PSI": psi(X_train[f], X_new[f])} for f in (features or FEATURES)]
    t = pd.DataFrame(rows)
    t["판정"] = np.where(t["PSI"] < 0.10, "안정", np.where(t["PSI"] < 0.25, "주의", "재학습 권장"))
    return t.sort_values("PSI", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# 9. 학습용 데이터 탐색 (앱의 '데이터 탐색' 화면. 학습용만 사용 → 누수 없음)
# ══════════════════════════════════════════════════════════════
def bin_rates(x: pd.Series, y: pd.Series, max_levels: int = 8) -> pd.DataFrame:
    """변수 값을 구간으로 나눠 구간별 고객 수와 다음 달 연체율을 계산.
    값의 종류가 적으면 값 그대로, 많으면 고객 수가 비슷한 5개 구간으로 나눈다."""
    x = pd.Series(np.asarray(x, dtype=float)); y = pd.Series(np.asarray(y))
    if x.nunique() <= max_levels:
        key = x.map(lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}")
        order = [f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}" for v in sorted(x.unique())]
    elif x.nunique() <= 20 and (x % 1 == 0).all():               # 연체 개월처럼 정수이고 꼬리가 긴 변수
        lo, hi = np.floor(x.quantile(0.01)), np.ceil(x.quantile(0.99))  # 고객이 1% 미만인 양 끝은 '이하'·'이상'으로 묶음
        lab = lambda v: f"{lo:,.0f} 이하" if (v <= lo and x.min() < lo) else f"{hi:,.0f} 이상" if (v >= hi and x.max() > hi) else f"{v:,.0f}"
        key = x.map(lab)
        order = list(dict.fromkeys(lab(v) for v in sorted(x.unique())))
    else:
        cats = pd.qcut(x, 5, duplicates="drop")
        fmt = (lambda v: f"{v:,.2f}") if x.abs().max() < 100 else (lambda v: f"{v:,.0f}")
        names = {iv: f"{fmt(iv.left)} 초과 ~ {fmt(iv.right)} 이하" for iv in cats.cat.categories}
        first = cats.cat.categories[0]; names[first] = f"{fmt(first.right)} 이하"
        key = cats.map(names).astype(str); order = [names[iv] for iv in cats.cat.categories]
    g = pd.DataFrame({"구간": key.values, "y": y.values}).groupby("구간")["y"].agg(["size", "mean"])
    g = g.reindex([o for o in order if o in g.index]).reset_index()
    g.columns = ["구간", "고객 수", "연체율"]
    return g


def describe_rates(t: pd.DataFrame, base: float, label: str, min_n: int = 30) -> str:
    """구간별 연체율 표를 한 문장으로 해석(고객 수가 너무 적은 구간은 제외)."""
    ok = t[t["고객 수"] >= min_n]
    if len(ok) < 2:
        return "구간별 고객 수가 적어 해석하기 어렵습니다."
    hi, lo = ok.loc[ok["연체율"].idxmax()], ok.loc[ok["연체율"].idxmin()]
    gap = hi["연체율"] - lo["연체율"]
    if gap < 0.03:
        return (f"'{label}'은(는) 구간별 연체율 차이가 {gap * 100:,.2f}%p로 작습니다. "
                f"이 변수만으로는 연체 고객을 가려내기 어렵습니다.")
    return (f"연체율이 가장 높은 구간은 '{hi['구간']}'({hi['연체율']:.2%}, {int(hi['고객 수']):,}명)로 "
            f"학습용 평균({base:.2%})의 {hi['연체율'] / base:,.2f}배입니다. "
            f"가장 낮은 구간은 '{lo['구간']}'({lo['연체율']:.2%})입니다.")


def watch_segments(F: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """주목할 고객군: 지금은 연체가 아니라서 현재 방식(연체 중 고객만 연락)에서 빠지는데 연체율이 높은 집단."""
    y = np.asarray(y); now_ok = (F["PAY_0"] == 0).to_numpy(); base = y.mean()
    seg = {
        "최근 2개 달은 정상인데 그 전에 연체한 적이 있는 고객": now_ok & (F["PAY_2"] == 0).to_numpy() & (F["MAX_DELAY"] > 0).to_numpy(),
        "6개월간 카드 이용이 없는 고객": (F["INACTIVE"] == 1).to_numpy(),
        "지금은 정상인데 청구액을 전혀 안 낸 달이 있는 고객": now_ok & (F["NOPAY_N"] >= 1).to_numpy(),
        "지금은 정상인데 한도를 넘긴 달이 있는 고객": now_ok & (F["OVER_LIMIT_N"] >= 1).to_numpy(),
        "지금은 정상인데 6개월 누적 상환 비율이 5% 미만인 고객": now_ok & (F["PAY_RATIO6"] < 0.05).to_numpy(),
    }
    ok_rate = float(y[now_ok].mean()) if now_ok.sum() else base       # 비교 기준: 지금 연체가 아닌 고객의 평균
    rows = [{"고객군": k, "고객 수": int(m.sum()), "연체율": float(y[m].mean()) if m.sum() else np.nan} for k, m in seg.items()]
    t = pd.DataFrame(rows); t["지금 정상인 고객 평균 대비"] = t["연체율"] / ok_rate
    t = t[(t["고객 수"] >= 30) & (t["지금 정상인 고객 평균 대비"] >= 1.2)]
    t.attrs["ok_rate"] = ok_rate; t.attrs["ok_n"] = int(now_ok.sum())
    return t.sort_values("연체율", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# 10. 전체 실행: 학습(train_all)과 의사결정(decide)을 나눔
#     비용 가정을 바꿔도 모형을 다시 학습할 필요가 없기 때문
# ══════════════════════════════════════════════════════════════
def prepare(raw: pd.DataFrame, target: str, features: list[str] | None = None,
            test_size: float = 0.20, valid_size: float = 0.20) -> dict:
    """분할 → 전처리(대체값·표준화 값은 학습용에서만 학습). 모형 학습 전 단계까지.
    features와 분할 비율을 주지 않으면 노트북에서 정한 값(14개, 6:2:2)을 쓴다."""
    features = list(features) if features else list(FEATURES)
    df, lack, log = clean_rows(raw, target)
    if len(df) < 500 or df[target].nunique() < 2 or df[target].value_counts().min() < 50:
        raise ValueError("학습하려면 정답이 0과 1로 모두 들어 있는 고객이 500명 이상(연체·정상 각각 50명 이상) 필요합니다.")
    no_col = [f for f in features if f in DEMOG and f not in df.columns]
    if no_col:
        raise ValueError("선택한 변수가 파일에 없습니다: " + ", ".join(kor(f) for f in no_col))
    if not (0.05 <= test_size <= 0.40 and 0.05 <= valid_size <= 0.40 and 1 - test_size - valid_size >= 0.30):
        raise ValueError("분할 비율은 검증용·평가용 각각 5~40%, 학습용 30% 이상이어야 합니다.")
    R_tr, R_va, R_te, y_tr, y_va, y_te = split_data(df, target, test_size, valid_size)   # 원본 열 그대로 분할
    if min(y.sum() for y in (y_tr, y_va, y_te)) < 10:
        raise ValueError("나눈 뒤 연체 고객이 10명 미만인 세트가 생깁니다. 검증용·평가용 비율을 늘리거나 더 많은 데이터를 올려 주세요.")
    fill = fit_imputer(R_tr)                                           # 대체값은 학습용에서만
    parts, filled = {}, {}
    for nm, R in [("tr", R_tr), ("va", R_va), ("te", R_te)]:
        X, n = apply_imputer(R, fill)
        parts[nm], filled[nm] = add_features(X), int((n > 0).sum())
    F_tr, F_va, F_te = parts["tr"], parts["va"], parts["te"]
    columns, levels = design_columns(F_tr, features)                   # 원-핫 인코딩의 값 목록도 학습용에서만
    scaler = StandardScaler().fit(design(F_tr, features, levels))      # 평균·표준편차도 학습용에서만
    return dict(log=log, lack=lack, target=target, n_raw=len(raw), fill=fill, scaler=scaler, filled=filled,
                features=features, columns=columns, levels=levels, test_size=test_size, valid_size=valid_size,
                R_tr=R_tr, R_va=R_va, R_te=R_te,                       # 채우기 전 원본(결측 현황 확인용)
                F_tr=F_tr, F_va=F_va, F_te=F_te, y_tr=y_tr, y_va=y_va, y_te=y_te,
                e_va=exposure_of(F_va), e_te=exposure_of(F_te))


def train_all(raw: pd.DataFrame, target: str, prep: dict | None = None) -> dict:
    """전처리 결과 위에서 모형별로 학습하고 검증용 AUC로 설정을 고른다."""
    P = prep if prep is not None else prepare(raw, target)
    A_tr, A_va, A_te = (P["scaler"].transform(design(P[k], P["features"], P["levels"])) for k in ("F_tr", "F_va", "F_te"))
    tried, best = fit_models(A_tr, P["y_tr"], A_va, P["y_va"])
    proba = {k: {nm: r["_est"].predict_proba(A)[:, 1] for nm, A in [("tr", A_tr), ("va", A_va), ("te", A_te)]}
             for k, r in best.items()}
    return {**P, "tried": tried.drop(columns=["_est"]), "best": best, "proba": proba}


def decide(T: dict, cost: dict, capacity_rate: float = 0.05, explain_margin: float = 0.05) -> dict:
    """최종 모형과 cut-off 선택(검증용만 사용). 평가용 성과표는 선택과 무관하게 계산만 해 둔다.
    - 최종 모형: 검증용 예상 절감액이 가장 큰 모형. 단, 기준 모형인 로지스틱 회귀와의 차이가
      explain_margin(5%) 미만이면 사유를 설명할 수 있는 로지스틱 회귀를 고른다."""
    best, proba = T["best"], T["proba"]
    y_va, e_va = T["y_va"], T["e_va"]
    k_va = int(round(len(y_va) * capacity_rate))
    rows = []
    for key, row in best.items():
        sms, call = make_plan(proba[key]["va"], e_va, cost, k_va)
        s = realized_saving(y_va, e_va, sms, call, cost)
        rows.append({"key": key, "모형": MODEL_NAMES[key], "선택 설정": row["설정"],
                     "검증용 AUC": row["검증용 AUC"], "검증용 예상 절감액": s["예상 절감액"]})
    summary = pd.DataFrame(rows).sort_values("검증용 예상 절감액", ascending=False).reset_index(drop=True)
    top = summary.iloc[0]
    lg = summary[summary["key"] == "logit"].iloc[0]
    gap = (top["검증용 예상 절감액"] - lg["검증용 예상 절감액"]) / max(abs(top["검증용 예상 절감액"]), 1e-9)
    if top["key"] == "logit":
        chosen, why = "logit", "기준 모형인 로지스틱 회귀의 검증용 예상 절감액이 가장 큼"
    elif gap < explain_margin:
        chosen = "logit"
        why = (f"{top['모형']}의 예상 절감액이 가장 크지만 로지스틱 회귀와의 차이가 {gap:.2%}로 "
               f"{explain_margin:.0%} 미만 → 고객에게 사유를 설명할 수 있는 로지스틱 회귀 선택")
    else:
        chosen, why = top["key"], f"로지스틱 회귀보다 검증용 예상 절감액이 {gap:.2%} 커서 선택"
    cut = best_single_cutoff(y_va, proba[chosen]["va"], e_va, cost)     # 단일 cut-off는 검증용에서 비용 최소
    perf = []
    for key in best:
        for nm, part, yy in [("학습용(Train)", "tr", T["y_tr"]), ("평가용(Test)", "te", T["y_te"])]:
            p = proba[key][part]; m = metrics_at(yy, p, 0.5)
            perf.append({"모형": MODEL_NAMES[key], "데이터": nm,
                         **{k: m[k] for k in ["정확도", "정밀도", "민감도(재현율)", "특이도", "F1"]},
                         "AUC": roc_auc_score(yy, p)})
    return dict(cost=cost, capacity_rate=capacity_rate, summary=summary, chosen=chosen, why=why, cut=cut,
                p_tr=proba[chosen]["tr"], p_va=proba[chosen]["va"], p_te=proba[chosen]["te"], perf=pd.DataFrame(perf))


def final_table(T: dict, D: dict) -> pd.DataFrame:
    """최종 모형의 학습용·검증용·평가용 성과를 한 표로. cut-off는 기본 0.50과 검증용 비용 최소값 두 가지."""
    sets = [("학습용(Train)", T["y_tr"], D["p_tr"]), ("검증용(Valid)", T["y_va"], D["p_va"]), ("평가용(Test)", T["y_te"], D["p_te"])]
    cuts = [(0.50, "0.50 (기본)")] + ([(D["cut"], f"{D['cut']:.2f} (비용 최소)")] if abs(D["cut"] - 0.5) > 1e-9 else [])
    rows = []
    for cut, cname in cuts:
        for sname, yy, pp in sets:
            m = metrics_at(yy, pp, cut)
            rows.append({"cut-off": cname, "데이터": sname, "고객 수": len(yy), "정확도": m["정확도"], "정밀도": m["정밀도"],
                         "재현율(민감도)": m["민감도(재현율)"], "특이도": m["특이도"], "F1": m["F1"], "AUC": roc_auc_score(yy, pp),
                         "TP": m["TP"], "FN": m["FN"], "FP": m["FP"], "TN": m["TN"]})
    return pd.DataFrame(rows)


def run_all(raw: pd.DataFrame, target: str, cost: dict, capacity_rate: float = 0.05,
            explain_margin: float = 0.05) -> dict:
    """학습과 의사결정을 한 번에 실행(노트북과 수치를 맞춰 볼 때 사용)."""
    T = train_all(raw, target)
    return {**T, **decide(T, cost, capacity_rate, explain_margin)}


def expected_saving(p, e, sms, call, c) -> dict:
    """정답을 모르는 이번 달 고객에 대한 기대 절감액(확률로 계산한 기대값)."""
    eff = np.where(call, call_effect(c), np.where(sms, c["sms_effect"], 0.0))
    prevented = float((p * eff * e * c["loss_rate"]).sum())
    cost = float(sms.sum() * c["sms_cost"] + call.sum() * c["call_cost"] + ((1 - p) * call).sum() * c["false_alarm"])
    return {"문자 인원": int(sms.sum()), "개별 안내 인원": int(call.sum()), "막을 것으로 기대되는 손실": prevented,
            "연락 비용": cost, "기대 절감액": prevented - cost, "무대응 시 기대 손실": float((p * e * c["loss_rate"]).sum())}


def score_new(R: dict, raw_new: pd.DataFrame):
    """이번 달 고객 파일(정답 열 없어도 됨)에 학습된 모형 적용. 전처리는 학습 때 값을 그대로 사용.
    R = {**train_all 결과, **decide 결과}. 반환: (확률을 붙인 표, 정보 부족 고객 표)"""
    miss = missing_columns(raw_new) + [f for f in R["features"] if f in DEMOG and f not in raw_new.columns]
    if miss:
        raise ValueError("파일에 필요한 열이 없습니다: " + ", ".join(miss))
    df, lack, _ = clean_rows(raw_new.drop(columns=[R["target"]], errors="ignore"), None)
    X, n_filled = apply_imputer(df, R["fill"])
    F = add_features(X)
    p = R["best"][R["chosen"]]["_est"].predict_proba(R["scaler"].transform(design(F, R["features"], R["levels"])))[:, 1]
    return F.assign(_p=p, _filled=n_filled.to_numpy()), lack


# ══════════════════════════════════════════════════════════════
# 11. 탐색·전처리 화면용 도우미 (모두 학습용 데이터에만 적용)
# ══════════════════════════════════════════════════════════════
def var_type(c: str) -> str:
    if c in NOMINAL:
        return "범주형(순서 없음)"
    if c == "INACTIVE":
        return "범주형(0/1)"
    if c in PAY or c in ("MAX_DELAY", "RECENT_WORSE", "OVER_LIMIT_N", "NOPAY_N"):
        return "순서형(개월·횟수)"
    return "수치형(연속)"


def var_overview(R_tr: pd.DataFrame, F_tr: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """변수 목록: 이름, 유형, 자료형, 결측 수·비율, 고유값 수. 결측은 채우기 전 학습용 원본에서 센다."""
    rows = []
    for c in cols:
        src = R_tr[c] if c in R_tr.columns else F_tr[c]
        rows.append({"변수": c, "이름": kor(c), "구분": "파생" if c in DERIVED else "원본", "유형": var_type(c),
                     "자료형": "정수" if (src.dropna() % 1 == 0).all() else "실수",
                     "결측 수": int(src.isna().sum()), "결측 비율": float(src.isna().mean()), "고유값 수": int(src.nunique())})
    return pd.DataFrame(rows)


def vif_table(X: pd.DataFrame) -> pd.Series:
    """VIF(분산팽창지수): 다른 변수들로 이 변수를 얼마나 설명할 수 있는지. 10 이상이면 정보가 겹친다고 봄."""
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 2:
        return pd.Series(1.0, index=X.columns)
    inv = np.linalg.pinv(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))
    return pd.Series(np.diag(inv), index=X.columns).sort_values(ascending=False)


def iqr_outliers(x: pd.Series) -> dict:
    """상자 그림 기준(사분위 범위의 1.5배 밖)으로 본 큰 값·작은 값의 개수."""
    x = x.dropna().astype(float)
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return {"최솟값": float(x.min()), "1사분위": float(q1), "중앙값": float(q2), "3사분위": float(q3), "최댓값": float(x.max()),
            "아래 경계": float(lo), "위 경계": float(hi), "경계 밖 고객 수": int(((x < lo) | (x > hi)).sum()),
            "경계 밖 비율": float(((x < lo) | (x > hi)).mean())}
