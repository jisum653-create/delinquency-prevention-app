"""
연체 예방 우선관리 - 웹앱 (app.py)

저축은행 여신 사후관리 담당자가 고객 파일을 올리면
 ① 학습용 데이터에서 변수별 연체율을 탐색하고
 ② 세 모형(로지스틱 회귀·의사결정나무·신경망)을 같은 조건에서 학습·비교하고
 ③ 연락 비용과 막을 수 있는 손실을 돈으로 계산해
 ④ 이번 달 누구에게 문자를 보내고 누구에게 담당자가 개별 안내할지 명단을 만든다.

분석 로직은 core.py에 있고, 이 파일은 화면만 담당한다. 분석 순서와 판단 근거는
분석 검증 노트북(연체예방_분석검증.ipynb)과 같다.

실행: streamlit run app.py   (접속 비밀번호: kmis)
"""
import hashlib
import io
import os
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

import core

warnings.filterwarnings("ignore")
st.set_page_config(page_title="연체 예방 우선관리", page_icon="📋", layout="wide")

PASSWORD = "kmis"                         # 과제 지정 비밀번호
HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, GRAY = "#5aaae8", "#f29b6c", "#4fc4a8", "#c5cbd3"   # 하늘색 파스텔 톤. 색각 이상에도 구분되는 조합으로 점검함
RULE = "#98a3af"   # 기준선(점선)용 회색
PAGES = ["1. 데이터 올리기", "2. 데이터 탐색", "3. 전처리·가정 설정", "4. 모형 학습·비교",
         "5. cut-off·전략 비교", "6. 이번 달 관리 명단", "7. 가정·한계·출처"]
DEFAULT_CFG = dict(sms_krw=30.0, call_krw=1500.0, loss_pct=9.0, sms_eff_pct=10.0, call_mult=2.0, false_krw=0.0,
                   cap_pct=5.0, unit_name="NT$", krw_per_unit=40.6, show="데이터 단위", krw_per_usd=1350.0)

st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 1250px;}
.card {border: 1px solid #cfe5f7; border-radius: 12px; padding: 14px 16px; background: #ffffff; height: 100%;}
.card h4 {margin: 0 0 6px 0; font-size: 1.0rem;}
.card p {margin: 0; color: #444; font-size: 0.92rem; line-height: 1.5;}
.big {font-size: 1.55rem; font-weight: 700; margin: 2px 0;}
.sub {color: #666; font-size: 0.85rem;}
.tag {display: inline-block; padding: 2px 8px; border-radius: 10px; background: #e3f2fd; color: #2a6fa8; font-size: 0.78rem; margin-right: 4px;}
.step {color: #2a6fa8; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.02em;}
</style>
""", unsafe_allow_html=True)


# 2단계 탐색 화면에서 변수 아래에 보여 주는 설명
VAR_HELP = {
    "LIMIT_BAL": "카드사가 소득과 신용을 보고 정한 한도. 데이터에 없는 소득·신용도를 대신합니다.",
    "PAY_0": "가장 최근 달에 몇 개월째 연체 중인지. 0은 연체 없음.",
    "PAY_2": "1개월 전에 몇 개월째 연체 중이었는지.",
    "MAX_DELAY": "최근 6개월 중 가장 길었던 연체 개월. 지금은 정상이어도 과거 이력을 보여 줍니다.",
    "RECENT_WORSE": "최근 달 연체 개월에서 2개월 전 연체 개월을 뺀 값. 양수면 나빠지는 중.",
    "BILL_AMT1": "가장 최근 달 청구액. 연체 시 손실 금액의 기준. 음수는 과납.",
    "UTIL": "최근 청구액 ÷ 신용한도. 신용평가사들이 부채 수준을 볼 때 쓰는 대표 지표.",
    "OVER_LIMIT_N": "6개월 중 청구액이 한도를 넘은 달 수.",
    "BILL_TREND": "(최근 청구액 − 5개월 전 청구액) ÷ 한도. 빚이 불어나는 속도.",
    "PAY_AMT1": "가장 최근 달에 낸 금액.",
    "PAY_RATIO": "최근 상환액 ÷ 직전 청구액. 1이면 전액 상환. 갚을 금액이 없던 달도 1.",
    "PAY_RATIO6": "6개월 상환액 합 ÷ 6개월 청구액 합. 장기 상환 능력.",
    "NOPAY_N": "청구가 있었는데 한 푼도 내지 않은 달 수.",
    "INACTIVE": "6개월간 청구액과 상환액이 모두 0이면 1.",
    "SEX": "1 = 남, 2 = 여. 차별 우려와 낮은 관련성으로 모형에서 제외했습니다.",
    "EDUCATION": "1 = 대학원, 2 = 대학, 3 = 고교, 4 = 기타. 감사원이 학력별 신용평가를 부적절하다고 지적한 바 있어 제외했습니다.",
    "MARRIAGE": "1 = 기혼, 2 = 미혼, 3 = 기타. 차별 우려와 낮은 관련성으로 제외했습니다.",
    "AGE": "나이. 연체와 관련성이 거의 없고 차별 우려가 있어 제외했습니다.",
            }


# ══════════════════════════════════════════════════════════════
# 0. 비밀번호 확인: 맞아야만 아래 화면이 실행됨
# ══════════════════════════════════════════════════════════════
def login() -> bool:
    if st.session_state.get("auth"):
        return True
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown("## 📋 연체 예방 우선관리")
        st.write("대출을 내준 뒤, 이번 달 누구에게 먼저 연락할지 정해 주는 사후관리 도구입니다.")
        with st.form("login"):
            pw = st.text_input("접속 비밀번호", type="password")
            ok = st.form_submit_button("들어가기", type="primary", width="stretch")
        if ok:
            if pw == PASSWORD:
                st.session_state["auth"] = True
                st.rerun()
            st.error("비밀번호가 맞지 않습니다. 다시 입력해 주세요.")
    return False


if not login():
    st.stop()


# ══════════════════════════════════════════════════════════════
# 공통 도구
# ══════════════════════════════════════════════════════════════
if "cfg" not in st.session_state:
    st.session_state["cfg"] = dict(DEFAULT_CFG)
cfg = st.session_state["cfg"]


def esc(s: str) -> str:
    """마크다운에서 $…$가 수식으로 바뀌지 않게 함"""
    return str(s).replace("$", "\\$")


def unit_label() -> str:
    return {"데이터 단위": cfg["unit_name"], "원": "원", "달러": "달러"}[cfg["show"]]


def conv(v):
    """분석은 데이터의 금액 단위로 하고, 화면에 보여 줄 때만 선택한 단위로 바꾼다."""
    if cfg["show"] == "원":
        return v * cfg["krw_per_unit"]
    if cfg["show"] == "달러":
        return v * cfg["krw_per_unit"] / cfg["krw_per_usd"]
    return v


def money_fmt() -> str:
    return "{:,.0f}" if cfg["show"] == "원" else "{:,.2f}"


def money(v) -> str:
    return money_fmt().format(conv(v)) + " " + unit_label()


def cost_dict() -> dict:
    """화면에서 원으로 입력한 비용을 데이터의 금액 단위로 바꿔 분석에 넘긴다."""
    k = cfg["krw_per_unit"]
    return dict(sms_cost=cfg["sms_krw"] / k, call_cost=cfg["call_krw"] / k, loss_rate=cfg["loss_pct"] / 100,
                sms_effect=cfg["sms_eff_pct"] / 100, call_mult=cfg["call_mult"], false_alarm=cfg["false_krw"] / k)


def table(df: pd.DataFrame, fmt: dict | None = None, height: int | None = None):
    """표기 규칙: 천 단위 쉼표, 소수 둘째 자리"""
    kw = {"height": height} if height else {}
    st.dataframe(df.style.format(fmt or {}, na_rep="-"), hide_index=True, width="stretch", **kw)


def card(col, title: str, value: str, sub: str = ""):
    col.markdown(f"<div class='card'><div class='sub'>{title}</div><div class='big'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def header(step: str, title: str, desc: str):
    st.markdown(f"<div class='step'>{step}</div>", unsafe_allow_html=True)
    st.markdown(f"## {title}")
    st.write(desc)


@st.cache_data(show_spinner=False, max_entries=6)
def read_bytes(data: bytes, name: str) -> pd.DataFrame:
    buf = io.BytesIO(data)
    buf.name = name
    return core.load_table(buf)


@st.cache_resource(show_spinner=False, max_entries=3)
def prep_cached(data: bytes, name: str, target: str) -> dict:
    return core.prepare(read_bytes(data, name), target)


@st.cache_resource(show_spinner=False, max_entries=3)
def train_cached(data: bytes, name: str, target: str) -> dict:
    return core.train_all(None, target, prep=prep_cached(data, name, target))


def sample_bytes(fname: str) -> bytes:
    with open(os.path.join(HERE, fname), "rb") as f:
        return f.read()


def data_key() -> str | None:
    d = st.session_state.get("train_bytes")
    if d is None or not st.session_state.get("target"):
        return None
    return hashlib.md5(d).hexdigest() + "|" + st.session_state["target"]


def need_data() -> bool:
    if data_key() is None:
        st.warning("먼저 **1. 데이터 올리기**에서 고객 데이터를 올리거나 예시 데이터를 선택해 주세요.")
        return False
    return True


def get_prep() -> dict | None:
    try:
        return prep_cached(st.session_state["train_bytes"], st.session_state["train_name"], st.session_state["target"])
    except Exception as e:                       # 데이터가 조건에 맞지 않을 때
        st.error(f"이 데이터로는 분석할 수 없습니다. {e}")
        return None


def get_model() -> dict | None:
    """학습이 끝난 결과. 아직 학습 전이면 안내와 함께 학습 버튼을 보여 준다."""
    if not need_data():
        return None
    if st.session_state.get("trained_key") != data_key():
        st.info("아직 이 데이터로 모형을 학습하지 않았습니다. 학습에는 보통 10~40초가 걸립니다.")
        if st.button("모형 학습 시작", type="primary"):
            st.session_state["trained_key"] = data_key()
            st.rerun()
        return None
    with st.spinner("세 모형을 여러 설정으로 학습하고 검증용 데이터로 비교하는 중입니다..."):
        try:
            return train_cached(st.session_state["train_bytes"], st.session_state["train_name"], st.session_state["target"])
        except Exception as e:
            st.session_state["trained_key"] = None
            st.error(f"학습할 수 없습니다. {e}")
            return None


def rate_chart(t: pd.DataFrame, base: float, x_title: str, height: int = 330):
    """구간별 연체율 막대 + 전체 평균 점선"""
    d = t.assign(연체율_pct=t["연체율"] * 100, 표시=t["연체율"].map(lambda v: f"{v:.2%}"))
    bars = alt.Chart(d).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("구간:N", sort=list(d["구간"]), title=x_title, axis=alt.Axis(labelAngle=0, labelLimit=190, labelOverlap=False, labelExpr="split(datum.label, ' ~ ')")),
        y=alt.Y("연체율_pct:Q", title="다음 달 연체율(%)"),
        tooltip=[alt.Tooltip("구간:N"), alt.Tooltip("고객 수:Q", format=","), alt.Tooltip("표시:N", title="연체율")])
    text = bars.mark_text(dy=-8, color="#191919").encode(text="표시:N")
    rule = alt.Chart(pd.DataFrame({"y": [base * 100]})).mark_rule(strokeDash=[6, 4], color=RULE).encode(y="y:Q")
    lab = alt.Chart(pd.DataFrame({"y": [base * 100], "t": [f"학습용 평균 {base:.2%}"]})).mark_text(
        align="right", dx=-4, dy=-7, color="#555").encode(x=alt.value("width"), y="y:Q", text="t:N")
    return (bars + text + rule + lab).properties(height=height)


# ══════════════════════════════════════════════════════════════
# 사이드바: 단계 이동, 금액 단위
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 📋 연체 예방 우선관리")
    st.caption("대출 후 사후관리 담당자용")
    page = st.radio("단계", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.markdown("**금액 단위**")
    cfg["unit_name"] = st.text_input("데이터의 금액 단위", cfg["unit_name"], help="올린 파일의 금액이 어떤 통화인지 적어 주세요. 예: NT$, 원")
    cfg["krw_per_unit"] = st.number_input("데이터 1단위 = 몇 원", min_value=0.0001, value=float(cfg["krw_per_unit"]), step=0.1, format="%.4f",
                                          help="원으로 입력한 연락 비용을 데이터의 단위로 바꾸는 데 씁니다. 데이터가 원이면 1을 넣으세요. 기본값 40.6원은 2026년 12월 대만달러 환율(약 40.55원) 기준입니다.")
    cfg["show"] = st.radio("화면에 보여 줄 단위", ["데이터 단위", "원", "달러"], index=["데이터 단위", "원", "달러"].index(cfg["show"]), horizontal=True)
    if cfg["show"] == "달러":
        cfg["krw_per_usd"] = st.number_input("1달러 = 몇 원", min_value=1.0, value=float(cfg["krw_per_usd"]), step=10.0,
                                             help="기본값은 예시입니다. 오늘 환율로 바꿔 주세요.")
    st.caption("분석은 데이터의 단위로 하고, 화면 표시만 바꿉니다. 단위를 바꿔도 순위와 명단은 달라지지 않습니다.")
    st.divider()
    if data_key():
        st.caption(f"현재 데이터: {st.session_state['train_name']}")
        st.caption("모형 학습: " + ("완료" if st.session_state.get("trained_key") == data_key() else "아직 안 함"))
    if st.button("로그아웃"):
        st.session_state.clear()
        st.rerun()

U = unit_label()


# ══════════════════════════════════════════════════════════════
# 1. 데이터 올리기
# ══════════════════════════════════════════════════════════════
if page == PAGES[0]:
    header("1단계", "연체 예방 우선관리", "대출을 내준 **뒤**, 이번 달 누구에게 먼저 연락해야 연체를 막을 수 있는지 돈 기준으로 정해 드립니다.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='card'><h4>누가 쓰나요</h4><p>공동 신용평가모형으로 대출 심사를 하는 중소형 저축은행의 <b>여신 사후관리 담당자</b>. 통계 전문 인력이 없어도 파일만 올리면 됩니다.</p></div>", unsafe_allow_html=True)
    c2.markdown("<div class='card'><h4>무엇이 다른가요</h4><p>대출을 내줄지 정하는 <b>승인 심사</b>가 아니라, 이미 빌려준 고객 중 <b>누구부터 챙길지</b>를 정합니다. 이미 연체된 고객만 보는 방식이 놓치는 고객을 찾습니다.</p></div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><h4>무엇을 받나요</h4><p>문자 대상과 담당자 개별 안내 대상 <b>명단</b>, 고객별 <b>사유</b>, 현재 방식과 비교한 <b>예상 절감액</b>.</p></div>", unsafe_allow_html=True)
    st.write("")

    st.markdown("#### 과거 고객 데이터 올리기")
    st.write("다음 달에 실제로 연체했는지(정답)가 들어 있는 과거 데이터를 올리면, 그 데이터로 모형을 새로 학습합니다. 올리는 파일이 바뀌면 모든 결과가 다시 계산됩니다.")
    a, b = st.columns([1.4, 1])
    with a:
        up = st.file_uploader("CSV 또는 엑셀 파일", type=["csv", "xlsx", "xls"])
        if up is not None and st.session_state.get("train_up_id") != up.file_id:   # 새로 올린 파일일 때만 반영
            st.session_state.update(train_bytes=up.getvalue(), train_name=up.name, target=None, trained_key=None, train_up_id=up.file_id)
    with b:
        st.write("파일이 없다면 예시 데이터로 시작할 수 있습니다.")
        if st.button("예시 데이터로 시작 (대만 신용카드 고객 30,000명)", width="stretch"):
            st.session_state.update(train_bytes=sample_bytes("sample_credit.csv"), train_name="예시 데이터 (30,000명)", target=None, trained_key=None)
        with st.expander("예시 파일 내려받기"):
            st.download_button("과거 고객 데이터 30,000명", sample_bytes("sample_credit.csv"), "sample_credit.csv", "text/csv", width="stretch")
            st.download_button("과거 고객 데이터 12,000명 (다른 결과 확인용)", sample_bytes("sample_credit_12000.csv"), "sample_credit_12000.csv", "text/csv", width="stretch")
            st.download_button("이번 달 고객 1,000명 (정답 없음)", sample_bytes("sample_this_month.csv"), "sample_this_month.csv", "text/csv", width="stretch")
            st.download_button("이번 달 고객 1,000명 (분포가 달라진 가상 상황)", sample_bytes("sample_this_month_shift.csv"), "sample_this_month_shift.csv", "text/csv", width="stretch")
            st.caption("출처: UCI Machine Learning Repository, Default of Credit Card Clients (대만, 2005년 수집). 이번 달 고객 파일은 같은 데이터에서 정답을 지우고, 기능 확인을 위해 일부 칸을 일부러 비운 것입니다.")

    if st.session_state.get("train_bytes") is not None:
        try:
            raw = read_bytes(st.session_state["train_bytes"], st.session_state["train_name"])
        except Exception as e:
            st.error("파일을 읽을 수 없습니다. CSV나 엑셀 형식인지, 파일이 손상되지 않았는지 확인해 주세요.")
            with st.expander("자세한 오류 내용 (전산 담당자용)"):
                st.code(str(e))
            st.stop()
        st.divider()
        st.markdown(f"#### 파일 점검: {st.session_state['train_name']}")
        miss = core.missing_columns(raw)
        if miss:
            st.error("분석에 필요한 열이 파일에 없습니다: " + ", ".join(miss))
            with st.expander("필요한 열 보기"):
                st.write("신용한도(LIMIT_BAL), 상환상태 6개(PAY_0, PAY_2~PAY_6), 청구액 6개(BILL_AMT1~6), 상환액 6개(PAY_AMT1~6), 그리고 정답 열(1=다음 달 연체 발생, 0=정상 납부)")
            st.stop()
        guess = core.guess_target(raw)
        cand = [c for c in raw.columns if c not in core.RAW_NEED and raw[c].dropna().isin([0, 1]).all() and raw[c].nunique() == 2]
        if not cand:
            st.error("정답 열(1=다음 달 연체 발생, 0=정상 납부)을 찾지 못했습니다. 0과 1로 된 열이 있어야 학습할 수 있습니다.")
            st.stop()
        tgt = st.selectbox("정답 열 (1 = 다음 달 연체 발생, 0 = 정상 납부)", cand, index=cand.index(guess) if guess in cand else 0)
        if st.session_state.get("target") != tgt:
            st.session_state.update(target=tgt, trained_key=None)
        clean, lack, log = core.clean_rows(raw, tgt)
        n_blank = int(raw[core.RAW_NEED].apply(pd.to_numeric, errors="coerce").isna().sum().sum())
        k = st.columns(5)
        card(k[0], "고객 수", f"{len(raw):,}명", f"열 {raw.shape[1]:,}개")
        card(k[1], "다음 달 연체 고객", f"{int(clean[tgt].sum()):,}명", f"연체율 {clean[tgt].mean():.2%}")
        card(k[2], "정상 납부 고객", f"{int((clean[tgt] == 0).sum()):,}명", f"{1 - clean[tgt].mean():.2%}")
        card(k[3], "비어 있는 칸", f"{n_blank:,}칸", "학습용에서 구한 값으로 채움")
        card(k[4], "정보 부족 고객", f"{len(lack):,}명", "핵심 항목 절반 이상이 빈 고객")
        st.write("")
        if clean[tgt].mean() < 0.4:
            st.info(f"연체 고객이 {clean[tgt].mean():.2%}뿐이라, 모두 '정상'이라고만 예측해도 정확도가 {1 - clean[tgt].mean():.2%}로 나옵니다. "
                    "그래서 이 도구는 정확도가 아니라 **연체 고객을 얼마나 찾는지**와 **비용**으로 판단합니다.")
        for line in log:
            st.caption("· " + line)
        with st.expander("데이터 미리 보기 (앞 10명)"):
            st.dataframe(raw.head(10), hide_index=True, width="stretch")
        with st.expander("열 설명"):
            table(pd.DataFrame([
                ("LIMIT_BAL", "신용한도", "본인과 가족카드 한도 합계"),
                ("PAY_0, PAY_2~PAY_6", "월별 상환상태", "PAY_0 = 가장 최근 달 … PAY_6 = 5개월 전. 1 이상 = 연체 개월 수, 0 이하 = 연체 없음"),
                ("BILL_AMT1~6", "월별 청구액", "1 = 가장 최근 달 … 6 = 5개월 전. 음수 = 더 많이 낸 과납"),
                ("PAY_AMT1~6", "월별 상환액", "1 = 가장 최근 달에 낸 금액 … 6 = 5개월 전"),
                (tgt, "정답", "1 = 다음 달 연체 발생, 0 = 정상 납부"),
            ], columns=["열", "의미", "값 설명"]))
        try:      # 분할과 전처리를 미리 실행해 학습할 수 있는 데이터인지 확인(결과는 저장되어 다음 단계에서 다시 씀)
            prep_cached(st.session_state["train_bytes"], st.session_state["train_name"], tgt)
            st.success("데이터 준비가 끝났습니다. 왼쪽에서 **2. 데이터 탐색**으로 이동해 주세요.")
        except Exception as e:
            st.error(f"이 파일로는 학습할 수 없습니다. {e} "
                     f"지금은 고객 {len(clean):,}명(연체 {int(clean[tgt].sum()):,}명, 정상 {int((clean[tgt] == 0).sum()):,}명)입니다.")


# ══════════════════════════════════════════════════════════════
# 2. 데이터 탐색 (학습용만)
# ══════════════════════════════════════════════════════════════
elif page == PAGES[1]:
    header("2단계", "데이터 탐색", "어떤 고객이 다음 달에 연체하는지 변수별로 살펴봅니다. **학습용 데이터(60%)만** 사용합니다. 검증용과 평가용을 미리 보면 성과가 실제보다 좋게 나오기 때문입니다.")
    if need_data() and (P := get_prep()):
        F, y = P["F_tr"], P["y_tr"]
        base = float(y.mean())
        k = st.columns(4)
        card(k[0], "학습용 고객", f"{len(F):,}명", "전체의 60%")
        card(k[1], "학습용 평균 연체율", f"{base:.2%}", "아래 그래프의 점선")
        now_ok = (F["PAY_0"] == 0)
        card(k[2], "지금 연체가 아닌 고객", f"{int(now_ok.sum()):,}명", f"그중 {y[now_ok.values].mean():.2%}가 다음 달 연체")
        card(k[3], "지금 연체 중인 고객", f"{int((~now_ok).sum()):,}명", f"그중 {y[(~now_ok).values].mean():.2%}가 다음 달 연체")
        st.write("")

        st.markdown("#### 변수별로 보기")
        extra = [c for c in ["SEX", "EDUCATION", "MARRIAGE", "AGE"] if c in F.columns]
        options = core.FEATURES + extra
        label = lambda c: core.kor(c) + (" (모형에서 제외한 변수)" if c in extra else "")
        left, right = st.columns([1, 2.4])
        with left:
            var = st.selectbox("변수 선택", options, format_func=label)
            st.caption(VAR_HELP.get(var, ""))
        t = core.bin_rates(F[var], y)
        with right:
            st.altair_chart(rate_chart(t, base, core.kor(var)), width="stretch")
        st.info("**자동 해석** · " + core.describe_rates(t, base, core.kor(var)))
        with st.expander("구간별 숫자 보기"):
            table(t.assign(**{"평균 대비": t["연체율"] / base}), {"고객 수": "{:,}", "연체율": "{:.2%}", "평균 대비": "{:,.2f}배"})

        st.divider()
        st.markdown("#### 주목할 고객군")
        seg = core.watch_segments(F, y)
        st.write(f"**지금은 연체가 아니라서 기존 방식(연체 중인 고객만 연락)에서는 빠지는데**, 다음 달 연체율이 높은 집단입니다. "
                 f"비교 기준은 지금 연체가 아닌 고객의 평균 연체율 {seg.attrs['ok_rate']:.2%}입니다.")
        if len(seg):
            cols = st.columns(len(seg))
            for c, (_, r) in zip(cols, seg.iterrows()):
                c.markdown(f"<div class='card'><div class='sub'>{r['고객군']}</div><div class='big'>{r['연체율']:.2%}</div>"
                           f"<div class='sub'>{int(r['고객 수']):,}명 · 정상 고객 평균의 {r['지금 정상인 고객 평균 대비']:,.2f}배</div></div>", unsafe_allow_html=True)
        else:
            st.write("이 데이터에서는 뚜렷한 고객군이 보이지 않습니다.")

        st.divider()
        st.markdown("#### 변수와 연체의 관련성 한눈에 보기")
        cols_ = core.FEATURES + extra
        cr = F[cols_].corrwith(pd.Series(y.values, index=F.index)).rename("상관계수").reset_index().rename(columns={"index": "변수"})
        cr["이름"] = cr["변수"].map(label)
        cr["방향"] = np.where(cr["상관계수"] >= 0, "클수록 연체가 많음", "클수록 연체가 적음")
        ch = alt.Chart(cr).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("이름:N", sort=alt.EncodingSortField("상관계수", order="descending"), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            x=alt.X("상관계수:Q", title="다음 달 연체와의 상관계수"),
            color=alt.Color("방향:N", scale=alt.Scale(domain=["클수록 연체가 많음", "클수록 연체가 적음"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["이름:N", alt.Tooltip("상관계수:Q", format=".2f")]).properties(height=30 * len(cr))
        st.altair_chart(ch, width="stretch")
        st.caption("상관계수는 직선 관계만 보여 줍니다. 관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다.")


# ══════════════════════════════════════════════════════════════
# 3. 전처리·가정 설정
# ══════════════════════════════════════════════════════════════
elif page == PAGES[2]:
    header("3단계", "전처리와 가정 설정", "데이터를 어떻게 나누고 다듬었는지 확인하고, 연락 비용과 효과에 대한 가정을 정합니다.")
    if need_data() and (P := get_prep()):
        st.markdown("#### 데이터 분할")
        sp = pd.DataFrame({"세트": ["학습용(Train)", "검증용(Valid)", "평가용(Test)"],
                           "역할": ["모형 학습, 탐색, 전처리 값 계산", "모형·설정·cut-off 선택", "모든 선택이 끝난 뒤 최종 확인(한 번만)"],
                           "고객 수": [len(P["y_tr"]), len(P["y_va"]), len(P["y_te"])],
                           "연체 고객": [int(P["y_tr"].sum()), int(P["y_va"].sum()), int(P["y_te"].sum())],
                           "연체율": [P["y_tr"].mean(), P["y_va"].mean(), P["y_te"].mean()]})
        table(sp, {"고객 수": "{:,}", "연체 고객": "{:,}", "연체율": "{:.2%}"})
        st.caption("층화 추출로 6:2:2로 나눴습니다. 세 세트의 연체율이 같게 유지되어, 검증용·평가용 성과가 실제 고객 구성에서의 성과를 그대로 반영합니다. 세 세트에 겹치는 고객은 없습니다.")

        st.markdown("#### 전처리 내용")
        pre = pd.DataFrame([
            ("값이 같은 행", "삭제하지 않음", "고객번호가 다르면 다른 고객으로 봄"),
            ("상환상태 0 이하 값(-2, -1, 0)", "모두 0(연체 없음)으로 합침", "세 값의 연체율에 순서가 없음. 1 이상은 연체 개월 수라 그대로 둠"),
            ("과납(청구액 음수)", "원래 값 유지", "과납 고객과 청구액 0인 고객은 연체율이 다른 집단"),
            ("금액 변수의 큰 값", "자르지 않고 유지", "계산으로 생긴 값이 아니라 실제 고객 정보"),
            ("상환 비율(2개)", "1을 넘으면 1로, 갚을 금액이 없던 달도 1", "1이면 이미 전액 상환. 그 이상의 크기는 직전 청구액이 작아서 생긴 숫자"),
            ("단위 맞추기", "표준화(평균 0, 표준편차 1)", "평균·표준편차는 학습용에서만 계산"),
            ("빈칸", f"금액은 학습용 중앙값, 상환상태는 학습용 최빈값 (채운 고객: 학습 {P['filled']['tr']:,}명, 검증 {P['filled']['va']:,}명, 평가 {P['filled']['te']:,}명)", "금액은 한쪽으로 치우쳐 평균보다 중앙값이 대표적"),
            ("정보 부족 고객", f"핵심 항목 절반 이상이 비면 분석에서 분리 ({len(P['lack']):,}명)", "추측으로 채운 값으로 연락 순서를 정하지 않기 위함"),
            ("연체 고객이 적은 불균형", "고객 수를 인위적으로 맞추지 않고 cut-off로 조정", "확률이 실제 비율에 맞아야 돈으로 계산할 수 있음"),
        ], columns=["항목", "처리", "이유"])
        table(pre)
        with st.expander("모형에 넣는 변수 14개와 제외한 변수"):
            st.write("**넣는 변수**: " + ", ".join(core.kor(f) for f in core.FEATURES))
            st.write("**제외한 변수**: 성별·결혼 여부·나이(연체와 관련성이 낮고, 금융위원회 금융분야 AI 가이드라인의 공정성 원칙에 따라 차별 소지를 없앰), "
                     "학력(감사원이 2012년 학력별 신용평가를 부적절하다고 지적), 과거 달의 청구액·상환상태·상환액(최근 달과 거의 같은 정보라 파생 변수로 요약).")

        st.divider()
        st.markdown("#### 비용과 효과 가정")
        st.warning("아래 값은 공개 자료와 해외 연구를 참고한 **분석용 가정**입니다. 실제 도입 시에는 협력 금융사의 단가, 인력, 고객 반응 자료에 맞춰 조정해야 합니다. 값을 바꾸면 5~6단계 결과가 바로 다시 계산됩니다.")
        a, b, c = st.columns(3)
        with a:
            st.markdown("**1단계: 문자·앱 알림**")
            cfg["sms_krw"] = st.number_input("문자 1건 비용(원)", 0.0, 1000.0, float(cfg["sms_krw"]), 1.0, help="기업용 장문 문자 공개 요금표 최저 27.1~29.6원(삼성SDS, 2023.3.1 시행 약관). 비교값 25원, 40원")
            cfg["sms_eff_pct"] = st.number_input("문자로 연체를 막는 비율(%)", 0.0, 100.0, float(cfg["sms_eff_pct"]), 1.0, help="해외 실험에서 약 7~14%. 일반 문자는 효과가 없었다는 실험도 있어 0%도 확인해 보세요.")
        with b:
            st.markdown("**2단계: 담당자 개별 안내**")
            cfg["call_krw"] = st.number_input("개별 안내 1명 비용(원)", 0.0, 100000.0, float(cfg["call_krw"]), 100.0, help="5분 × 시간당 18,000원으로 가정. 다시 거는 경우를 고려하면 3,000원")
            cfg["call_mult"] = st.number_input("개별 안내 효과 (문자의 몇 배)", 1.0, 10.0, float(cfg["call_mult"]), 0.5, help="직접 비교한 실험은 없음. 간접 근거의 범위는 1~4배. 1배면 개별 안내를 할 이유가 없어집니다.")
            cfg["false_krw"] = st.number_input("정상 고객에게 안내했을 때 추가 손해(원)", 0.0, 100000.0, float(cfg["false_krw"]), 100.0, help="고객 불만 비용. 근거 자료가 없어 기본 0원")
        with c:
            st.markdown("**손실과 인력**")
            cfg["loss_pct"] = st.number_input("연체 시 손실률(청구액의 %)", 0.0, 100.0, float(cfg["loss_pct"]), 1.0, help="저축은행은 1개월 이상 연체 시 충당금 최저 적립률이 1%에서 10%로 올라 9%p가 추가 비용. 3개월 이상 20%, 바젤 기준 부도 시 45%")
            cfg["cap_pct"] = st.number_input("개별 안내 가능 인원(고객의 %)", 0.1, 100.0, float(cfg["cap_pct"]), 0.5, help="담당자가 한 달에 직접 안내할 수 있는 고객 비율")
            if st.button("기본값으로 되돌리기"):
                for k_ in ["sms_krw", "call_krw", "loss_pct", "sms_eff_pct", "call_mult", "false_krw", "cap_pct"]:
                    cfg[k_] = DEFAULT_CFG[k_]
                st.rerun()
        C = cost_dict()
        st.caption(esc(f"데이터 단위로 바꾸면: 문자 1건 {C['sms_cost']:,.2f} {cfg['unit_name']}, 개별 안내 1명 {C['call_cost']:,.2f} {cfg['unit_name']} (데이터 1단위 = {cfg['krw_per_unit']:,.2f}원). "
                       f"개별 안내의 예방 효과는 {core.call_effect(C):.0%}로 계산됩니다."))
        ex_e = float(np.median(P["e_va"][P["e_va"] > 0])) if (P["e_va"] > 0).any() else 0.0
        be = float(core.breakeven_prob(np.array([ex_e]), C)[0])
        st.info(esc(f"**이 가정의 뜻** · 청구액이 {money(ex_e)}(중앙값)인 고객은 연체 확률이 {be:.2%} 이상이면 개별 안내하는 것이 이득입니다. "
                    "청구액이 클수록 이 기준은 낮아집니다. 그래서 확률만이 아니라 금액까지 함께 봅니다."))


# ══════════════════════════════════════════════════════════════
# 4. 모형 학습·비교
# ══════════════════════════════════════════════════════════════
elif page == PAGES[3]:
    header("4단계", "모형 학습과 비교", "같은 분할, 같은 전처리에서 세 모형을 학습하고 비교합니다. 로지스틱 회귀가 기준 모형입니다.")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        best = T["best"]
        st.markdown("#### 최종 모형")
        k = st.columns([1.3, 1, 1, 1])
        card(k[0], "선택한 모형", core.MODEL_NAMES[D["chosen"]].split("(")[0], best[D["chosen"]]["설정"])
        te = D["perf"][(D["perf"]["모형"] == core.MODEL_NAMES[D["chosen"]]) & (D["perf"]["데이터"] == "평가용(Test)")].iloc[0]
        card(k[1], "평가용 AUC", f"{te['AUC']:.4f}", "1에 가까울수록 좋음")
        card(k[2], "평가용 민감도 (cut-off 0.50)", f"{te['민감도(재현율)']:.2f}", "연체 고객 중 찾아낸 비율")
        card(k[3], "평가용 정확도 (cut-off 0.50)", f"{te['정확도']:.2f}", "전체 중 맞힌 비율")
        st.write("")
        sm = D["summary"].drop(columns=["key"]).copy()
        sm["검증용 예상 절감액"] = conv(sm["검증용 예상 절감액"])
        table(sm.rename(columns={"검증용 예상 절감액": f"검증용 예상 절감액({U})"}), {"검증용 AUC": "{:.4f}", f"검증용 예상 절감액({U})": money_fmt()})
        st.success(f"**선택 이유** · {D['why']}")
        st.caption("선택 기준: 검증용 예상 절감액이 가장 큰 모형. 다만 로지스틱 회귀와의 차이가 5% 미만이면, 고객별 사유를 설명할 수 있는 로지스틱 회귀를 고릅니다. 평가용 데이터는 선택에 쓰지 않습니다.")

        with st.expander("모형 설정 근거 보기 (설정별 검증용 성능)"):
            tr = T["tried"]
            tree = tr[tr["key"] == "tree"].copy()
            tree["깊이"] = tree["_params"].map(lambda p: p["깊이"])
            tree["잎 최소 고객"] = tree["_params"].map(lambda p: f"잎 최소 {p['잎 최소 고객']}명")
            long = tree.melt(id_vars=["깊이", "잎 최소 고객"], value_vars=["학습용 AUC", "검증용 AUC"], var_name="데이터", value_name="AUC")
            sel_leaf = f"잎 최소 {best['tree']['_params']['잎 최소 고객']}명"
            ch = alt.Chart(long[long["잎 최소 고객"] == sel_leaf]).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
                x=alt.X("깊이:O", title="나무 깊이", axis=alt.Axis(labelAngle=0)), y=alt.Y("AUC:Q", scale=alt.Scale(zero=False), title="AUC"),
                color=alt.Color("데이터:N", scale=alt.Scale(domain=["검증용 AUC", "학습용 AUC"], range=[BLUE, GRAY]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["깊이:O", "데이터:N", alt.Tooltip("AUC:Q", format=".4f")]).properties(height=280, title=f"의사결정나무 깊이별 AUC ({sel_leaf})")
            st.altair_chart(ch, width="stretch")
            st.write(f"의사결정나무는 **{best['tree']['설정']}** 을 골랐습니다. 깊이를 늘리면 학습용 AUC는 계속 오르지만 검증용 AUC는 더 오르지 않고, 둘의 차이(과적합)만 커집니다. "
                     "그래서 검증용 AUC가 최고값에서 0.005 이내인 설정 중 가장 얕은 나무를 고릅니다. 얕을수록 담당자가 규칙을 읽기 쉽습니다.")
            table(tr.drop(columns=["key", "_params"]), {"학습용 AUC": "{:.4f}", "검증용 AUC": "{:.4f}", "차이(학습−검증)": "{:.4f}"}, height=320)

        st.divider()
        st.markdown("#### 학습용과 평가용 성과 (cut-off 0.50)")
        table(D["perf"], {c: "{:.2f}" for c in ["정확도", "정밀도", "민감도(재현율)", "특이도", "F1"]} | {"AUC": "{:.4f}"})
        gap = D["perf"].pivot(index="모형", columns="데이터", values="AUC")
        st.caption(f"학습용과 평가용의 AUC 차이는 최대 {(gap['학습용(Train)'] - gap['평가용(Test)']).max():.4f}입니다. 차이가 작을수록 새 고객에게도 비슷하게 통합니다. "
                   "민감도는 재현율과 같은 말로, 실제 연체 고객 중 찾아낸 비율입니다.")

        st.markdown("#### 최종 모형: 학습용·검증용·평가용 한눈에 비교")
        ft = core.final_table(T, D)
        mets = ["정확도", "정밀도", "재현율(민감도)", "F1", "AUC"]
        cols = st.columns(ft["cut-off"].nunique())
        for col, cname in zip(cols, ft["cut-off"].unique()):
            long = ft[ft["cut-off"] == cname].melt(id_vars=["데이터"], value_vars=mets, var_name="지표", value_name="값")
            long["표시"] = long["값"].map(lambda v: f"{v:.2f}")
            enc = dict(x=alt.X("지표:N", sort=mets, title=None, axis=alt.Axis(labelAngle=0)),
                       xOffset=alt.XOffset("데이터:N", sort=["학습용(Train)", "검증용(Valid)", "평가용(Test)"]),
                       y=alt.Y("값:Q", title="지표 값(0~1)", scale=alt.Scale(domain=[0, 1.08])))
            bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                **enc, color=alt.Color("데이터:N", scale=alt.Scale(domain=["학습용(Train)", "검증용(Valid)", "평가용(Test)"], range=[GRAY, BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["데이터:N", "지표:N", alt.Tooltip("값:Q", format=".2f")])
            txt = alt.Chart(long).mark_text(dy=-6, fontSize=10, color="#191919").encode(**enc, text="표시:N")
            col.markdown(f"**cut-off {cname}**")
            col.altair_chart((bars + txt).properties(height=270), width="stretch")
        table(ft, {c: "{:.2f}" for c in ["정확도", "정밀도", "재현율(민감도)", "특이도", "F1"]} | {"AUC": "{:.4f}"} | {c: "{:,}" for c in ["고객 수", "TP", "FN", "FP", "TN"]})
        st.caption(f"세 데이터의 값이 비슷하면 과적합이 크지 않다는 뜻입니다. 보고하는 최종 성과는 평가용 값입니다. cut-off {D['cut']:.2f}는 검증용에서 비용이 가장 낮은 값으로, "
                   "F1이나 정확도가 가장 높은 지점과 다릅니다. 놓친 연체가 헛된 연락보다 훨씬 비싸기 때문입니다. 자세한 비교는 5단계에 있습니다.")

        a, b = st.columns(2)
        with a:
            st.markdown("#### ROC 곡선 (평가용)")
            rows = []
            for key in best:
                fpr, tpr, _ = roc_curve(T["y_te"], T["proba"][key]["te"])
                idx = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
                rows.append(pd.DataFrame({"fpr": fpr[idx], "tpr": tpr[idx], "모형": core.MODEL_NAMES[key]}))
            roc = pd.concat(rows)
            names = [core.MODEL_NAMES[k_] for k_ in ["logit", "tree", "mlp"]]
            line = alt.Chart(roc).mark_line(strokeWidth=2).encode(
                x=alt.X("fpr:Q", title="1 − 특이도 (정상 고객을 연체로 잘못 본 비율)"), y=alt.Y("tpr:Q", title="민감도 (연체 고객을 찾아낸 비율)"),
                color=alt.Color("모형:N", scale=alt.Scale(domain=names, range=[BLUE, ORANGE, AQUA]), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["모형:N", alt.Tooltip("fpr:Q", format=".2f", title="1 − 특이도"), alt.Tooltip("tpr:Q", format=".2f", title="민감도")])
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 4], color=RULE).encode(x="x:Q", y="y:Q")
            st.altair_chart((diag + line).properties(height=360), width="stretch")
            st.caption("왼쪽 위로 볼록할수록 좋은 모형입니다. 점선은 무작위로 고를 때입니다.")
        with b:
            st.markdown("#### 혼동행렬 (평가용, 최종 모형)")
            cut = st.slider("cut-off (이 확률 이상이면 연체로 예측)", 0.01, 0.90, 0.50, 0.01)
            m = core.metrics_at(T["y_te"], D["p_te"], cut)
            n = len(T["y_te"])
            cm = pd.DataFrame([
                {"실제": "실제: 정상 납부", "예측": "예측: 정상", "칸": "TN", "n": m["TN"]}, {"실제": "실제: 정상 납부", "예측": "예측: 연체", "칸": "FP", "n": m["FP"]},
                {"실제": "실제: 연체 발생", "예측": "예측: 정상", "칸": "FN", "n": m["FN"]}, {"실제": "실제: 연체 발생", "예측": "예측: 연체", "칸": "TP", "n": m["TP"]}])
            cm["글"] = cm.apply(lambda r: f"{r['칸']}  {r['n']:,}명 ({r['n'] / n:.2%})", axis=1)
            basech = alt.Chart(cm).encode(x=alt.X("예측:N", title=None, sort=["예측: 정상", "예측: 연체"], axis=alt.Axis(labelAngle=0, orient="top")), y=alt.Y("실제:N", title=None, sort=["실제: 정상 납부", "실제: 연체 발생"]))
            heat = basech.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color("n:Q", scale=alt.Scale(range=["#eef7fe", "#8cc6f2"]), legend=None), tooltip=["칸:N", alt.Tooltip("n:Q", format=",", title="고객 수")])
            txt = basech.mark_text(fontSize=14).encode(text="글:N", color=alt.value("#16324a"))
            st.altair_chart((heat + txt).properties(height=230), width="stretch")
            mm = st.columns(5)
            for col, name in zip(mm, ["민감도(재현율)", "특이도", "정확도", "정밀도", "F1"]):
                col.markdown(f"<div class='sub'>{name.replace('(재현율)', '')}</div><div class='big'>{m[name]:.2f}</div>", unsafe_allow_html=True)
            st.caption("**FN**(연체할 고객을 놓침)이 가장 비싼 실수이고, **FP**(정상 고객에게 헛된 연락)는 싼 실수입니다. cut-off를 낮추면 FN이 줄고 FP가 늘어납니다.")

        st.divider()
        st.markdown("#### 무엇을 보고 판단하나요 (로지스틱 회귀 계수)")
        lg = best["logit"]["_est"]
        cf = pd.DataFrame({"변수": [core.kor(f) for f in core.FEATURES], "계수": lg.coef_[0]})
        cf["방향"] = np.where(cf["계수"] >= 0, "연체 확률을 올림", "연체 확률을 내림")
        ch = alt.Chart(cf).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("변수:N", sort=alt.EncodingSortField("계수", order="descending"), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            x=alt.X("계수:Q", title="표준화 계수 (클수록 영향이 큼)"),
            color=alt.Color("방향:N", scale=alt.Scale(domain=["연체 확률을 올림", "연체 확률을 내림"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["변수:N", alt.Tooltip("계수:Q", format=".2f")]).properties(height=30 * len(cf))
        st.altair_chart(ch, width="stretch")
        st.caption("계수는 다른 변수가 같을 때의 영향입니다. 관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다. 이 계수로 6단계 명단의 고객별 사유를 만듭니다.")


# ══════════════════════════════════════════════════════════════
# 5. cut-off·전략 비교
# ══════════════════════════════════════════════════════════════
elif page == PAGES[4]:
    header("5단계", "cut-off와 전략 비교", "정확도가 아니라 돈으로 기준을 정하고, 현재 방식과 예상 절감액을 비교합니다.")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        y_va, e_va, p_va = T["y_va"].values, T["e_va"], D["p_va"]
        y_te, e_te, p_te = T["y_te"].values, T["e_te"], D["p_te"]

        st.markdown("#### ① 개별 안내 대상을 cut-off 하나로 정한다면 (검증용)")
        fine = core.call_cutoff_table(y_va, p_va, e_va, C, np.round(np.arange(0.01, 0.91, 0.01), 2))
        avg_fn = float((e_va * C["loss_rate"] * (core.call_effect(C) - C["sms_effect"]))[y_va == 1].mean())
        ratio = avg_fn / C["call_cost"] if C["call_cost"] > 0 else float("inf")
        k = st.columns(4)
        card(k[0], "놓친 연체 1명의 평균 손해", money(avg_fn), "개별 안내로 더 막을 수 있었던 손실")
        card(k[1], "헛된 안내 1명의 손해", money(C["call_cost"] + C["false_alarm"]), "안내 비용 + 추가 손해")
        card(k[2], "두 실수의 비용 차이", f"{ratio:,.2f}배" if np.isfinite(ratio) else "-", "놓친 연체가 더 비쌈" if ratio > 1 else "헛된 안내가 더 비쌈")
        card(k[3], "비용이 가장 낮은 cut-off", f"{D['cut']:.2f}", f"F1 최고 {fine.loc[fine['F1'].idxmax(), 'cut-off']:.2f} · 정확도 최고 {fine.loc[fine['정확도'].idxmax(), 'cut-off']:.2f}")
        st.write("")
        a, b = st.columns(2)
        with a:
            d = fine.assign(비용=conv(fine["총 예상 비용"]))
            line = alt.Chart(d).mark_line(color=BLUE, strokeWidth=2).encode(
                x=alt.X("cut-off:Q", title="cut-off (이 확률 이상이면 개별 안내)"), y=alt.Y("비용:Q", title=f"총 예상 비용({U})", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("cut-off:Q", format=".2f"), alt.Tooltip("비용:Q", format=",.0f", title=f"총 예상 비용({U})"), alt.Tooltip("개별 안내 인원:Q", format=",")])
            rule = alt.Chart(pd.DataFrame({"x": [D["cut"]], "t": [f"비용 최소 {D['cut']:.2f}"]})).mark_rule(color=ORANGE, strokeDash=[6, 4]).encode(x="x:Q")
            rt = alt.Chart(pd.DataFrame({"x": [D["cut"]], "t": [f"비용 최소 {D['cut']:.2f}"]})).mark_text(align="left", dx=6, color="#191919").encode(x="x:Q", y=alt.value(12), text="t:N")
            st.markdown("**cut-off별 총 예상 비용**")
            st.altair_chart((line + rule + rt).properties(height=300), width="stretch")
        with b:
            long = fine.melt(id_vars="cut-off", value_vars=["민감도(재현율)", "특이도", "정밀도"], var_name="지표", value_name="값")
            ch = alt.Chart(long).mark_line(strokeWidth=2).encode(
                x=alt.X("cut-off:Q", title="cut-off"), y=alt.Y("값:Q", title="지표 값(0~1)"),
                color=alt.Color("지표:N", scale=alt.Scale(domain=["민감도(재현율)", "특이도", "정밀도"], range=[BLUE, ORANGE, AQUA]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["지표:N", alt.Tooltip("cut-off:Q", format=".2f"), alt.Tooltip("값:Q", format=".2f")])
            st.markdown("**cut-off별 성과 지표**")
            st.altair_chart(ch.properties(height=300), width="stretch")
        show_cuts = sorted(set([0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, D["cut"]]))
        ct = fine[fine["cut-off"].round(2).isin([round(c, 2) for c in show_cuts])].copy()
        ct["총 예상 비용"] = conv(ct["총 예상 비용"])
        table(ct.rename(columns={"총 예상 비용": f"총 예상 비용({U})"}),
              {"cut-off": "{:.2f}", "개별 안내 인원": "{:,}", "놓친 연체(FN)": "{:,}", "헛된 안내(FP)": "{:,}", f"총 예상 비용({U})": money_fmt()}
              | {c: "{:.2f}" for c in ["민감도(재현율)", "특이도", "정확도", "정밀도", "F1"]})
        n_star = int((p_va >= D["cut"]).sum())
        st.info(f"**해석** · 비용만 보면 cut-off {D['cut']:.2f}일 때가 가장 좋지만, 이 기준이면 검증용 {len(p_va):,}명 중 {n_star:,}명({n_star / len(p_va):.2%})에게 개별 안내를 해야 합니다. "
                f"담당자 인원으로는 불가능한 경우가 많습니다. 그리고 cut-off 하나는 청구액이 큰 고객과 작은 고객에게 같은 기준을 씁니다. "
                f"그래서 아래처럼 **고객별 기대 절감액이 큰 순서로 인원 한도까지** 고릅니다.")

        st.divider()
        st.markdown("#### ② 현재 방식과 제안 방식 비교 (평가용)")
        K = int(round(len(y_te) * cfg["cap_pct"] / 100))
        st.write(f"평가용 고객 {len(y_te):,}명, 개별 안내 가능 인원 {K:,}명(고객의 {cfg['cap_pct']:.1f}%) 기준입니다. "
                 "**현재 방식**은 이미 연체 중인 고객에게만 문자를 보내고 연체가 긴 순서로 개별 안내합니다. "
                 "**제안 방식**은 기대 절감액이 문자 비용보다 큰 고객 모두에게 문자를 보내고, 기대 절감액이 큰 순서로 개별 안내합니다.")
        cur = core.current_plan(T["F_te"]["PAY_0_RAW"].values, e_te, K)
        new = core.make_plan(p_te, e_te, C, K)
        none = lambda s: np.zeros(len(s), bool)
        r_cur, r_new = core.realized_saving(y_te, e_te, *cur, C), core.realized_saving(y_te, e_te, *new, C)
        r_cur_s, r_new_s = core.realized_saving(y_te, e_te, cur[0], none(cur[0]), C), core.realized_saving(y_te, e_te, new[0], none(new[0]), C)
        base_loss = core.baseline_loss(y_te, e_te, C)
        diff = r_new["예상 절감액"] - r_cur["예상 절감액"]
        k = st.columns(4)
        card(k[0], "아무 연락도 안 할 때 예상 손실", money(base_loss), f"실제 연체 {int(y_te.sum()):,}명")
        card(k[1], "현재 방식 예상 절감액", money(r_cur["예상 절감액"]), f"문자 {r_cur['문자 인원']:,}명 · 개별 안내 {r_cur['개별 안내 인원']:,}명")
        card(k[2], "제안 방식 예상 절감액", money(r_new["예상 절감액"]), f"문자 {r_new['문자 인원']:,}명 · 개별 안내 {r_new['개별 안내 인원']:,}명")
        pct_txt = f"{diff / r_cur['예상 절감액']:+.2%}" if r_cur["예상 절감액"] > 0 else "현재 방식은 절감액이 0 이하"
        card(k[3], "제안 방식이 더 절감", money(diff), pct_txt)
        st.write("")
        a, b = st.columns([1, 1.25])
        with a:
            st2 = pd.DataFrame([
                {"방식": "현재 방식", "단계": "① 문자 단계", "절감액": conv(r_cur_s["예상 절감액"])}, {"방식": "현재 방식", "단계": "② 개별 안내의 추가분", "절감액": conv(r_cur["예상 절감액"] - r_cur_s["예상 절감액"])},
                {"방식": "제안 방식", "단계": "① 문자 단계", "절감액": conv(r_new_s["예상 절감액"])}, {"방식": "제안 방식", "단계": "② 개별 안내의 추가분", "절감액": conv(r_new["예상 절감액"] - r_new_s["예상 절감액"])}])
            ch = alt.Chart(st2).mark_bar(stroke="white", strokeWidth=2).encode(
                x=alt.X("방식:N", title=None, sort=["현재 방식", "제안 방식"], axis=alt.Axis(labelAngle=0)), y=alt.Y("절감액:Q", title=f"예상 절감액({U})"),
                color=alt.Color("단계:N", scale=alt.Scale(domain=["① 문자 단계", "② 개별 안내의 추가분"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top", title=None)),
                order=alt.Order("단계:N"), tooltip=["방식:N", "단계:N", alt.Tooltip("절감액:Q", format=",.0f")])
            st.altair_chart(ch.properties(height=320), width="stretch")
        with b:
            st.write("**차이가 나는 곳**")
            st.write("- **문자 단계**: 제안 방식은 지금 정상인 고객에게도 넓게 보냅니다. 문자는 싸기 때문에 대상을 좁힐 이유가 작습니다. 넓게 보낸다는 방침 자체가 효과의 대부분이고, 여기서는 모형의 역할이 작습니다.")
            st.write(f"- **개별 안내 단계**: 같은 {K:,}명이라도 연체 확률과 청구액을 함께 보고 고르면, 막을 수 있는 손실이 큰 고객이 뽑힙니다. 모형의 가치는 여기서 나옵니다.")
            st.write(f"- 개별 안내 대상의 평균 청구액은 현재 방식 {money(e_te[cur[1]].mean() if cur[1].any() else 0)}, 제안 방식 {money(e_te[new[1]].mean() if new[1].any() else 0)}입니다.".replace("$", "\\$"))
        cmp = pd.DataFrame([{"방식": "현재 방식", **r_cur}, {"방식": "제안 방식", **r_new}])
        for c_ in ["막은 손실", "연락 비용", "예상 절감액"]:
            cmp[c_] = conv(cmp[c_])
        table(cmp.rename(columns={c_: f"{c_}({U})" for c_ in ["막은 손실", "연락 비용", "예상 절감액"]}),
              {"문자 인원": "{:,}", "개별 안내 인원": "{:,}", "개별 안내 중 실제 연체": "{:,}"} | {f"{c_}({U})": money_fmt() for c_ in ["막은 손실", "연락 비용", "예상 절감액"]})
        st.caption("예상 절감액은 실제 절감액이 아니라 3단계의 가정에 따른 예상값입니다. 데이터에 연락·반응 기록이 없기 때문입니다.")

        st.markdown("#### ③ 개별 안내 가능 인원이 달라지면")
        rows = []
        for pc in [1, 2, 3, 5, 8, 10, 15]:
            kk = max(1, int(round(len(y_te) * pc / 100)))
            for nm, pl in [("현재 방식", core.current_plan(T["F_te"]["PAY_0_RAW"].values, e_te, kk)), ("제안 방식", core.make_plan(p_te, e_te, C, kk))]:
                rows.append({"개별 안내 가능 인원": f"{kk:,}명", "순서": kk, "방식": nm, "절감액": conv(core.realized_saving(y_te, e_te, *pl, C)["예상 절감액"])})
        capd = pd.DataFrame(rows)
        ch = alt.Chart(capd).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("개별 안내 가능 인원:N", sort=alt.EncodingSortField("순서"), title="개별 안내 가능 인원", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("방식:N", sort=["현재 방식", "제안 방식"]), y=alt.Y("절감액:Q", title=f"예상 절감액({U})"),
            color=alt.Color("방식:N", scale=alt.Scale(domain=["현재 방식", "제안 방식"], range=[GRAY, BLUE]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["방식:N", "개별 안내 가능 인원:N", alt.Tooltip("절감액:Q", format=",.0f")])
        st.altair_chart(ch.properties(height=300), width="stretch")

        st.markdown("#### ④ 가정을 바꾸면 결론이 달라지나요")
        scen = [("지금 설정", {}), ("손실률 20%", {"loss_rate": 0.20}), ("손실률 45%", {"loss_rate": 0.45}),
                ("문자 효과 0% (개별 안내 효과 10%)", {"sms_effect": 0.0, "call_effect_abs": 0.10}), ("문자 효과 14%", {"sms_effect": 0.14}),
                ("개별 안내 효과 1배", {"call_mult": 1.0}), ("개별 안내 효과 4배", {"call_mult": 4.0}),
                ("개별 안내 비용 2배", {"call_cost": C["call_cost"] * 2}), ("정상 고객 추가 손해 1,500원", {"false_alarm": 1500 / cfg["krw_per_unit"]})]
        rows = []
        for nm, chg in scen:
            c2 = dict(C, **chg)
            a_ = core.realized_saving(y_te, e_te, *core.current_plan(T["F_te"]["PAY_0_RAW"].values, e_te, K), c2)
            b_ = core.realized_saving(y_te, e_te, *core.make_plan(p_te, e_te, c2, K), c2)
            rows.append({"가정": nm, f"현재 방식({U})": conv(a_["예상 절감액"]), f"제안 방식({U})": conv(b_["예상 절감액"]), f"차이({U})": conv(b_["예상 절감액"] - a_["예상 절감액"]),
                         "제안: 문자 인원": b_["문자 인원"], "제안: 개별 안내 인원": b_["개별 안내 인원"]})
        sens = pd.DataFrame(rows)
        table(sens, {f"현재 방식({U})": money_fmt(), f"제안 방식({U})": money_fmt(), f"차이({U})": money_fmt(), "제안: 문자 인원": "{:,}", "제안: 개별 안내 인원": "{:,}"})
        n_win = int((sens[f"차이({U})"] > 0).sum())
        st.info(f"**해석** · {len(sens)}가지 가정 중 {n_win}가지에서 제안 방식의 예상 절감액이 더 큽니다. 절감액의 크기는 가정에 따라 크게 달라지므로 금액 자체를 약속할 수는 없습니다. "
                "개별 안내 효과가 문자와 같다면(1배) 개별 안내는 하지 않고 문자만 보내는 것이 낫습니다.")


# ══════════════════════════════════════════════════════════════
# 6. 이번 달 관리 명단
# ══════════════════════════════════════════════════════════════
elif page == PAGES[5]:
    header("6단계", "이번 달 관리 명단", "이번 달 고객 파일을 올리면 누구에게 문자를 보내고 누구에게 담당자가 개별 안내할지 정해 드립니다. 정답 열은 없어도 됩니다.")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        R = {**T, **D}
        a, b = st.columns([1.4, 1])
        with a:
            up = st.file_uploader("이번 달 고객 파일 (CSV 또는 엑셀)", type=["csv", "xlsx", "xls"], key="month_up")
            if up is not None and st.session_state.get("month_up_id") != up.file_id:   # 새로 올린 파일일 때만 반영
                st.session_state.update(month_bytes=up.getvalue(), month_name=up.name, month_up_id=up.file_id)
        with b:
            st.write("파일이 없다면 예시로 확인할 수 있습니다.")
            if st.button("예시: 이번 달 고객 1,000명", width="stretch"):
                st.session_state.update(month_bytes=sample_bytes("sample_this_month.csv"), month_name="예시: 이번 달 고객 1,000명")
            if st.button("예시: 분포가 달라진 가상 상황", width="stretch"):
                st.session_state.update(month_bytes=sample_bytes("sample_this_month_shift.csv"), month_name="예시: 분포가 달라진 가상 상황")
        if st.session_state.get("month_bytes") is None:
            st.info("이번 달 고객 파일을 올리거나 예시를 선택해 주세요.")
            st.stop()
        try:
            new_raw = read_bytes(st.session_state["month_bytes"], st.session_state["month_name"])
            S, lack = core.score_new(R, new_raw)
        except Exception as e:
            st.error(f"이 파일로는 명단을 만들 수 없습니다. {e}")
            st.stop()
        if len(S) == 0:
            st.error("확률을 계산할 수 있는 고객이 없습니다. 파일을 확인해 주세요.")
            st.stop()

        p, e = S["_p"].to_numpy(), core.exposure_of(S)
        n_fill = int((S["_filled"] > 0).sum())
        st.markdown(f"#### {st.session_state['month_name']}")
        st.write(f"**예측 가능 {len(S):,}명, 정보 부족 {len(lack):,}명.** 예측 가능 고객 중 {n_fill:,}명은 빈칸을 학습용 값으로 채워 계산했습니다.")
        K = st.number_input("이번 달 개별 안내 가능 인원(명)", 0, len(S), int(round(len(S) * cfg["cap_pct"] / 100)), 10)
        sms, call = core.make_plan(p, e, C, K)
        cur = core.current_plan(S["PAY_0_RAW"].to_numpy(), e, K)
        ex_new, ex_cur = core.expected_saving(p, e, sms, call, C), core.expected_saving(p, e, *cur, C)
        k = st.columns(4)
        card(k[0], "문자·앱 알림 대상", f"{int(sms.sum()):,}명", f"그중 지금 연체가 아닌 고객 {int((sms & (S['PAY_0_RAW'].to_numpy() <= 0)).sum()):,}명")
        card(k[1], "담당자 개별 안내 대상", f"{int(call.sum()):,}명", f"한도 {K:,}명")
        card(k[2], "기대 절감액", money(ex_new["기대 절감액"]), f"연락 비용 {money(ex_new['연락 비용'])}")
        card(k[3], "현재 방식보다", money(ex_new["기대 절감액"] - ex_cur["기대 절감액"]), f"현재 방식 기대 절감액 {money(ex_cur['기대 절감액'])}")
        st.caption("기대 절감액은 예측 확률과 3단계 가정으로 계산한 기대값입니다. 실제 결과는 다를 수 있습니다.")

        gain = core.call_gain(p, e, C)
        be = core.breakeven_prob(e, C)
        id_col = next((c for c in core.ID_LIKE if c in S.columns), None)
        lst = pd.DataFrame({
            "고객번호": S[id_col].to_numpy() if id_col else np.arange(1, len(S) + 1),
            "연락 단계": np.where(call, "개별 안내", np.where(sms, "문자", "연락 없음")),
            "연체 확률": p, f"최근 청구액({U})": conv(e), "손익분기 확률": be, f"개별 안내 기대 절감액({U})": conv(gain),
            "비고": np.where(S["_filled"].to_numpy() > 0, "채운 값 있음", ""),
            "주요 사유": core.reasons(R["scaler"], R["best"]["logit"]["_est"], S), "_gain": gain})
        lst = lst.sort_values(["_gain"], ascending=False).drop(columns="_gain")
        lst.insert(0, "순위", range(1, len(lst) + 1))
        st.markdown("#### 관리 명단")
        f1, f2 = st.columns([2, 1])
        stages = f1.multiselect("연락 단계", ["개별 안내", "문자", "연락 없음"], default=["개별 안내", "문자"])
        only_ok = f2.checkbox("빈칸을 채운 고객만 보기")
        view = lst[lst["연락 단계"].isin(stages)]
        if only_ok:
            view = view[view["비고"] != ""]
        fmt = {"순위": "{:,}", "연체 확률": "{:.2%}", f"최근 청구액({U})": money_fmt(), "손익분기 확률": "{:.2%}", f"개별 안내 기대 절감액({U})": money_fmt()}
        st.dataframe(view.head(2000).style.format(fmt), hide_index=True, width="stretch", height=430,
                     column_config={"주요 사유": st.column_config.TextColumn(width="large")})
        st.caption((f"{len(view):,}명 중 앞 2,000명만 화면에 보여 줍니다. 전체는 내려받기로 확인하세요. " if len(view) > 2000 else f"{len(view):,}명입니다. ")
                   + "순위는 개별 안내 기대 절감액이 큰 순서입니다. "
                   "손익분기 확률은 그 고객의 연체 확률이 이 값 이상이면 개별 안내가 이득이라는 뜻으로, 청구액이 클수록 낮습니다. "
                   "주요 사유는 로지스틱 회귀에서 그 고객의 연체 확률을 평균보다 끌어올린 변수입니다. 원인이 아니라 신호입니다.")
        st.download_button("명단 내려받기 (CSV)", lst.to_csv(index=False).encode("utf-8-sig"), "연체예방_관리명단.csv", "text/csv")

        if len(lack):
            st.markdown("#### 정보 부족 고객")
            st.warning(f"{len(lack):,}명은 상환상태·청구액 12개 항목 중 절반 이상이 비어 있어 확률을 계산하지 않았습니다. 추측으로 채운 값으로 연락 순서를 정하지 않기 위해서입니다. 원장을 확인한 뒤 다시 올려 주세요.")
            show_cols = [c for c in ([id_col] if id_col else []) + ["비어 있는 핵심 항목 수", "LIMIT_BAL"] + core.PAY + core.BILL[:2] if c in lack.columns]
            st.dataframe(lack[show_cols].style.format(na_rep="빈칸", precision=0, thousands=","), hide_index=True, width="stretch", height=220)
            st.download_button("정보 부족 고객 내려받기 (CSV)", lack.to_csv(index=False).encode("utf-8-sig"), "정보부족_고객.csv", "text/csv")

        st.divider()
        st.markdown("#### 분포 변화 점검")
        st.write("이번 달 고객의 분포가 학습 때와 얼마나 달라졌는지 PSI로 봅니다. 많이 달라졌다면 모형이 배운 것과 다른 고객이므로 다시 학습해야 합니다.")
        psi = core.psi_table(T["F_tr"], S)
        worst = psi.iloc[0]
        verdict = "안정" if worst["PSI"] < 0.10 else "주의" if worst["PSI"] < 0.25 else "재학습 권장"
        (st.success if verdict == "안정" else st.warning if verdict == "주의" else st.error)(
            f"**판정: {verdict}** · 가장 많이 달라진 변수는 '{worst['변수']}'(PSI {worst['PSI']:.2f})입니다. "
            + {"안정": "학습 때와 비슷한 고객입니다.", "주의": "일부 변수의 분포가 달라졌습니다. 결과를 볼 때 주의하세요.", "재학습 권장": "분포가 크게 달라졌습니다. 최근 데이터로 다시 학습하는 것을 권합니다."}[verdict])
        a, b = st.columns([1.4, 1])
        with a:
            bar = alt.Chart(psi).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                y=alt.Y("변수:N", sort=alt.EncodingSortField("PSI", order="descending"), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                x=alt.X("PSI:Q", title="PSI (0.10 미만 안정, 0.25 이상 재학습 권장)"), tooltip=["변수:N", alt.Tooltip("PSI:Q", format=".2f"), "판정:N"])
            rules = alt.Chart(pd.DataFrame({"x": [0.10, 0.25]})).mark_rule(strokeDash=[5, 4], color=RULE).encode(x="x:Q")
            st.altair_chart((bar + rules).properties(height=26 * len(psi) + 40), width="stretch")
        with b:
            table(psi, {"PSI": "{:.2f}"}, height=26 * len(psi) + 60)


# ══════════════════════════════════════════════════════════════
# 7. 가정·한계·출처
# ══════════════════════════════════════════════════════════════
else:
    header("참고", "가정, 한계, 출처", "이 도구의 결과를 읽을 때 알아야 할 내용입니다.")
    a, b = st.columns(2)
    with a:
        st.markdown("#### 이 도구가 하는 일")
        st.write("1. 고객별 **다음 달 연체 확률**을 예측합니다.\n"
                 "2. 확률에 청구액과 손실률을 곱해 **기대 절감액**을 계산합니다.\n"
                 "3. 문자는 넓게, 담당자 개별 안내는 기대 절감액이 큰 순서로 인원 한도까지 배정합니다.\n"
                 "4. 고객별 **사유**와 현재 방식 대비 **예상 절감액**을 보여 줍니다.")
        st.markdown("#### 지난 과제(대출 승인 심사)와 다른 점")
        table(pd.DataFrame([("시점", "대출 전 승인 심사", "대출 후 사후관리"), ("질문", "이 사람에게 빌려줄까", "이미 빌려준 고객 중 누구부터 챙길까"),
                            ("결과물", "승인/거절", "연락 순서 명단 + 사유 + 예상 절감액"), ("판단 기준", "분류 성과", "비대칭 비용을 돈으로 계산")],
                           columns=["구분", "지난 과제", "이 도구"]))
        st.markdown("#### 한계")
        st.write("- **데이터**: 예시 데이터는 2005년 대만 신용카드 고객입니다. 국내 저축은행 고객과 상품·시기·구성이 다르므로, 실제로는 해당 금융사의 데이터로 다시 학습해야 합니다.\n"
                 "- **가정**: 연락 비용, 손실률, 예방 효과는 공개 자료와 해외 연구를 참고한 값입니다. 국내에서 측정한 예방 효과 수치는 찾지 못했습니다. 금액은 예상값입니다.\n"
                 "- **모형**: 설명할 수 있는 로지스틱 회귀를 우선합니다. 예시 데이터의 평가용에서 다른 모형보다 AUC가 0.01~0.02 낮고 예상 절감액이 약 2% 작았습니다.\n"
                 "- **변수**: 소득, 다른 금융사 대출(다중채무), 신용점수가 데이터에 없습니다.\n"
                 "- **인과**: 연체할 가능성이 높은 고객을 찾을 뿐, 연락하면 실제로 연체가 줄어드는지는 실험으로 확인해야 합니다.\n"
                 "- **공정성**: 성별·결혼·학력·나이를 제외했지만, 도입 전 집단별 결과 점검이 필요합니다.")
    with b:
        st.markdown("#### 비용·효과 가정의 근거")
        table(pd.DataFrame([
            ("문자 비용 30원", "삼성SDS 기업용 대량 발송 요금표(2023.3.1 시행 약관) 장문 문자 최저 27.1~29.6원", "공개 요금표를 참고한 대용치"),
            ("개별 안내 1,500원", "상담·기록 5분 × 시간당 18,000원", "업무시간 가정"),
            ("손실률 9%", "저축은행 충당금 최저 적립률: 정상 1% → 요주의(1개월 이상 연체) 10%", "감독규정 기준"),
            ("문자 효과 10%", "인도네시아·브라질·우간다 문자 알림 실험에서 약 7~14%", "해외 실험"),
            ("개별 안내 효과 2배", "간접 근거의 범위 1~4배 안에서 고른 값", "가정"),
            ("정상 고객 추가 손해 0원", "실측 자료를 찾지 못함", "가정"),
        ], columns=["가정", "근거", "근거 수준"]))
        st.markdown("#### 출처")
        st.markdown(
            "- 데이터: [UCI, Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)\n"
            "- 공정성: [금융위원회 금융분야 AI 가이드라인(2021)](https://www.fsc.go.kr/no010101/76206), 신용정보법 제36조의2\n"
            "- 학력: [세계일보 2012.7.23, 감사원 금융권역별 감독실태](https://www.segye.com/newsView/20120723023137)\n"
            "- 한도 사용률: [myFICO](https://www.myfico.com/credit-education/amounts-owed/), [NICE평가정보](https://www.niceinfo.co.kr/creditrating/cb_score_1_4_1.nice)\n"
            "- 충당금: [이투데이 2016.11.29](https://www.etoday.co.kr/news/view/1420049), [이투데이 2023.9.13](https://www.etoday.co.kr/news/view/2284066)\n"
            "- 부도 시 손실률: [BIS 바젤 프레임워크 CRE32](https://www.bis.org/committees/bcbs/basel-framework/81364/chapter.pdf)\n"
            "- 문자 효과: [Bursztyn 외](https://www.nber.org/papers/w21611), [Medina 2021](https://ideas.repec.org/a/oup/rfinst/v34y2021i5p2580-2607..html), [Cadena·Schoar 2011](https://www.nber.org/papers/w17020)\n"
            "- 개별 안내 효과: [Karlan 외 2013](https://www.povertyactionlab.org/sites/default/files/research-paper/316_74%20text%20messages%20Aug2013.pdf), [Cochrane 2013](https://pubmed.ncbi.nlm.nih.gov/24310741/), [Choi 외 2025](https://www.nber.org/system/files/working_papers/w33669/w33669.pdf)")
        st.caption("분석 과정과 판단 근거는 분석 검증 노트북(연체예방_분석검증.ipynb)에 단계별로 정리되어 있습니다.")
