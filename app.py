"""
연체 예방 우선관리 - 웹앱 (app.py)

저축은행 여신 사후관리 담당자가 고객 파일을 올리면
 ① 학습용 데이터에서 변수별 분포와 연체율을 탐색하고
 ② 전처리 내용과 모형에 넣을 변수를 확인·조정하고
 ③ 세 모형(로지스틱 회귀·의사결정나무·신경망)을 같은 조건에서 학습·비교하고
 ④ 연락 비용과 막을 수 있는 손실을 돈으로 계산해
 ⑤ 이번 달 누구에게 문자를 보내고 누구에게 담당자가 개별 안내할지 명단을 만들고
 ⑥ 단계별 결과를 한 장의 분석 보고서(HTML·PDF)와 표 전체(엑셀)로 내려받는다.
    보고서의 해석 문장은 뒤에서 Gemini가 쉬운 말로 다듬는다(화면에는 드러내지 않음. 실패하면 규칙으로 만든 문장을 그대로 씀).

맨 앞 '개요' 화면에서 이 사이트의 개요, 사용자(타겟 정의), 학습 목표, 단계별 기능을 먼저 보여 준다.
'빠른 분석' 화면은 모형을 직접 만들지 않는 사용자를 위한 길이다: 추천 설정으로 한 번에 분석하고 결과·전략을 먼저 보여 준다(보고서와 표 내려받기는 마지막 8단계에서만).
분석 로직은 engine.py, 보고서 작성은 reportgen.py에 있고, 이 파일은 화면만 담당한다. 분석 순서와 판단 근거는
분석 검증 노트북(연체예방_분석검증.ipynb)과 같다. 분할 비율과 입력 변수의 기본값은
노트북에서 정한 값(6:2:2, 14개)이며, 사용자가 바꾸면 같은 절차로 다시 계산한다.

실행: streamlit run app.py   (접속 비밀번호: kmis)
"""
import base64
import hashlib
import importlib
import io
import os
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

import engine as core
import reportgen as rpt


def _fresh(mod):
    """배포 서버는 코드를 새로 받아도 한 번 읽은 모듈(engine, reportgen)을 기억하고 있다.
    파일이 바뀐 것을 수정 시각으로 알아채고 다시 읽어, 화면(app.py)과 모듈이 서로 다른 판이 되지 않게 한다."""
    try:
        mtime = os.path.getmtime(mod.__file__)
        if getattr(mod, "_loaded_mtime", None) != mtime:
            mod = importlib.reload(mod)
            mod._loaded_mtime = mtime
    except Exception:
        pass
    return mod


core, rpt = _fresh(core), _fresh(rpt)

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
_FAVICON = os.path.join(HERE, "assets", "mascot.png")
st.set_page_config(page_title="연체 예방 우선관리", page_icon=_FAVICON if os.path.exists(_FAVICON) else None, layout="wide")


def mascot(pose, height="1.5em", valign="-0.3em"):
    """대표 캐릭터 '탐정이'(직접 그린 그림, assets 폴더)를 화면에 넣는 img 태그. 파일이 없으면 빈칸으로 둠.
    pose: glass(돋보기) / hello(사원증) / list(명단)"""
    try:
        with open(os.path.join(HERE, "assets", f"mascot_{pose}.svg"), "rb") as f:
            src = "data:image/svg+xml;base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return ""
    return f"<img src='{src}' alt='' style='height:{height}; vertical-align:{valign};'>"


ICON = mascot("glass", "1.9em", "-0.45em")                  # 연체 위험을 미리 찾아내는 탐정
PASSWORD = "kmis"                         # 과제 지정 비밀번호
BLUE, ORANGE, AQUA, GRAY = "#5aaae8", "#f29b6c", "#4fc4a8", "#c5cbd3"   # 하늘색 파스텔 톤. 색각 이상에도 구분되는 조합으로 점검함
RULE = "#98a3af"   # 기준선(점선)용 회색
PAGES = ["1. 시작·데이터 올리기", "2. 데이터 탐색", "3. 전처리·변수·가정", "4. 모형 학습·비교",
         "5. cut-off·전략 비교", "6. 이번 달 관리 명단", "7. 가정·한계·출처", "8. 분석 보고서"]
HOME = "개요 · 처음 오셨나요"                # 맨 앞 화면: 이 사이트가 무엇인지, 누가 쓰는지, 무엇을 배우는지
QUICK = "빠른 분석 · 결과와 전략 한눈에"    # 모형을 직접 만들지 않고 추천 설정으로 결과·전략을 먼저 보는 화면(내려받기는 8단계)
MENU = [HOME, QUICK] + PAGES
DEFAULT_CFG = dict(sms_krw=30.0, call_krw=1500.0, loss_pct=9.0, sms_eff_pct=10.0, call_mult=2.0, false_krw=0.0,
                   cap_pct=5.0, unit_name="NT$", krw_per_unit=40.6, show="데이터 단위", krw_per_usd=1350.0)
REC_SPLIT = dict(valid_pct=20, test_pct=20)          # 권장 분할: 학습 60 / 검증 20 / 평가 20
CLS = ["정상 납부", "연체 발생"]                       # 그래프에서 쓰는 정답 이름
CLS_COLOR = alt.Scale(domain=CLS, range=[BLUE, ORANGE])

st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
/* 발표 자료(PPT)와 같은 모양: 흰 바탕, 연한 하늘색 카드, 번호 원, 알약 모양 꼬리표 */
.hero {position: relative; overflow: hidden; border-radius: 18px; padding: 26px 30px 22px 30px; margin-bottom: 14px;
       background: linear-gradient(120deg, #dff0fd 0%, #eef7fe 55%, #f7fbff 100%); border: 1px solid #cfe5f7;}
.hero:before {content: ""; position: absolute; right: -70px; top: -90px; width: 260px; height: 260px; border-radius: 50%; background: #cfe5f7; opacity: .55;}
.hero:after {content: ""; position: absolute; right: 150px; bottom: -60px; width: 130px; height: 130px; border-radius: 50%; background: #bfdcf5; opacity: .45;}
.hero h1 {position: relative; margin: 0 0 6px 0; padding: 0; font-size: 2.0rem; color: #16324a;}
.hero p {position: relative; margin: 0 0 12px 0; color: #2f4a63; font-size: 1.02rem; line-height: 1.6; max-width: 820px;}
.pill {display: inline-block; padding: 4px 12px; border-radius: 999px; background: #5aaae8; color: #fff; font-size: 0.78rem; font-weight: 600; margin: 0 6px 4px 0;}
.pill.soft {background: #ffffff; color: #2a6fa8; border: 1px solid #b9d9f3;}
.hero h1, .hero p, .hero .pill {position: relative; z-index: 1;}
.hd {display: flex; align-items: center; gap: 12px; margin: 0 0 4px 0;}
.hd .num {display: inline-flex; align-items: center; justify-content: center; width: 38px; height: 38px; border-radius: 50%; background: #5aaae8; color: #fff; font-weight: 700; font-size: 1.05rem; flex: none;}
.hd .ttl {font-size: 1.75rem; font-weight: 700; color: #16324a;}
.hd .pill {margin-left: auto;}
.card {border: 1px solid #cfe5f7; border-radius: 12px; padding: 14px 16px; background: #f6fbff; height: 100%;}
.card h4 {margin: 0 0 6px 0; padding: 0; font-size: 1.0rem; color: #16324a;}
.card p {margin: 0; color: #3b4a59; font-size: 0.92rem; line-height: 1.55;}
.card .ic {display: inline-flex; align-items: center; justify-content: center; width: 56px; height: 56px; border-radius: 14px; background: #dff0fd; margin-bottom: 8px;}
.card .ic img {vertical-align: middle !important;}
.card ul {margin: 0; padding-left: 1.05rem; color: #3b4a59; font-size: 0.9rem; line-height: 1.55;}
.card li {margin-bottom: 4px;}
.tagline {display: inline-block; padding: 2px 10px; border-radius: 999px; background: #5aaae8; color: #fff; font-size: 0.74rem; font-weight: 700; margin: 0 0 6px 10px; vertical-align: top;}
.card.fmap {background: #fff; min-height: 316px;}
.card.fmap .hd {gap: 8px; margin-bottom: 6px;}
.card.fmap .hd .num {width: 28px; height: 28px; font-size: 0.9rem;}
.card.fmap .hd .ttl {font-size: 1.0rem;}
.card.fmap p {margin-bottom: 8px; min-height: 3.1em;}
.card.fmap .out {margin-top: 4px; padding-top: 6px; border-top: 1px dashed #cfe5f7; color: #2a6fa8; font-size: 0.82rem; font-weight: 600;}
.side-title {font-size: 1.25rem; font-weight: 700; color: #16324a; margin: 0 0 2px 0;}
.big {font-size: 1.55rem; font-weight: 700; margin: 2px 0; color: #16324a;}
.sub {color: #5d6b79; font-size: 0.85rem;}
.bar {border-radius: 10px; padding: 10px 16px; background: #e6f3fd; border: 1px solid #b9d9f3; color: #16324a; font-weight: 600; text-align: center; margin: 8px 0 12px 0;}
.flow {display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 4px 0;}
.flow .st {flex: 1 1 130px; border: 1px solid #cfe5f7; border-radius: 12px; padding: 10px 12px; background: #fff;}
.flow .st.on {background: #e6f3fd; border-color: #5aaae8;}
.flow .st b {display: block; color: #16324a; font-size: 0.92rem;}
.flow .st span {color: #5d6b79; font-size: 0.8rem;}
.card.who {background: #fff;}
.card.who h4 {font-size: 1.02rem;}
.tdef {width: 100%; border-collapse: collapse; font-size: 0.92rem;}
.tdef th {width: 150px; text-align: left; vertical-align: top; padding: 8px 12px; background: #eef6fd; color: #16324a; border-bottom: 1px solid #d9e8f5; white-space: nowrap;}
.tdef td {padding: 8px 12px; color: #3b4a59; border-bottom: 1px solid #e6edf4; line-height: 1.55;}
.kw {display: inline-block; padding: 3px 10px; border-radius: 999px; background: #eef7fe; border: 1px solid #cfe5f7; color: #2a6fa8; font-size: 0.82rem; margin: 0 6px 6px 0;}
/* 탭을 알약 모양으로 */
div[role="tablist"] {gap: 6px; border-bottom: none !important; flex-wrap: wrap;}
[data-testid="stTab"] {border-radius: 999px !important; padding: 5px 16px !important; background: #eef6fd !important; border: 1px solid #cfe5f7 !important; height: auto !important;}
[data-testid="stTab"] p {color: #2a6fa8 !important; font-weight: 600; font-size: 0.9rem;}
[data-testid="stTab"][aria-selected="true"] {background: #5aaae8 !important; border-color: #5aaae8 !important;}
[data-testid="stTab"][aria-selected="true"] p {color: #fff !important;}
[data-testid="stTab"] .react-aria-SelectionIndicator {display: none !important;}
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
    "SEX": "1 = 남, 2 = 여. 차별 우려와 낮은 관련성으로 추천에서 제외했습니다.",
    "EDUCATION": "1 = 대학원, 2 = 대학, 3 = 고교, 4 = 기타. 감사원이 학력별 신용평가를 부적절하다고 지적한 바 있어 추천에서 제외했습니다.",
    "MARRIAGE": "1 = 기혼, 2 = 미혼, 3 = 기타. 차별 우려와 낮은 관련성으로 추천에서 제외했습니다.",
    "AGE": "나이. 연체와 관련성이 거의 없고 차별 우려가 있어 추천에서 제외했습니다.",
}
# 3단계 변수 선정 탭의 근거 (분석 검증 노트북 4-7의 판단을 옮김)
REC_WHY = {
    "LIMIT_BAL": "데이터에 없는 소득·신용도를 대신함",
    "PAY_0": "최근일수록 연체와 관련이 큼",
    "PAY_2": "6개 달이 서로 겹쳐 최근 2개 달만 낱개로 넣음",
    "MAX_DELAY": "지금은 정상이어도 과거에 연체한 고객을 잡음. 2~5개월 전 이력을 한 숫자로 요약",
    "RECENT_WORSE": "수준이 아니라 나빠지는 방향을 봄",
    "BILL_AMT1": "연체 시 손실을 돈으로 계산하는 기준 금액",
    "UTIL": "신용평가사가 부채 수준을 볼 때 쓰는 대표 지표",
    "OVER_LIMIT_N": "유동성 압박의 직접 신호",
    "BILL_TREND": "빚이 불어나는 속도. 과거 청구액 5개를 대신함",
    "PAY_AMT1": "실제로 낸 금액",
    "PAY_RATIO": "청구된 만큼 갚고 있는지",
    "PAY_RATIO6": "장기 상환 능력. 과거 상환액 5개를 대신함",
    "NOPAY_N": "청구가 있었는데 돈이 안 들어온 달 수",
    "INACTIVE": "이용이 없는 고객의 연체율이 오히려 높음",
}


def exc_why(c: str) -> str:
    if c in ("SEX", "MARRIAGE"):
        return "연체와 관련이 작고 차별 소지가 있음(금융위원회 금융분야 AI 가이드라인의 공정성 원칙)"
    if c == "EDUCATION":
        return "감사원이 학력별 신용평가를 부적절하다고 지적함(2012). 국내 적용 시 쓰기 어려움"
    if c == "AGE":
        return "연체와 관련이 거의 없고 차별 소지가 있음"
    if c in core.PAY:
        return "최근 달과 정보가 겹침. 최장 연체 개월과 악화폭에 요약해 넣음"
    if c in core.BILL:
        return "최근 청구액과 거의 같은 정보. 청구액 증가폭에 요약해 넣음"
    return "6개월 누적 상환 비율과 무상환 달 수에 요약해 넣음"


# ══════════════════════════════════════════════════════════════
# 0. 비밀번호 확인: 맞아야만 아래 화면이 실행됨
# ══════════════════════════════════════════════════════════════
def login() -> bool:
    if st.session_state.get("auth"):
        return True
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown(f"""<div class='hero'><h1>{ICON} 연체 예방 우선관리</h1>
<p>대출을 내준 <b>뒤</b>, 이번 달 누구에게 먼저 연락해야 연체를 막을 수 있는지 정해 주는 사후관리 도구입니다.</p>
<span class='pill'>연체 전에 먼저 연락</span><span class='pill soft'>돈 기준 우선순위</span><span class='pill soft'>고객별 사유</span></div>""", unsafe_allow_html=True)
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
if "setup" not in st.session_state:               # 사용자가 바꿀 수 있는 분석 설정: 분할 비율, 모형에 넣는 변수
    st.session_state["setup"] = dict(**REC_SPLIT, features=list(core.FEATURES))
setup = st.session_state["setup"]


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


def header(step: str, title: str, desc: str, tag: str = ""):
    """화면 제목: 번호 원 + 제목 + 오른쪽 꼬리표 (발표 자료와 같은 모양)"""
    num = "".join(ch for ch in step if ch.isdigit()) or step or "·"
    pill = f"<span class='pill'>{tag}</span>" if tag else ""
    st.markdown(f"<div class='hd'><span class='num'>{num}</span><span class='ttl'>{title}</span>{pill}</div>", unsafe_allow_html=True)
    st.write(desc)


def keywords(words: list[str]):
    st.markdown("".join(f"<span class='kw'>{w}</span>" for w in words), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=6)
def read_bytes(data: bytes, name: str) -> pd.DataFrame:
    buf = io.BytesIO(data)
    buf.name = name
    return core.load_table(buf)


@st.cache_resource(show_spinner=False, max_entries=4)
def prep_cached(data: bytes, name: str, target: str, valid_pct: int = 20, test_pct: int = 20, features: tuple = tuple(core.FEATURES)) -> dict:
    return core.prepare(read_bytes(data, name), target, list(features), test_pct / 100, valid_pct / 100)


@st.cache_resource(show_spinner=False, max_entries=3)
def train_cached(data: bytes, name: str, target: str, valid_pct: int, test_pct: int, features: tuple) -> dict:
    return core.train_all(None, target, prep=prep_cached(data, name, target, valid_pct, test_pct, features))


@st.cache_resource(show_spinner=False, max_entries=24)
def custom_cached(data: bytes, name: str, target: str, valid_pct: int, test_pct: int, features: tuple, key: str, params: tuple) -> dict:
    """4단계 '직접 조정' 탭: 사용자가 고른 설정으로 모형 하나를 학습(같은 설정은 다시 학습하지 않음)"""
    return core.fit_custom(prep_cached(data, name, target, valid_pct, test_pct, features), key, dict(params))


def gemini_secret() -> tuple[str, str]:
    """Gemini 키와 모델 이름. 배포 환경의 비밀 값(Secrets)이나 환경 변수에서 읽는다. 코드와 저장소에는 키를 적지 않는다."""
    key, model = os.environ.get("GEMINI_API_KEY", ""), os.environ.get("GEMINI_MODEL", "")
    try:
        key, model = st.secrets.get("GEMINI_API_KEY", key), st.secrets.get("GEMINI_MODEL", model)
    except Exception:                            # 비밀 값 파일이 없는 환경
        pass
    return str(key).strip(), (str(model).strip() or rpt.GEMINI_MODEL)


def sample_bytes(fname: str) -> bytes:
    with open(os.path.join(HERE, fname), "rb") as f:
        return f.read()


def setup_args() -> tuple:
    return int(setup["valid_pct"]), int(setup["test_pct"]), tuple(setup["features"])


def data_key() -> str | None:
    """데이터·정답 열·분할 비율·변수 중 하나라도 바뀌면 달라지는 값 → 달라지면 다시 학습해야 함"""
    d = st.session_state.get("train_bytes")
    if d is None or not st.session_state.get("target"):
        return None
    return hashlib.md5(d).hexdigest() + "|" + st.session_state["target"] + "|" + str(setup_args())


def need_data() -> bool:
    if data_key() is None:
        st.warning(f"먼저 **{PAGES[0]}**에서 고객 데이터를 올리거나 예시 데이터를 선택해 주세요.")
        return False
    return True


def get_prep() -> dict | None:
    try:
        return prep_cached(st.session_state["train_bytes"], st.session_state["train_name"], st.session_state["target"], *setup_args())
    except Exception as e:                       # 데이터가 조건에 맞지 않을 때
        st.error(f"이 데이터와 설정으로는 분석할 수 없습니다. {e}")
        return None


def get_model() -> dict | None:
    """학습이 끝난 결과. 아직 학습 전이면 안내와 함께 학습 버튼을 보여 준다."""
    if not need_data():
        return None
    if st.session_state.get("trained_key") != data_key():
        st.info("아직 이 데이터와 설정으로 모형을 학습하지 않았습니다. 학습에는 보통 10~40초가 걸립니다. "
                "데이터, 분할 비율, 변수를 바꾸면 다시 학습해야 합니다.")
        if st.button("모형 학습 시작", type="primary"):
            st.session_state["trained_key"] = data_key()
            st.rerun()
        return None
    with st.spinner("세 모형을 여러 설정으로 학습하고 검증용 데이터로 비교하는 중입니다..."):
        try:
            return train_cached(st.session_state["train_bytes"], st.session_state["train_name"], st.session_state["target"], *setup_args())
        except Exception as e:
            st.session_state["trained_key"] = None
            st.error(f"학습할 수 없습니다. {e}")
            return None


# ── 그래프 도구 ────────────────────────────────────────────────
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


def num_fmt(x: pd.Series) -> str:
    return ",.2f" if float(x.abs().max()) < 100 else ",.0f"


def hist_chart(x: pd.Series, cls: pd.Series | None, title: str, bins: int, trim: bool, height: int = 340):
    """히스토그램. 구간은 직접 계산해 넘긴다(고객 전체를 쓰되 브라우저로 보내는 자료는 구간 수만큼만)."""
    x = x.astype(float)
    lo, hi = (x.quantile(0.01), x.quantile(0.99)) if trim else (x.min(), x.max())
    if hi <= lo:
        lo, hi = x.min(), x.max() + 1
    edges = np.linspace(lo, hi, bins + 1)
    rows = []
    groups = [("전체", x)] if cls is None else [(c, x[(cls == c).to_numpy()]) for c in CLS]
    for name, v in groups:
        cnt, _ = np.histogram(v[(v >= lo) & (v <= hi)], edges)
        rows.append(pd.DataFrame({"x0": edges[:-1], "x1": edges[1:], "고객 수": cnt, "구분": name}))
    d = pd.concat(rows)
    f = num_fmt(x)
    enc = dict(x=alt.X("x0:Q", bin="binned", title=title), x2="x1:Q", y=alt.Y("고객 수:Q", title="고객 수(명)", stack=True),
               tooltip=[alt.Tooltip("x0:Q", format=f, title="구간 시작"), alt.Tooltip("x1:Q", format=f, title="구간 끝"), "구분:N", alt.Tooltip("고객 수:Q", format=",")])
    color = alt.value(BLUE) if cls is None else alt.Color("구분:N", scale=CLS_COLOR, legend=alt.Legend(orient="top", title=None))
    return alt.Chart(d).mark_bar().encode(**enc, color=color).properties(height=height)


def box_chart(groups: dict, title: str, height: int = 300):
    """상자 그림. 사분위와 경계는 직접 계산하고, 경계 밖의 점은 집단별로 최대 150개만 그린다."""
    stats, pts = [], []
    for name, v in groups.items():
        v = v.dropna().astype(float)
        if len(v) == 0:
            continue
        o = core.iqr_outliers(v)
        inside = v[(v >= o["아래 경계"]) & (v <= o["위 경계"])]
        stats.append({"집단": name, "q1": o["1사분위"], "q2": o["중앙값"], "q3": o["3사분위"], "lo": float(inside.min()), "hi": float(inside.max()),
                      "경계 밖": o["경계 밖 고객 수"]})
        out = v[(v < o["아래 경계"]) | (v > o["위 경계"])]
        if len(out):
            pts.append(pd.DataFrame({"집단": name, "값": out.sample(min(150, len(out)), random_state=42).to_numpy()}))
    s = pd.DataFrame(stats)
    f = num_fmt(pd.concat(list(groups.values())).astype(float))
    order = list(groups.keys())
    y = alt.Y("집단:N", title=None, sort=order)
    tip = [alt.Tooltip("집단:N"), alt.Tooltip("q1:Q", format=f, title="1사분위"), alt.Tooltip("q2:Q", format=f, title="중앙값"),
           alt.Tooltip("q3:Q", format=f, title="3사분위"), alt.Tooltip("경계 밖:Q", format=",", title="경계 밖 고객 수")]
    whisk = alt.Chart(s).mark_rule(color="#6b7785").encode(y=y, x=alt.X("lo:Q", title=title), x2="hi:Q")
    box = alt.Chart(s).mark_bar(size=38, color=BLUE, opacity=0.75).encode(y=y, x="q1:Q", x2="q3:Q", tooltip=tip)
    med = alt.Chart(s).mark_tick(color="#16324a", thickness=3, size=38).encode(y=y, x="q2:Q")
    layers = whisk + box + med
    if pts:
        layers = alt.Chart(pd.concat(pts)).mark_circle(size=18, color=ORANGE, opacity=0.45).encode(
            y=y, x="값:Q", tooltip=[alt.Tooltip("값:Q", format=f)]) + layers
    return layers.properties(height=max(height, 90 * len(s)))


def roc_chart(curves: dict, point: tuple | None = None, height: int = 340, short: bool = False):
    """ROC 곡선. curves = {이름: (정답, 확률)}, point = (1−특이도, 민감도)로 현재 cut-off 위치 표시"""
    rows = []
    for name, (yy, pp) in curves.items():
        fpr, tpr, _ = roc_curve(yy, pp)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
        rows.append(pd.DataFrame({"fpr": fpr[idx], "tpr": tpr[idx], "모형": name}))
    names = list(curves.keys())
    line = alt.Chart(pd.concat(rows)).mark_line(strokeWidth=2).encode(
        x=alt.X("fpr:Q", title="1 − 특이도" if short else "1 − 특이도 (정상 고객을 연체로 잘못 본 비율)"), y=alt.Y("tpr:Q", title="민감도" if short else "민감도 (연체 고객을 찾아낸 비율)"),
        color=alt.Color("모형:N", scale=alt.Scale(domain=names, range=[BLUE, ORANGE, AQUA, GRAY][:len(names)]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["모형:N", alt.Tooltip("fpr:Q", format=".2f", title="1 − 특이도"), alt.Tooltip("tpr:Q", format=".2f", title="민감도")])
    ch = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 4], color=RULE).encode(x="x:Q", y="y:Q") + line
    if point is not None:
        ch = ch + alt.Chart(pd.DataFrame({"x": [point[0]], "y": [point[1]], "t": ["지금 cut-off"]})).mark_point(
            size=160, filled=True, color="#16324a").encode(x="x:Q", y="y:Q", tooltip=["t:N", alt.Tooltip("x:Q", format=".2f", title="1 − 특이도"), alt.Tooltip("y:Q", format=".2f", title="민감도")])
    return ch.properties(height=height)


def cm_chart(m: dict, n: int, height: int = 230, compact: bool = False):
    """혼동행렬(색이 진할수록 고객이 많음). compact=True면 좁은 칸에 맞게 두 줄로 적는다."""
    ya, yb = ("실제 정상", "실제 연체") if compact else ("실제: 정상 납부", "실제: 연체 발생")
    cm = pd.DataFrame([
        {"실제": ya, "예측": "예측: 정상", "칸": "TN", "n": m["TN"]}, {"실제": ya, "예측": "예측: 연체", "칸": "FP", "n": m["FP"]},
        {"실제": yb, "예측": "예측: 정상", "칸": "FN", "n": m["FN"]}, {"실제": yb, "예측": "예측: 연체", "칸": "TP", "n": m["TP"]}])
    cm["글"] = cm.apply(lambda r: f"{r['칸']}  {r['n']:,}명 ({r['n'] / n:.2%})", axis=1)
    cm["글1"] = cm.apply(lambda r: f"{r['칸']}  {r['n']:,}명", axis=1)
    cm["글2"] = cm["n"].map(lambda v: f"({v / n:.2%})")
    basech = alt.Chart(cm).encode(x=alt.X("예측:N", title=None, sort=["예측: 정상", "예측: 연체"], axis=alt.Axis(labelAngle=0, orient="top")), y=alt.Y("실제:N", title=None, sort=[ya, yb]))
    heat = basech.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color("n:Q", scale=alt.Scale(range=["#eef7fe", "#8cc6f2"]), legend=None), tooltip=["칸:N", alt.Tooltip("n:Q", format=",", title="고객 수")])
    if compact:
        txt = (basech.mark_text(fontSize=13, dy=-9, fontWeight="bold").encode(text="글1:N", color=alt.value("#16324a"))
               + basech.mark_text(fontSize=12, dy=9).encode(text="글2:N", color=alt.value("#16324a")))
    else:
        txt = basech.mark_text(fontSize=14).encode(text="글:N", color=alt.value("#16324a"))
    return (heat + txt).properties(height=height)


def metric_row(m: dict):
    mm = st.columns(5)
    for col, name in zip(mm, ["민감도(재현율)", "특이도", "정확도", "정밀도", "F1"]):
        col.markdown(f"<div class='sub'>{name.replace('(재현율)', '')}</div><div class='big'>{m[name]:.2f}</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# 사이드바: 단계 이동, 금액 단위
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"<div class='side-title'>{mascot('glass', '1.7em')} 연체 예방 우선관리</div>", unsafe_allow_html=True)
    st.caption("대출 후 사후관리 담당자용")
    page = st.radio("단계", MENU, key="page", label_visibility="collapsed")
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
        st.caption(f"분할: 학습 {100 - setup['valid_pct'] - setup['test_pct']} / 검증 {setup['valid_pct']} / 평가 {setup['test_pct']} · 변수 {len(setup['features'])}개")
        st.caption("모형 학습: " + ("완료" if st.session_state.get("trained_key") == data_key() else "아직 안 함"))
    if st.button("로그아웃"):
        st.session_state.clear()
        st.rerun()

U = unit_label()


def go(target: str):
    """버튼으로 다른 단계로 이동(옆 메뉴의 선택을 바꿈)"""
    st.session_state["page"] = target


def auto_target(raw: pd.DataFrame) -> str | None:
    """정답 열(0과 1로 된 열)을 자동으로 고른다. 필요한 열이 없거나 정답 열이 없으면 None"""
    if core.missing_columns(raw):
        return None
    cand = [c for c in raw.columns if c not in core.RAW_NEED and raw[c].dropna().isin([0, 1]).all() and raw[c].nunique() == 2]
    guess = core.guess_target(raw)
    return guess if guess in cand else (cand[0] if cand else None)


def start_quick(use_sample: bool = False):
    """빠른 분석: (예시 데이터를 불러오고) 정답 열을 자동으로 골라 바로 학습 화면으로 넘어간다"""
    if use_sample:
        st.session_state.update(train_bytes=sample_bytes("sample_credit.csv"), train_name="예시 데이터 (30,000명)", target=None, trained_key=None)
        setup["features"] = list(core.FEATURES)
    st.session_state["page"] = QUICK
    try:
        tgt = st.session_state.get("target") or auto_target(read_bytes(st.session_state["train_bytes"], st.session_state["train_name"]))
    except Exception:
        tgt = None
    if tgt:
        st.session_state["target"] = tgt
        st.session_state["trained_key"] = data_key()
    else:
        st.session_state["quick_err"] = True


def reset_recommended():
    """분할 비율과 변수를 추천 설정으로 되돌린다"""
    setup.update(**REC_SPLIT, features=list(core.FEATURES))
    st.session_state.update(sl_valid=REC_SPLIT["valid_pct"], sl_test=REC_SPLIT["test_pct"], trained_key=None)
    st.session_state.pop("var_pick", None)


DIAG = st.query_params.get("diag") == "1"        # 관리자 점검용(주소 끝에 ?diag=1). 평소 화면에는 해석 문장을 만든 과정이 드러나지 않는다
if DIAG:                                           # 점검용 연결 시험: 아주 짧은 질문만 보냄(고객 자료 없음). 키는 화면에 보이지 않음
    with st.sidebar.expander("점검 · 연결 시험"):
        if st.button("연결 시험", key="diag_ping"):
            k_, m_ = gemini_secret()
            st.session_state["diag_ping_out"] = rpt.ping_models(k_, m_) if k_ else [("-", "키 없음", 0, "")]
        for m_, r_, sec_, msg_ in st.session_state.get("diag_ping_out", []):
            st.write(esc(f"점검 {m_}: {r_} · {sec_}초 · {msg_}"))


def report_key(inc_month: bool, author: str, appendix: bool) -> str:
    """데이터·설정·보고서 옵션이 바뀌면 달라지는 값 → 달라지면 보고서를 다시 만들어야 함"""
    picks = report_picks()
    extra = st.session_state.get("rep_extra") if (picks.get("e_pick") or picks.get("e_draw")) else None    # 직접 고른 그래프를 넣을 때만 그 설정이 보고서에 영향을 줌
    return hashlib.md5(repr((data_key(), sorted(cfg.items()), st.session_state.get("month_name") if inc_month else None,
                             st.session_state.get("month_K_saved") if inc_month else None, author, appendix, sorted(picks.items()), extra)).encode()).hexdigest()


def report_picks() -> dict:
    """보고서에 넣을 항목(체크 표시). 처음에는 기본 보고서의 항목만 켜져 있음"""
    pick = st.session_state.setdefault("rep_pick", rpt.default_picks())
    for k, d in rpt.default_picks().items():
        pick.setdefault(k, d)
    return pick


def _reset_picks(sec_ids: tuple, where: str):
    pick = report_picks()
    for sid in sec_ids:
        for k, _, d in rpt.ITEMS[sid]:
            pick[k] = d
            st.session_state[f"pk_{where}_{k}"] = d


def report_panel(sec_id: str, step_no: int, where: str = "step"):
    """단계 화면 아래의 '보고서에 넣을 내용'. 기본 보고서에 들어가는 항목은 처음부터 체크되어 있고, 추가 항목은 체크하면 보고서에 더 들어감"""
    pick = report_picks()
    items = rpt.ITEMS[sec_id]
    extra = st.session_state.get("rep_extra") or {}
    with st.container(border=True):
        head = st.empty()
        if where == "step":
            st.caption("체크한 항목이 **8. 분석 보고서**의 이 단계 부분에 들어갑니다. 기본 보고서에 들어가는 항목은 처음부터 체크되어 있습니다. 추가 항목은 체크하면 더 들어가고, 기본 항목도 체크를 풀면 빠집니다.")
        a, b = st.columns(2)
        with a:
            st.markdown("<span class='kw'>기본 보고서에 들어가는 항목</span>", unsafe_allow_html=True)
            for k, name, d in items:
                if d:
                    pick[k] = st.checkbox(name, value=bool(pick.get(k, d)), key=f"pk_{where}_{k}")
        with b:
            st.markdown("<span class='kw'>추가할 수 있는 항목</span>", unsafe_allow_html=True)
            for k, name, d in items:
                if not d:
                    pick[k] = st.checkbox(name, value=bool(pick.get(k, d)), key=f"pk_{where}_{k}")
            if sec_id == "explore":
                d_ = extra.get("draw") or {}
                var_txt = core.kor(extra["rate_var"]) if extra.get("rate_var") else "아직 고르지 않음"
                draw_txt = (d_.get("kind", "") + " · " + (d_.get("line") if d_.get("kind") == "선 그래프" else core.kor(d_["x"]) + (f", {core.kor(d_['y'])}" if d_.get("kind") == "산점도" and d_.get("y") else ""))) if d_.get("kind") and (d_.get("x") or d_.get("line")) else "아직 그리지 않음"
                st.caption(f"지금 고른 변수: {var_txt} · 지금 그린 그래프: {draw_txt}. 2단계의 탭에서 바꾸면 보고서에도 바뀐 것이 들어갑니다.")
            if sec_id == "month" and st.session_state.get("month_bytes") is None:
                st.caption("이번 달 파일을 올려야 이 단계의 항목이 보고서에 들어갑니다.")
            st.button("이 단계를 기본 보고서로 되돌리기", key=f"pk_reset_{where}_{sec_id}", on_click=_reset_picks, args=((sec_id,), where))
        n_on, n_add = sum(bool(pick[k]) for k, _, _ in items), sum(bool(pick[k]) for k, _, d in items if not d)
        head.markdown(f"**보고서에 넣을 내용 · {step_no}단계** &nbsp; 선택 {n_on}개" + (f" (추가 항목 {n_add}개 포함)" if n_add else ""))


def make_report(T: dict, D: dict, C: dict, inc_month: bool, author: str, appendix: bool) -> dict:
    """보고서(HTML·PDF)와 표 전체(엑셀)를 만든다.
    해석 문장은 규칙으로 만든 문장을 바탕으로 하고, 뒤에서 한 번 더 쉬운 말로 다듬는다(실패하면 규칙 문장 그대로). 이 과정은 화면에 드러내지 않는다."""
    month, warn = None, ""
    if inc_month and st.session_state.get("month_bytes") is not None:
        try:
            month = rpt.month_facts({**T, **D}, read_bytes(st.session_state["month_bytes"], st.session_state["month_name"]), C, cfg["cap_pct"], st.session_state.get("month_K_saved"))
        except Exception as e:
            warn = f"이번 달 파일로는 명단 요약을 만들 수 없어 빼고 만들었습니다. {e}"
        if month and st.session_state.get("month_K_saved") is None:
            st.session_state["month_K_saved"] = int(month["K"])    # 6단계를 거치지 않았으면 기본 인원으로 남겨 둠(나중에 6단계를 열어도 같은 보고서로 인정)
    doc = rpt.build(T, D, C, cfg, setup, st.session_state["train_name"], lambda v: money_fmt().format(conv(v)), U,
                    month=month, month_name=st.session_state.get("month_name", ""), author=author.strip(),
                    picks=dict(report_picks()), extra=st.session_state.get("rep_extra"))
    if doc.get("skipped"):                        # 체크했지만 만들 수 없던 추가 항목(예: 2단계에서 그래프를 아직 고르지 않음)
        warn = (warn + " " if warn else "") + "체크한 추가 항목 중 만들 수 없어 뺀 것: " + ", ".join(doc["skipped"]) + ". 2단계에서 변수와 그래프를 먼저 골라 주세요."
    text, info = rpt.rule_text(doc), dict(kind="nokey")
    key, model_name = gemini_secret()
    if key:
        try:
            text, gi = rpt.gemini_text(doc, key, model_name)
            info = dict(kind="ai", **gi)
        except rpt.GeminiError as e:
            info = dict(kind="fail", error=str(e), **getattr(e, "info", {}))
        except Exception as e:                    # 어떤 문제가 생겨도 보고서는 규칙 문장으로 완성
            info = dict(kind="fail", error=type(e).__name__)
    tables = rpt.build_tables(doc, T, D, C, cfg, setup, conv, U, money_fmt())
    if appendix:
        doc["appendix"] = rpt.appendix_blocks(tables)
    html_doc, pdf_doc, xlsx_doc = rpt.to_html(doc, text), None, None
    if rpt.pdf_ready():
        try:
            pdf_doc = rpt.to_pdf(doc, text)
        except Exception:
            pdf_doc = None
    try:
        xlsx_doc = rpt.to_xlsx(doc, text, tables)
    except Exception:
        xlsx_doc = None
    return dict(key=report_key(inc_month, author, appendix), html=html_doc, pdf=pdf_doc, xlsx=xlsx_doc, text=text, info=info, made=doc["made_at"],
                warn=warn, n_tables=len(tables), sheets=[(t["sheet"], t["title"], t["step"], len(t["df"])) for t in tables])


def show_report(rep: dict, rep_key: str, prefix: str, preview_open: bool = True):
    """만든 보고서를 내려받는 버튼, 핵심 요약, 미리 보기"""
    if rep["key"] != rep_key:                     # 예전 데이터·설정의 보고서를 지금 결과와 섞어 보여 주지 않음
        st.warning("보고서를 만든 뒤에 데이터나 설정이 바뀌었습니다. 위 버튼을 눌러 지금 결과로 보고서를 다시 만들어 주세요.")
        return
    if rep.get("warn"):
        st.warning(rep["warn"])
    st.caption(f"{rep['made']} (KST) 작성 · 표와 그래프의 숫자는 지금 화면의 분석 결과와 같습니다.")
    stamp = rep["made"][:10].replace(".", "")
    d = st.columns(3)
    d[0].download_button("보고서 내려받기 (HTML)", rep["html"].encode("utf-8"), f"연체예방_분석보고서_{stamp}.html", "text/html", type="primary", width="stretch", on_click="ignore", key=f"{prefix}_html")
    if rep["pdf"]:
        d[1].download_button("보고서 내려받기 (PDF)", rep["pdf"], f"연체예방_분석보고서_{stamp}.pdf", "application/pdf", width="stretch", on_click="ignore", key=f"{prefix}_pdf")
    if rep["xlsx"]:
        d[2].download_button("표 전체 내려받기 (엑셀)", rep["xlsx"], f"연체예방_분석표_전체_{stamp}.xlsx",
                             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", on_click="ignore", key=f"{prefix}_xlsx")
    st.caption("HTML은 인터넷 브라우저로 열리고 화면과 같은 모양입니다. PDF는 인쇄하거나 메일로 보내기 좋습니다. "
               f"엑셀 파일에는 단계별 표 {rep['n_tables']}개가 시트별로 모두 들어 있어, 숫자를 그대로 가져다 쓸 수 있습니다.")
    if DIAG:                                      # 관리자 점검용: 해석 문장을 만든 과정
        i = rep["info"]
        st.caption("점검 · 해석 문장: " + {"ai": "Gemini 사용", "fail": "Gemini 실패 → 규칙 문장", "nokey": "키 없음 → 규칙 문장"}[i["kind"]]
                   + (f" · 모델 {i.get('model')}" if i.get("model") else "") + (f" · AI 문장을 쓴 부분 {i.get('used')}곳" if i.get("used") else "")
                   + (f" · 두 번째 확인 {i.get('verify')}" if i.get("verify") else "") + (f" · 뺀 문장 {len(i.get('dropped', []))}개" if "dropped" in i else "")
                   + (f" · 사유 {i.get('error')}" if i.get("error") else ""))
        with st.expander("점검 자세히"):
            st.write("요청 기록:", ", ".join(f"{m}={r}" for m, r in i.get("log", [])) or "없음")
            for name, why, sent in i.get("dropped", []):
                st.write(esc(f"- 뺀 문장 [{name}] {why}: {sent}"))
    st.markdown("#### 핵심 요약")
    st.markdown(f"<div class='bar' style='text-align:left'>{rpt.esc(rep['text']['headline']).replace('$', '&#36;')}</div>", unsafe_allow_html=True)
    st.markdown(esc("\n".join(f"- {s_}" for s_ in rep["text"]["summary"])))
    with st.expander("엑셀 파일에 들어 있는 표 목록"):
        table(pd.DataFrame(rep["sheets"], columns=["시트", "표 제목", "단계", "행 수"]), {"행 수": "{:,}"})
    with st.expander("보고서 미리 보기", expanded=preview_open):
        st.iframe(rep["html"], height=900)             # 보고서의 모든 글자는 reportgen.py에서 HTML 특수문자를 바꿔 넣었음


def start_sample():
    """예시 데이터를 불러오고 1단계로 이동"""
    st.session_state.update(train_bytes=sample_bytes("sample_credit.csv"), train_name="예시 데이터 (30,000명)", target=None, trained_key=None)
    setup["features"] = list(core.FEATURES)
    st.session_state["page"] = PAGES[0]


# ══════════════════════════════════════════════════════════════
# 개요: 이 사이트가 무엇인지, 누가 쓰는지, 무엇을 배우는지, 어떤 기능이 있는지 (맨 앞 화면)
# ══════════════════════════════════════════════════════════════
if page == HOME:
    st.markdown(f"""<div class='hero'><h1>{ICON} 연체 예방 우선관리</h1>
<p>대출을 내준 <b>뒤</b>, 이번 달 누구에게 먼저 연락해야 연체를 막을 수 있는지 <b>돈 기준</b>으로 정해 주는 사후관리 웹앱입니다.
고객 파일을 올리면 탐색, 전처리, 모형 비교, 전략 비교, 관리 명단, 분석 보고서까지 한 흐름으로 진행됩니다.
모형을 직접 만들지 않아도 <b>빠른 분석</b>으로 결과와 전략을 바로 볼 수 있습니다.</p>
<span class='pill'>대출 후 사후관리</span><span class='pill soft'>다음 달 연체 예측</span><span class='pill soft'>돈 기준 우선순위</span>
<span class='pill soft'>관리 명단과 사유</span><span class='pill soft'>분석 보고서 내려받기</span></div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='card'><div class='ic'>" + mascot('glass', '46px') + "</div><span class='tagline'>개요</span><h4>이 사이트는 무엇인가요</h4>"
                "<ul><li>대출을 내줄지 정하는 <b>승인 심사</b>가 아니라, 이미 빌려준 고객 중 <b>누구부터 챙길지</b>를 정합니다.</li>"
                "<li>고객별 <b>다음 달 연체 확률</b>을 예측하고, 청구액과 손실률을 곱해 <b>기대 절감액</b>을 계산합니다.</li>"
                "<li>문자는 넓게, 담당자 개별 안내는 기대 절감액이 큰 순서로 배정합니다.</li>"
                "<li>이미 연체된 고객만 보는 방식이 놓치는 고객을 찾습니다.</li></ul></div>", unsafe_allow_html=True)
    c2.markdown("<div class='card'><div class='ic'>" + mascot('hello', '46px') + "</div><span class='tagline'>사용자</span><h4>누가, 언제 쓰나요</h4>"
                "<ul><li><b>누가</b> · 공동 신용평가모형으로 대출 심사를 하는 중소형 저축은행의 <b>여신 사후관리 담당자</b></li>"
                "<li><b>언제</b> · 매달 관리 대상 고객과 연락 순서를 정할 때</li>"
                "<li><b>준비물</b> · 고객 파일(CSV·엑셀) 하나. 신용한도와 최근 6개월의 상환상태·청구액·상환액이 있으면 됩니다.</li>"
                "<li>통계 전문 인력이 없어도 됩니다. 화면마다 쉬운 설명과 판단 이유가 붙어 있습니다.</li></ul></div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><div class='ic'>" + mascot('list', '46px') + "</div><span class='tagline'>학습 목표</span><h4>무엇을 배우고 알게 되나요</h4>"
                "<ul><li><b>모형이 배우는 것(정답)</b> · 다음 달 연체 발생 여부 (1 = 연체 발생, 0 = 정상 납부)</li>"
                f"<li><b>배우는 재료(입력 변수)</b> · 상환상태·청구액·상환액·한도로 만든 추천 변수 {len(core.FEATURES)}개</li>"
                "<li><b>잘 배웠는지 보는 기준</b> · 정확도가 아니라 <b>예상 절감액</b>(놓친 연체와 헛된 연락의 비용)</li>"
                "<li><b>사용자가 알게 되는 것</b> · 어떤 고객이 위험한지, 어떤 모형과 기준을 왜 골랐는지, 이번 달 누구에게 연락할지</li></ul></div>", unsafe_allow_html=True)
    st.write("")

    st.markdown("#### 사용자 타겟 정의: 누구를 위한 도구인가요")
    t1, t2 = st.columns([1.55, 1])
    with t1:
        st.markdown("<table class='tdef'>"
                    "<tr><th>주 사용자</th><td>중소형 저축은행의 <b>여신 사후관리 담당자</b>. 대출 심사 담당자가 대출 후 관리까지 함께 맡는 경우도 포함합니다.</td></tr>"
                    "<tr><th>함께 보는 사람</th><td>결과를 보고받는 팀장·지점장, 리스크 관리 담당자. 이분들은 8단계 보고서만 읽어도 됩니다.</td></tr>"
                    "<tr><th>쓰는 때</th><td>매달 납부일 전에, 이번 달 누구에게 먼저 연락할지 정할 때</td></tr>"
                    "<tr><th>풀려는 문제</th><td>이미 연체된 고객 위주로 연락하면 <b>아직 연체 전인 위험 고객</b>을 놓칩니다. 담당자 인원은 한정되어 모든 고객에게 개별 안내할 수 없습니다.</td></tr>"
                    "<tr><th>준비물</th><td>고객 파일(CSV·엑셀) 하나. 통계 지식이나 코딩은 필요 없습니다.</td></tr>"
                    "<tr><th>얻는 것</th><td>연락 순서 명단과 고객별 사유, 현재 방식과 비교한 예상 절감액, 윗선에 올릴 분석 보고서와 표 전체(엑셀)</td></tr>"
                    "<tr><th>맞지 않는 용도</th><td>대출을 내줄지 정하는 승인 심사, 고객에게 불이익을 주는 자동 결정. 이 도구는 먼저 챙길 고객을 고르는 참고 자료입니다.</td></tr>"
                    "</table>", unsafe_allow_html=True)
    with t2:
        st.markdown("<div class='card who'><h4>이런 분은 이렇게 쓰세요</h4><ul>"
                    "<li><b>결과와 전략만 빨리 보고 싶다</b> · 빠른 분석. 추천 설정으로 한 번에 분석하고 결과와 전략을 먼저 보여 줍니다.</li>"
                    "<li><b>과정을 확인하고 직접 조정하고 싶다</b> · 1~7단계. 분할 비율, 변수, 모형 설정, 비용 가정을 바꿔 가며 봅니다.</li>"
                    "<li><b>보고하거나 보고받아야 한다</b> · 단계별로 확인한 뒤 마지막 8단계에서 보고서(HTML·PDF)와 표 전체(엑셀)를 내려받습니다.</li>"
                    "</ul></div>", unsafe_allow_html=True)
        st.button("빠른 분석: 예시 데이터로 결과 바로 보기", type="primary", width="stretch", on_click=start_quick, args=(True,),
                  help="예시 데이터 30,000명을 추천 설정으로 분석합니다. 10~40초가 걸립니다.")
        st.button("빠른 분석 화면으로 가기 (내 파일)", width="stretch", on_click=go, args=(QUICK,))
    st.write("")

    st.markdown("#### 단계별로 직접 해 보려면")
    q1, q2 = st.columns([3.2, 1])
    with q1:
        st.markdown("<div class='flow'>"
                    "<div class='st on'><b>① 데이터 올리기</b><span>1단계: 내 파일 또는 예시</span></div>"
                    "<div class='st'><b>② 탐색·전처리</b><span>2~3단계: 살펴보고 다듬기</span></div>"
                    "<div class='st'><b>③ 모형 학습</b><span>4단계: 버튼 한 번, 10~40초</span></div>"
                    "<div class='st'><b>④ 전략·명단</b><span>5~6단계: 절감액, 연락 대상</span></div>"
                    "<div class='st'><b>⑤ 보고서 받기</b><span>8단계: 한 파일로 내려받기</span></div></div>", unsafe_allow_html=True)
    with q2:
        st.button("예시 데이터로 바로 시작", width="stretch", on_click=start_sample, help="대만 신용카드 고객 30,000명 예시 데이터를 불러오고 1단계로 이동합니다.")
        st.button("내 파일 올리러 가기", width="stretch", on_click=go, args=(PAGES[0],))
    st.write("")

    st.markdown("#### 기능 지도: 단계마다 무엇을 할 수 있나요")
    st.caption("왼쪽 메뉴의 1~8단계와 같습니다. 카드 아래 버튼을 누르면 그 단계로 이동합니다. 단계를 건너뛰고 결과부터 보려면 메뉴의 '빠른 분석'을 쓰세요.")
    FMAP = [
        ("시작·데이터 올리기", "고객 파일을 올리고 학습·검증·평가 비율을 정합니다.", ["파일 점검", "정답 열 선택", "분할 비율 조정"], "분석 준비가 끝난 데이터"),
        ("데이터 탐색", "어떤 고객이 다음 달에 연체하는지 그래프로 살펴봅니다.", ["변수별 연체율", "그래프 5종 직접 그리기", "주목할 고객군"], "위험 신호에 대한 이해"),
        ("전처리·변수·가정", "빈칸, 큰 값, 범주형 변수를 다듬고 변수와 비용 가정을 정합니다.", ["결측치·이상치", "인코딩 3가지 비교", "변수 넣고 빼기", "비용·효과 가정"], "모형에 넣을 입력 표"),
        ("모형 학습·비교", "로지스틱 회귀, 의사결정나무, 신경망을 같은 조건에서 비교합니다.", ["세 모형 자동 학습", "설정·cut-off 직접 조정", "ROC·혼동행렬"], "최종 모형과 선택 이유"),
        ("cut-off·전략 비교", "기준을 돈으로 정하고 현재 방식과 예상 절감액을 비교합니다.", ["비용이 가장 낮은 cut-off", "현재 방식 대 제안 방식", "가정을 바꿔 보기"], "예상 절감액 비교"),
        ("이번 달 관리 명단", "이번 달 고객 파일로 문자 대상과 개별 안내 대상을 정합니다.", ["연락 단계 배정", "고객별 사유", "분포 변화 점검", "명단 내려받기"], "관리 명단(CSV)"),
        ("가정·한계·출처", "결과를 읽을 때 알아야 할 가정, 한계, 근거 자료를 모았습니다.", ["가정의 근거", "한계", "출처 링크"], "결과를 읽는 기준"),
        ("분석 보고서", "1~7단계 결과를 한 장의 보고서로 묶고 쉬운 해석을 붙입니다.", ["핵심 요약과 해석", "HTML·PDF 내려받기", "표 전체 엑셀"], "보고서와 표 파일"),
    ]
    for r in range(0, len(FMAP), 4):
        cols = st.columns(4)
        for i, col in zip(range(r, r + 4), cols):
            name, what, feats, out = FMAP[i]
            col.markdown(f"<div class='card fmap'><div class='hd'><span class='num'>{i + 1}</span><span class='ttl'>{name}</span></div><p>{what}</p>"
                         + "".join(f"<span class='kw'>{w}</span>" for w in feats) + f"<div class='out'>결과물 · {out}</div></div>", unsafe_allow_html=True)
            col.button(f"{i + 1}단계 열기", key=f"go_{i}", width="stretch", on_click=go, args=(PAGES[i],))
        st.write("")

    with st.expander("용어 풀이: 화면에 자주 나오는 말"):
        table(pd.DataFrame([
            ("연체", "갚기로 한 날까지 갚지 못한 상태. 이 도구의 정답은 '다음 달 연체 발생 여부'입니다."),
            ("학습용·검증용·평가용", "데이터를 셋으로 나눈 것. 학습용으로 배우고, 검증용으로 모형과 기준을 고르고, 평가용은 마지막에 한 번만 확인합니다."),
            ("전처리", "빈칸을 채우고 큰 값을 다루고 단위를 맞추는 등, 모형이 읽을 수 있게 데이터를 다듬는 일"),
            ("인코딩", "범주형 변수 → 숫자 변환. '남·여'처럼 종류를 나타내는 값을 모형이 계산할 수 있는 숫자로 바꾸는 일"),
            ("cut-off", "연체 확률이 이 값 이상이면 '연체할 고객'으로 보는 기준선. 낮추면 더 많이 찾지만 헛된 연락도 늘어납니다."),
            ("AUC", "모형이 연체 고객과 정상 고객을 얼마나 잘 가려내는지 나타내는 값. 0.5는 무작위, 1에 가까울수록 좋습니다."),
            ("민감도(재현율)", "실제 연체 고객 중 모형이 찾아낸 비율"),
            ("예상 절감액", "연락으로 막을 것으로 예상되는 손실에서 연락 비용을 뺀 금액. 가정에 따른 예상값입니다."),
            ("문자 · 개별 안내", "문자는 비용이 싸서 넓게 보내고, 담당자 개별 안내는 인원 한도가 있어 기대 절감액이 큰 고객부터 배정합니다."),
        ], columns=["용어", "쉬운 설명"]))


# ══════════════════════════════════════════════════════════════
# 빠른 분석: 모형을 직접 만들지 않아도 추천 설정으로 한 번에 분석하고 결과·전략을 보여 줌(내려받기는 8단계)
# ══════════════════════════════════════════════════════════════
elif page == QUICK:
    header("Q", "빠른 분석: 결과와 전략 한눈에", "모형을 직접 만들지 않아도 됩니다. 고객 파일만 고르면 추천 설정으로 한 번에 분석하고, 결과와 전략을 이 화면에서 먼저 보여 줍니다. "
           "왼쪽 1~7단계에서 같은 결과를 단계별로 확인하고 직접 조정한 뒤, 마지막 8단계에서 보고서와 표를 내려받습니다.", "버튼 한 번")
    is_rec = (setup["valid_pct"], setup["test_pct"]) == (REC_SPLIT["valid_pct"], REC_SPLIT["test_pct"]) and set(setup["features"]) == set(core.FEATURES)
    trained = data_key() is not None and st.session_state.get("trained_key") == data_key()

    st.markdown("#### ① 고객 데이터 고르기")
    a, b = st.columns([1.4, 1])
    with a:
        up = st.file_uploader("과거 고객 파일 (CSV 또는 엑셀, 다음 달 연체 여부가 들어 있는 파일)", type=["csv", "xlsx", "xls"], key="quick_up")
        if up is not None and st.session_state.get("train_up_id") != up.file_id:
            st.session_state.update(train_bytes=up.getvalue(), train_name=up.name, target=None, trained_key=None, train_up_id=up.file_id)
            setup["features"] = list(core.FEATURES)
            st.rerun()
    with b:
        st.write("파일이 없다면 예시 데이터로 확인할 수 있습니다.")
        st.button("예시 데이터로 바로 분석 (30,000명)", width="stretch", on_click=start_quick, args=(True,))
        if st.session_state.get("train_bytes") is not None:
            st.caption(f"지금 데이터: **{st.session_state['train_name']}**")
    if st.session_state.pop("quick_err", False):
        st.error("이 파일로는 분석할 수 없습니다. 필요한 열(신용한도, 상환상태 6개, 청구액 6개, 상환액 6개)과 정답 열(1 = 다음 달 연체 발생, 0 = 정상 납부)이 있는지 "
                 f"**{PAGES[0]}**에서 확인해 주세요.")

    if st.session_state.get("train_bytes") is not None and not trained:
        st.markdown("#### ② 분석 실행")
        tr_pct = 100 - setup["valid_pct"] - setup["test_pct"]
        st.write(f"분할 비율 **{tr_pct} : {setup['valid_pct']} : {setup['test_pct']}**, 변수 **{len(setup['features'])}개**" + (" (추천 설정)" if is_rec else " (직접 바꾼 설정)")
                 + ", 3단계의 비용·효과 가정으로 세 모형을 학습하고 비교합니다. 보통 10~40초가 걸립니다.")
        r1, r2 = st.columns([1, 2.2])
        r1.button("한 번에 분석하기", type="primary", width="stretch", on_click=start_quick)
        if not is_rec:
            r2.button("추천 설정(60 : 20 : 20, 추천 변수 14개)으로 되돌리기", on_click=reset_recommended)

    if trained:
        T = get_model()
        if T:
            C = cost_dict()
            D = core.decide(T, C, cfg["cap_pct"] / 100)
            qkey = hashlib.md5(repr((data_key(), sorted(cfg.items()))).encode()).hexdigest()
            if st.session_state.get("quick_doc_key") != qkey:              # 같은 데이터·설정이면 다시 계산하지 않음
                with st.spinner("결과를 정리하는 중입니다..."):
                    st.session_state["quick_doc"] = rpt.build(T, D, C, cfg, setup, st.session_state["train_name"], lambda v: money_fmt().format(conv(v)), U)
                    st.session_state["quick_doc_key"] = qkey
            doc = st.session_state["quick_doc"]
            v, S = doc["v"], doc["v"]["S"]
            cur, new = S["cur"], S["new"]
            base_txt = rpt.rule_text(doc)

            st.markdown("#### ② 결과 한눈에")
            st.caption(f"{st.session_state['train_name']} · 분할 {v['split']} · 변수 {v['n_feat']}개" + (" (추천 설정)" if is_rec else " (직접 바꾼 설정)") + f" · 금액 단위 {U}")
            k = st.columns(5)
            for col, (name, val, sub) in zip(k, doc["kpis"]):
                card(col, name, str(val).replace("$", "&#36;"), str(sub).replace("$", "&#36;"))
            st.markdown(f"<div class='bar' style='text-align:left'>{rpt.esc(base_txt['headline']).replace('$', '&#36;')}</div>", unsafe_allow_html=True)
            g1, g2 = st.columns([1, 1.25])
            with g1:
                cmp = pd.DataFrame({"방식": ["현재 방식", "제안 방식"], "절감액": [conv(cur["예상 절감액"]), conv(new["예상 절감액"])]})
                ch = alt.Chart(cmp).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=70).encode(
                    x=alt.X("방식:N", sort=["현재 방식", "제안 방식"], title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("절감액:Q", title=f"예상 절감액({U})"),
                    color=alt.Color("방식:N", scale=alt.Scale(domain=["현재 방식", "제안 방식"], range=[GRAY, BLUE]), legend=None),
                    tooltip=["방식:N", alt.Tooltip("절감액:Q", format=",.0f")])
                st.altair_chart(ch.properties(height=280, title=f"예상 절감액 비교 (평가용 {S['n_te']:,}명)"), width="stretch")
            with g2:
                st.write("**결과 읽기**")
                st.markdown(esc("\n".join(f"- {x}" for x in base_txt["summary"])))
                st.caption("예상 절감액은 실제 절감액이 아니라 3단계의 비용·효과 가정에 따른 예상값입니다. 가정의 근거와 한계는 7단계에 있습니다.")

            st.markdown("#### ③ 전략: 이번 달 이렇게 연락하세요")
            seg = v["seg"]
            s = st.columns(3)
            s[0].markdown("<div class='card who'><h4>1. 문자는 넓게</h4><ul>"
                          f"<li>기대 절감액이 문자 비용보다 큰 고객 모두에게 보냅니다. 평가용 기준 <b>{new['문자 인원']:,}명</b> (현재 방식 {cur['문자 인원']:,}명).</li>"
                          "<li>지금 연체가 아닌 고객도 포함됩니다. 문자는 비용이 낮아 대상을 좁힐 이유가 작습니다.</li></ul></div>", unsafe_allow_html=True)
            s[1].markdown("<div class='card who'><h4>2. 개별 안내는 돈이 큰 순서로</h4><ul>"
                          f"<li>연체 확률과 청구액을 함께 보고 기대 절감액이 큰 순서로 <b>{new['개별 안내 인원']:,}명</b>(고객의 {cfg['cap_pct']:.1f}%)을 고릅니다.</li>"
                          f"<li>이 가운데 실제로 연체한 고객은 제안 방식 {new['개별 안내 중 실제 연체']:,}명, 현재 방식 {cur['개별 안내 중 실제 연체']:,}명이었습니다(평가용).</li></ul></div>", unsafe_allow_html=True)
            s[2].markdown("<div class='card who'><h4>3. 먼저 볼 고객군</h4><ul>"
                          + (f"<li><b>{seg.iloc[0]['고객군']}</b> {int(seg.iloc[0]['고객 수']):,}명의 연체율은 {seg.iloc[0]['연체율']:.2%}로, 지금 정상인 고객 평균({seg.attrs['ok_rate']:.2%})의 {seg.iloc[0]['지금 정상인 고객 평균 대비']:,.2f}배입니다.</li>"
                             if len(seg) else "<li>지금 정상인 고객 중 연체율이 뚜렷하게 높은 집단은 보이지 않았습니다.</li>")
                          + f"<li>가정을 바꿔 본 {len(S['sens'])}가지 경우 중 {S['n_win']}가지에서 제안 방식의 예상 절감액이 더 큽니다.</li></ul></div>", unsafe_allow_html=True)
            st.write("")
            strat = next(b_ for sec in doc["sections"] if sec["id"] == "strategy" for b_ in sec["blocks"] if b_["type"] == "table" and b_["title"].startswith("현재 방식과"))
            st.dataframe(pd.DataFrame(strat["rows"], columns=strat["head"]), hide_index=True, width="stretch")
            st.caption(esc(strat["title"]) + " · 평가용 데이터 기준. 모형과 기준은 검증용으로만 골랐고 평가용은 마지막에 한 번만 썼습니다.")

            st.markdown("#### ④ 이번 달 관리 명단 (선택)")
            m1, m2 = st.columns([1.4, 1])
            with m1:
                mu = st.file_uploader("이번 달 고객 파일 (CSV 또는 엑셀, 정답 열은 없어도 됩니다)", type=["csv", "xlsx", "xls"], key="quick_month_up")
                if mu is not None and st.session_state.get("month_up_id") != mu.file_id:
                    st.session_state.update(month_K_saved=None, month_bytes=mu.getvalue(), month_name=mu.name, month_up_id=mu.file_id)
            with m2:
                st.write("파일이 없다면 예시로 확인할 수 있습니다.")
                if st.button("예시: 이번 달 고객 1,000명 불러오기", width="stretch", key="quick_month_sample"):
                    st.session_state.update(month_K_saved=None, month_bytes=sample_bytes("sample_this_month.csv"), month_name="예시: 이번 달 고객 1,000명")
            if st.session_state.get("month_bytes") is not None:
                try:
                    mo = rpt.month_facts({**T, **D}, read_bytes(st.session_state["month_bytes"], st.session_state["month_name"]), C, cfg["cap_pct"], st.session_state.get("month_K_saved"))
                except Exception as e:
                    mo = None
                    st.error(f"이 파일로는 명단을 만들 수 없습니다. {e}")
                if mo:
                    st.write(f"**{st.session_state['month_name']}** · 확률을 계산한 고객 {mo['n']:,}명, 정보 부족 {mo['lack']:,}명")
                    k = st.columns(4)
                    card(k[0], "문자·앱 알림 대상", f"{mo['sms']:,}명", f"그중 지금 연체가 아닌 고객 {mo['sms_ok']:,}명")
                    card(k[1], "담당자 개별 안내 대상", f"{mo['call']:,}명", f"한도 {mo['K']:,}명")
                    card(k[2], "기대 절감액", money(mo["saving"]).replace("$", "&#36;"), f"현재 방식 {money(mo['cur_saving'])}".replace("$", "&#36;"))
                    card(k[3], "분포 변화 판정", mo["verdict"], f"{mo['worst']} PSI {mo['worst_psi']:.2f}")
                    st.write("")
                    top = mo["full"].head(10).copy()
                    top["최근 청구액"], top["개별 안내 기대 절감액"] = conv(top["최근 청구액"]), conv(top["개별 안내 기대 절감액"])
                    st.dataframe(top.rename(columns={"최근 청구액": f"최근 청구액({U})", "개별 안내 기대 절감액": f"개별 안내 기대 절감액({U})"}).style.format(
                        {"순위": "{:,}", "연체 확률": "{:.2%}", "손익분기 확률": "{:.2%}", f"최근 청구액({U})": money_fmt(), f"개별 안내 기대 절감액({U})": money_fmt()}),
                        hide_index=True, width="stretch", column_config={"주요 사유": st.column_config.TextColumn(width="large")})
                    st.caption("개별 안내 기대 절감액이 큰 10명입니다. 전체 명단은 6단계에서 볼 수 있고, 8단계에서 받는 엑셀 파일에도 들어갑니다. 주요 사유는 원인이 아니라 신호입니다.")
                    st.button("6단계에서 전체 명단 보기", on_click=go, args=(PAGES[5],), key="quick_go6")

            st.markdown("#### ⑤ 다음: 단계별로 확인한 뒤 마지막에 보고서 받기")
            st.write("여기까지는 결과를 미리 본 것입니다. 2~7단계에서 과정을 차례로 확인하고, **마지막 8단계에서 보고서와 표 전체(엑셀)를 내려받습니다.**")
            n = st.columns(5)
            n[0].button("2단계 데이터 탐색", width="stretch", on_click=go, args=(PAGES[1],), key="quick_go2")
            n[1].button("3단계 변수·가정", width="stretch", on_click=go, args=(PAGES[2],), key="quick_go3")
            n[2].button("4단계 모형 비교", width="stretch", on_click=go, args=(PAGES[3],), key="quick_go4")
            n[3].button("5단계 전략 비교", width="stretch", on_click=go, args=(PAGES[4],), key="quick_go5")
            n[4].button("8단계 보고서 받기", type="primary", width="stretch", on_click=go, args=(PAGES[7],), key="quick_go8")


# ══════════════════════════════════════════════════════════════
# 1. 시작·데이터 올리기 (분할 비율도 여기서 정함: 탐색을 학습용만으로 하려면 분할이 먼저여야 함)
# ══════════════════════════════════════════════════════════════
elif page == PAGES[0]:
    header("1단계", "시작, 데이터 올리기", "과거 고객 파일을 올리고 학습·검증·평가 비율을 정합니다. 이 사이트가 처음이라면 왼쪽 메뉴 맨 위의 **개요**에서 전체 기능을 먼저 볼 수 있습니다.", "파일 하나로 시작")
    has_data, trained = data_key() is not None, data_key() is not None and st.session_state.get("trained_key") == data_key()
    steps = [("1 데이터 올리기", "파일 점검, 분할 비율", has_data), ("2 탐색", "분포, 연체율, 관계", has_data), ("3 전처리·변수", "결측·이상치·인코딩", has_data),
             ("4 모형 비교", "세 모형 학습과 선택", trained), ("5 전략 비교", "cut-off, 예상 절감액", trained), ("6 관리 명단", "문자·개별 안내 대상", trained),
             ("7 근거", "가정, 한계, 출처", True), ("8 보고서", "한 파일로 내려받기", trained)]
    st.markdown("<div class='flow'>" + "".join(f"<div class='st {'on' if on else ''}'><b>{a}</b><span>{b}</span></div>" for a, b, on in steps) + "</div>", unsafe_allow_html=True)
    st.caption("하늘색으로 칠해진 단계는 지금 바로 볼 수 있습니다. 4~6단계와 8단계는 4단계에서 모형을 학습하면 열립니다.")
    st.write("")

    st.markdown("#### 과거 고객 데이터 올리기")
    st.write("다음 달에 실제로 연체했는지(정답)가 들어 있는 과거 데이터를 올리면, 그 데이터로 모형을 새로 학습합니다. 올리는 파일이 바뀌면 모든 결과가 다시 계산됩니다.")
    a, b = st.columns([1.4, 1])
    with a:
        up = st.file_uploader("CSV 또는 엑셀 파일", type=["csv", "xlsx", "xls"])
        if up is not None and st.session_state.get("train_up_id") != up.file_id:   # 새로 올린 파일일 때만 반영
            st.session_state.update(train_bytes=up.getvalue(), train_name=up.name, target=None, trained_key=None, train_up_id=up.file_id)
            setup["features"] = list(core.FEATURES)                                # 파일이 바뀌면 변수는 추천 14개로 되돌림
            st.rerun()                                                             # 위쪽 단계 표시와 옆 메뉴까지 새 데이터 기준으로 다시 그림
    with b:
        st.write("파일이 없다면 예시 데이터로 시작할 수 있습니다.")
        if st.button("예시 데이터로 시작 (대만 신용카드 고객 30,000명)", width="stretch"):
            st.session_state.update(train_bytes=sample_bytes("sample_credit.csv"), train_name="예시 데이터 (30,000명)", target=None, trained_key=None)
            setup["features"] = list(core.FEATURES)
            st.rerun()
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
            st.rerun()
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

        # ── 데이터 분할 비율: 권장값을 알려 주되 직접 바꿀 수 있음 ──
        st.divider()
        st.markdown("#### 데이터 분할 비율")
        st.write("탐색과 전처리 값 계산은 **학습용**에서만, 모형과 cut-off 선택은 **검증용**에서만 하고, **평가용**은 마지막에 한 번만 엽니다. "
                 "그래서 탐색을 시작하기 전에 먼저 나눕니다.")

        def _reset_split():
            st.session_state.update(sl_valid=REC_SPLIT["valid_pct"], sl_test=REC_SPLIT["test_pct"])

        s1, s2, s3 = st.columns([1, 1, 1.25])
        st.session_state.setdefault("sl_valid", int(setup["valid_pct"]))
        st.session_state.setdefault("sl_test", int(setup["test_pct"]))
        v_pct = s1.slider("검증용 비율(%)", 10, 30, step=5, key="sl_valid", help="모형, 설정, cut-off를 고르는 데 쓰는 데이터")
        t_pct = s2.slider("평가용 비율(%)", 10, 30, step=5, key="sl_test", help="모든 선택이 끝난 뒤 한 번만 여는 데이터")
        if (v_pct, t_pct) != (setup["valid_pct"], setup["test_pct"]):
            setup.update(valid_pct=v_pct, test_pct=t_pct)
            st.session_state["trained_key"] = None
            st.rerun()                                # 옆 메뉴의 분할 표시까지 새 비율로 다시 그림
        with s3:
            is_rec = (v_pct, t_pct) == (REC_SPLIT["valid_pct"], REC_SPLIT["test_pct"])
            st.markdown(f"<div class='card'><div class='sub'>지금 비율 (학습 : 검증 : 평가)</div><div class='big'>{100 - v_pct - t_pct} : {v_pct} : {t_pct}</div>"
                        f"<div class='sub'>{'권장 비율입니다' if is_rec else '권장 비율(60 : 20 : 20)과 다릅니다'}</div></div>", unsafe_allow_html=True)
            st.button("권장 비율(60 : 20 : 20)로 되돌리기", on_click=_reset_split, disabled=is_rec, width="stretch")
        st.caption("**권장 60 : 20 : 20의 이유** · 학습용이 절반을 넘어야 모형이 안정되고, 검증용과 평가용이 각각 20%는 되어야 연체 고객 수가 충분해 지표가 흔들리지 않습니다. "
                   "분석 검증 노트북도 이 비율로 진행했으므로, 권장 비율과 추천 변수 14개를 그대로 두면 보고서와 같은 숫자가 나옵니다. "
                   "세 세트의 연체율이 같게 유지되도록 층화 추출로 나눕니다.")
        try:      # 분할과 전처리를 미리 실행해 학습할 수 있는 데이터인지 확인(결과는 저장되어 다음 단계에서 다시 씀)
            P = prep_cached(st.session_state["train_bytes"], st.session_state["train_name"], tgt, *setup_args())
            sp = pd.DataFrame({"세트": ["학습용(Train)", "검증용(Valid)", "평가용(Test)"], "고객 수": [len(P["y_tr"]), len(P["y_va"]), len(P["y_te"])],
                               "연체 고객": [int(P["y_tr"].sum()), int(P["y_va"].sum()), int(P["y_te"].sum())],
                               "연체율": [P["y_tr"].mean(), P["y_va"].mean(), P["y_te"].mean()]})
            bar = alt.Chart(sp).mark_bar(cornerRadius=4, height=26).encode(
                x=alt.X("고객 수:Q", stack="zero", title="고객 수(명)"), order=alt.Order("순서:Q"),
                color=alt.Color("세트:N", scale=alt.Scale(domain=list(sp["세트"]), range=[BLUE, AQUA, ORANGE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["세트:N", alt.Tooltip("고객 수:Q", format=","), alt.Tooltip("연체 고객:Q", format=","), alt.Tooltip("연체율:Q", format=".2%")])
            st.altair_chart(bar.transform_calculate(순서="indexof(['학습용(Train)', '검증용(Valid)', '평가용(Test)'], datum.세트)").properties(height=90), width="stretch")
            table(sp, {"고객 수": "{:,}", "연체 고객": "{:,}", "연체율": "{:.2%}"})
            st.success(f"데이터 준비가 끝났습니다. 왼쪽에서 **{PAGES[1]}**으로 이동해 주세요.")
        except Exception as e:
            st.error(f"이 파일로는 학습할 수 없습니다. {e} "
                     f"지금은 고객 {len(clean):,}명(연체 {int(clean[tgt].sum()):,}명, 정상 {int((clean[tgt] == 0).sum()):,}명)입니다.")
        st.write("")
        report_panel("data", 1)


# ══════════════════════════════════════════════════════════════
# 2. 데이터 탐색 (학습용만)
# ══════════════════════════════════════════════════════════════
elif page == PAGES[1]:
    header("2단계", "데이터 탐색", "어떤 고객이 다음 달에 연체하는지 살펴봅니다. 검증용과 평가용을 미리 보면 성과가 실제보다 좋게 나오므로 **학습용 데이터만** 사용합니다.", "학습용 데이터만 사용")
    if need_data() and (P := get_prep()):
        F, y = P["F_tr"], P["y_tr"]
        base = float(y.mean())
        cls = pd.Series(np.where(y.to_numpy() == 1, CLS[1], CLS[0]), index=F.index)
        cands = [c for c in core.CANDIDATES if c in F.columns]
        in_model = set(setup["features"])
        label = lambda c: core.kor(c) + ("" if c in in_model else " (모형에 넣지 않은 변수)")
        # 다른 단계에 다녀와도 고른 변수와 직접 그린 그래프가 그대로 남게 함(보고서의 추가 항목이 이 선택을 씀)
        saved = st.session_state.get("rep_extra") or {}
        sd = saved.get("draw") or {}
        for k_, v_, ok_ in [("rate_var", saved.get("rate_var"), cands), ("g_kind", sd.get("kind"), None), ("g_x", sd.get("x"), cands), ("g_y", sd.get("y"), cands), ("g_bins", sd.get("bins"), None),
                            ("g_trim", sd.get("trim"), None), ("g_split", sd.get("split"), None), ("g_bar", sd.get("bar"), None), ("g_line", sd.get("line"), None)]:
            if v_ is not None and k_ not in st.session_state and (ok_ is None or v_ in ok_):
                st.session_state[k_] = v_
        k = st.columns(4)
        card(k[0], "학습용 고객", f"{len(F):,}명", f"전체의 {100 - setup['valid_pct'] - setup['test_pct']}%")
        card(k[1], "학습용 평균 연체율", f"{base:.2%}", "그래프의 점선")
        now_ok = (F["PAY_0"] == 0)
        card(k[2], "지금 연체가 아닌 고객", f"{int(now_ok.sum()):,}명", f"그중 {y[now_ok.values].mean():.2%}가 다음 달 연체")
        card(k[3], "지금 연체 중인 고객", f"{int((~now_ok).sum()):,}명", f"그중 {y[(~now_ok).values].mean():.2%}가 다음 달 연체")
        st.write("")
        t_rate, t_draw, t_list, t_seg, t_corr = st.tabs(["연체율로 보기", "그래프 직접 그리기", "변수 목록·자료형", "주목할 고객군", "관련성 한눈에"])

        # ── 변수별 연체율 ──
        with t_rate:
            st.markdown("#### 변수 값에 따라 다음 달 연체율이 어떻게 달라지나요")
            left, right = st.columns([1, 2.4])
            with left:
                var = st.selectbox("변수 선택", cands, format_func=label, key="rate_var")
                st.caption(VAR_HELP.get(var, core.kor(var)))
            t = core.bin_rates(F[var], y)
            with right:
                st.altair_chart(rate_chart(t, base, core.kor(var)), width="stretch")
            st.info("**자동 해석** · " + core.describe_rates(t, base, core.kor(var)))
            with st.expander("구간별 숫자 보기"):
                table(t.assign(**{"평균 대비": t["연체율"] / base}), {"고객 수": "{:,}", "연체율": "{:.2%}", "평균 대비": "{:,.2f}배"})

        # ── 그래프 직접 그리기: 5가지 그래프 ──
        with t_draw:
            st.markdown("#### 그래프 종류와 변수를 골라 직접 살펴보기")
            KINDS = ["히스토그램", "상자 그림", "산점도", "막대 그래프", "선 그래프"]
            LINES = ["월별 연체 중인 고객 비율", "월별 평균 청구액", "월별 평균 상환액"]
            EXAMPLES = [("한도 사용률 분포", dict(g_kind="히스토그램", g_x="UTIL")),
                        ("청구액 이상치", dict(g_kind="상자 그림", g_x="BILL_AMT1")),
                        ("미사용과 연체 관계", dict(g_kind="막대 그래프", g_x="INACTIVE", g_bar="다음 달 연체율")),
                        ("한도와 청구액 패턴", dict(g_kind="산점도", g_x="LIMIT_BAL", g_y="BILL_AMT1")),
                        ("월별 연체 흐름", dict(g_kind="선 그래프", g_line=LINES[0]))]
            st.session_state.setdefault("g_kind", KINDS[0])
            st.session_state.setdefault("g_x", "UTIL")
            st.session_state.setdefault("g_y", "BILL_AMT1")
            st.caption("이런 것을 확인해 보세요. 누르면 그래프가 바로 바뀝니다. 예: 한도 사용률의 분포가 어떤지, 최근 청구액에 이상치가 있는지, 6개월 미사용 여부와 연체의 관계, 신용한도와 청구액 사이의 패턴, 연체 고객이 몇 달 전부터 달라지는지")
            ex_cols = st.columns(len(EXAMPLES))
            for col, (txt, vals) in zip(ex_cols, EXAMPLES):
                col.button(txt, key="ex_" + txt, on_click=lambda v=vals: st.session_state.update(v), width="stretch")
            left, right = st.columns([1, 2.4])
            with left:
                kind = st.radio("그래프 종류", KINDS, key="g_kind")
                if kind != "선 그래프":
                    gx = st.selectbox("변수" if kind != "산점도" else "가로축 변수", cands, format_func=label, key="g_x")
                if kind == "산점도":
                    gy = st.selectbox("세로축 변수", cands, format_func=label, key="g_y")
                if kind == "히스토그램":
                    bins = st.slider("구간 수", 10, 60, 30, 5, key="g_bins")
                    trim = st.checkbox("양 끝 1%를 빼고 가운데만 크게 보기", True, key="g_trim")
                    split = st.checkbox("연체 여부로 나눠 색칠", True, key="g_split")
                if kind == "막대 그래프":
                    bar_y = st.radio("막대 높이", ["고객 수", "다음 달 연체율"], key="g_bar")
                if kind == "선 그래프":
                    line_what = st.radio("무엇을 볼까요", LINES, key="g_line")
            with right:
                if kind == "히스토그램":
                    st.markdown("**이 그래프로 볼 수 있는 것**")
                    keywords(["값이 몰린 구간", "한쪽으로 치우쳤는지", "꼬리가 긴지", "연체 고객이 많은 구간"])
                    st.altair_chart(hist_chart(F[gx], cls if split else None, core.kor(gx), bins, trim), width="stretch")
                    mean_, med_ = float(F[gx].mean()), float(F[gx].median())
                    shape = "평균이 중앙값보다 커서 큰 값 쪽으로 꼬리가 깁니다" if mean_ > med_ * 1.1 + 1e-9 else "평균이 중앙값보다 작아 작은 값 쪽으로 꼬리가 깁니다" if mean_ < med_ * 0.9 - 1e-9 else "평균과 중앙값이 비슷해 한쪽으로 크게 치우치지 않았습니다"
                    st.info(f"**자동 해석** · '{core.kor(gx)}'의 평균은 {mean_:,.2f}, 중앙값은 {med_:,.2f}입니다. {shape}.")
                elif kind == "상자 그림":
                    st.markdown("**이 그래프로 볼 수 있는 것**")
                    keywords(["이상치가 있는지", "가운데 절반이 놓인 범위", "연체·정상 고객의 차이"])
                    st.altair_chart(box_chart({c: F[gx][(cls == c).to_numpy()] for c in CLS}, core.kor(gx)), width="stretch")
                    o = core.iqr_outliers(F[gx])
                    med = {c: float(F[gx][(cls == c).to_numpy()].median()) for c in CLS}
                    st.info(f"**자동 해석** · 상자 그림 기준(사분위 범위의 1.5배 밖)으로 경계를 벗어난 고객은 {o['경계 밖 고객 수']:,}명({o['경계 밖 비율']:.2%})입니다. "
                            f"중앙값은 정상 납부 고객 {med[CLS[0]]:,.2f}, 연체 발생 고객 {med[CLS[1]]:,.2f}입니다. 점은 집단별로 최대 150개만 그렸습니다.")
                elif kind == "산점도":
                    st.markdown("**이 그래프로 볼 수 있는 것**")
                    keywords(["두 변수 사이의 패턴", "함께 커지는지", "연체 고객이 몰린 영역"])
                    n_s = min(3000, len(F))
                    idx = F.sample(n_s, random_state=42).index
                    d = pd.DataFrame({"x": F.loc[idx, gx].astype(float), "y": F.loc[idx, gy].astype(float), "연체 여부": cls.loc[idx]})
                    ch = alt.Chart(d).mark_circle(size=22, opacity=0.45).encode(
                        x=alt.X("x:Q", title=core.kor(gx)), y=alt.Y("y:Q", title=core.kor(gy)),
                        color=alt.Color("연체 여부:N", scale=CLS_COLOR, legend=alt.Legend(orient="top", title=None)),
                        tooltip=[alt.Tooltip("x:Q", format=num_fmt(d["x"]), title=core.kor(gx)), alt.Tooltip("y:Q", format=num_fmt(d["y"]), title=core.kor(gy)), "연체 여부:N"])
                    st.altair_chart(ch.properties(height=380).interactive(), width="stretch")
                    r = float(F[gx].astype(float).corr(F[gy].astype(float))) if gx != gy else 1.0
                    strength = "강한" if abs(r) >= 0.7 else "중간 정도의" if abs(r) >= 0.3 else "약한"
                    st.info(f"**자동 해석** · 두 변수의 상관계수는 {r:.2f}로 {strength} {'양의' if r >= 0 else '음의'} 관계입니다(학습용 전체 기준). "
                            f"그래프에는 무작위로 뽑은 {n_s:,}명만 그렸습니다. 마우스 휠로 확대하고 끌어서 옮길 수 있습니다.")
                elif kind == "막대 그래프":
                    st.markdown("**이 그래프로 볼 수 있는 것**")
                    keywords(["값(구간)별 고객 수", "집단별 연체율 차이", "평균보다 위험한 집단"])
                    t = core.bin_rates(F[gx], y)
                    if bar_y == "다음 달 연체율":
                        st.altair_chart(rate_chart(t, base, core.kor(gx), 360), width="stretch")
                        st.info("**자동 해석** · " + core.describe_rates(t, base, core.kor(gx)))
                    else:
                        ch = alt.Chart(t).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                            x=alt.X("구간:N", sort=list(t["구간"]), title=core.kor(gx), axis=alt.Axis(labelAngle=0, labelLimit=190, labelOverlap=False, labelExpr="split(datum.label, ' ~ ')")),
                            y=alt.Y("고객 수:Q", title="고객 수(명)"), tooltip=["구간:N", alt.Tooltip("고객 수:Q", format=","), alt.Tooltip("연체율:Q", format=".2%")])
                        st.altair_chart((ch + ch.mark_text(dy=-8, color="#191919").encode(text=alt.Text("고객 수:Q", format=","))).properties(height=360), width="stretch")
                        top = t.loc[t["고객 수"].idxmax()]
                        st.info(f"**자동 해석** · 고객이 가장 많은 구간은 '{top['구간']}'로 {int(top['고객 수']):,}명({top['고객 수'] / len(F):.2%})입니다.")
                else:
                    st.markdown("**이 그래프로 볼 수 있는 것**")
                    keywords(["시간에 따른 변화", "연체 고객과 정상 고객의 차이", "언제부터 벌어지는지"])
                    months = ["5개월 전", "4개월 전", "3개월 전", "2개월 전", "1개월 전", "최근 달"]
                    cols_m = {LINES[0]: core.PAY[::-1], LINES[1]: core.BILL[::-1], LINES[2]: core.PAID[::-1]}[line_what]
                    rows = []
                    for c_ in CLS:
                        part = F.loc[(cls == c_).to_numpy(), cols_m]
                        vals = (part > 0).mean() * 100 if line_what == LINES[0] else part.mean()
                        rows.append(pd.DataFrame({"달": months, "값": vals.to_numpy(), "다음 달": c_}))
                    d = pd.concat(rows)
                    ytitle = "연체 중인 고객 비율(%)" if line_what == LINES[0] else f"평균 금액({cfg['unit_name']})"
                    ch = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5).encode(
                        x=alt.X("달:N", sort=months, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("값:Q", title=ytitle),
                        color=alt.Color("다음 달:N", scale=CLS_COLOR, legend=alt.Legend(orient="top", title="다음 달 결과")),
                        tooltip=["달:N", "다음 달:N", alt.Tooltip("값:Q", format=",.2f")])
                    st.altair_chart(ch.properties(height=360), width="stretch")
                    first = d[d["달"] == months[0]].set_index("다음 달")["값"]; last = d[d["달"] == months[-1]].set_index("다음 달")["값"]
                    unit_ = "%" if line_what == LINES[0] else ""
                    st.info(esc(f"**자동 해석** · 다음 달 연체가 발생한 고객은 {months[0]} {first[CLS[1]]:,.2f}{unit_}에서 최근 달 {last[CLS[1]]:,.2f}{unit_}로, "
                                f"정상 납부 고객은 {first[CLS[0]]:,.2f}{unit_}에서 {last[CLS[0]]:,.2f}{unit_}로 움직였습니다. 두 선의 간격이 벌어지는 시점을 보세요."))
            st.caption("모든 그래프는 학습용 데이터로 그립니다. 그래프 위에 마우스를 올리면 값이 보입니다.")

        # ── 변수 목록과 자료형 ──
        with t_list:
            st.markdown("#### 변수 목록과 자료형")
            st.write("변수가 수치형인지 범주형인지, 빈칸이 얼마나 있는지에 따라 전처리 방법이 달라집니다. 결측은 값을 채우기 **전** 학습용 원본에서 셌습니다.")
            ov = core.var_overview(P["R_tr"], F, cands)
            ov.insert(2, "모형 입력", np.where(ov["변수"].isin(in_model), "넣음", "-"))
            k = st.columns(4)
            card(k[0], "변수 후보", f"{len(ov):,}개", f"원본 {int((ov['구분'] == '원본').sum()):,}개 + 파생 {int((ov['구분'] == '파생').sum()):,}개")
            card(k[1], "수치형(연속)", f"{int((ov['유형'] == '수치형(연속)').sum()):,}개", "금액, 비율")
            card(k[2], "순서형·범주형", f"{int((ov['유형'] != '수치형(연속)').sum()):,}개", "개월·횟수, 코드")
            card(k[3], "결측이 있는 변수", f"{int((ov['결측 수'] > 0).sum()):,}개", "3단계 결측치 탭에서 처리 확인")
            st.write("")
            table(ov, {"결측 수": "{:,}", "결측 비율": "{:.2%}", "고유값 수": "{:,}"}, height=390)
            a, b = st.columns([1.3, 1])
            with a:
                st.markdown("**변수 유형 분포**")
                tc = ov.groupby(["유형", "구분"]).size().reset_index(name="변수 수")
                ch = alt.Chart(tc).mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
                    y=alt.Y("유형:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220, labelOverlap=False)), x=alt.X("변수 수:Q", title="변수 수(개)", axis=alt.Axis(tickMinStep=1)),
                    color=alt.Color("구분:N", scale=alt.Scale(domain=["원본", "파생"], range=[BLUE, AQUA]), legend=alt.Legend(orient="top", title=None)),
                    order=alt.Order("구분:N"), tooltip=["유형:N", "구분:N", "변수 수:Q"])
                st.altair_chart(ch.properties(height=alt.Step(38)), width="stretch")
            with b:
                st.markdown("**유형에 따라 달라지는 처리**")
                st.write("- **수치형(연속)**: 금액과 비율. 단위가 달라 표준화가 필요합니다.\n"
                         "- **순서형(개월·횟수)**: 코드처럼 보이지만 클수록 위험하다는 순서가 있어 숫자 그대로 씁니다.\n"
                         "- **범주형(순서 없음)**: 성별·학력·결혼. 넣을 때는 원-핫 인코딩이 필요합니다.\n"
                         "- **범주형(0/1)**: 이미 0과 1이라 그대로 씁니다.")

        # ── 주목할 고객군 ──
        with t_seg:
            st.markdown("#### 주목할 고객군")
            seg = core.watch_segments(F, y)
            st.write(f"**지금은 연체가 아니라서 기존 방식(연체 중인 고객만 연락)에서는 빠지는데**, 다음 달 연체율이 높은 집단입니다. "
                     f"비교 기준은 지금 연체가 아닌 고객의 평균 연체율 {seg.attrs['ok_rate']:.2%}입니다.")
            if len(seg):
                cols = st.columns(len(seg))
                for c, (_, r) in zip(cols, seg.iterrows()):
                    c.markdown(f"<div class='card'><div class='sub'>{r['고객군']}</div><div class='big'>{r['연체율']:.2%}</div>"
                               f"<div class='sub'>{int(r['고객 수']):,}명 · 정상 고객 평균의 {r['지금 정상인 고객 평균 대비']:,.2f}배</div></div>", unsafe_allow_html=True)
                st.markdown("<div class='bar'>이 고객들이 바로 '연체 전에 먼저 연락'해야 하는 대상입니다. 6단계 명단에서 사유와 함께 나옵니다.</div>", unsafe_allow_html=True)
            else:
                st.write("이 데이터에서는 뚜렷한 고객군이 보이지 않습니다.")

        # ── 상관 ──
        with t_corr:
            st.markdown("#### 변수와 연체의 관련성 한눈에 보기")
            cr = F[cands].astype(float).corrwith(pd.Series(y.values, index=F.index)).rename("상관계수").reset_index().rename(columns={"index": "변수"})
            cr["이름"] = cr["변수"].map(label)
            cr["방향"] = np.where(cr["상관계수"] >= 0, "클수록 연체가 많음", "클수록 연체가 적음")
            only = st.checkbox("모형에 넣은 변수만 보기", True)
            if only:
                cr = cr[cr["변수"].isin(in_model)]
            ch = alt.Chart(cr).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("이름:N", sort=alt.EncodingSortField("상관계수", order="descending"), title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
                x=alt.X("상관계수:Q", title="다음 달 연체와의 상관계수"),
                color=alt.Color("방향:N", scale=alt.Scale(domain=["클수록 연체가 많음", "클수록 연체가 적음"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["이름:N", alt.Tooltip("상관계수:Q", format=".2f")]).properties(height=max(120, 28 * len(cr)))
            st.altair_chart(ch, width="stretch")
            st.caption("상관계수는 직선 관계만 보여 줍니다. 관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다.")

        # 지금 고른 변수와 직접 그린 그래프를 기억해 둠(보고서의 추가 항목에 씀)
        ss = st.session_state
        ss["rep_extra"] = dict(rate_var=ss.get("rate_var"), draw=dict(kind=ss.get("g_kind"), x=ss.get("g_x"), y=ss.get("g_y"), bins=ss.get("g_bins", 30), trim=ss.get("g_trim", True),
                                                                     split=ss.get("g_split", True), bar=ss.get("g_bar", "고객 수"), line=ss.get("g_line", "월별 연체 중인 고객 비율")))
        st.write("")
        report_panel("explore", 2)


# ══════════════════════════════════════════════════════════════
# 3. 전처리·변수·가정
# ══════════════════════════════════════════════════════════════
elif page == PAGES[2]:
    header("3단계", "전처리, 변수 선정, 가정 설정", "데이터를 어떻게 나누고 다듬었는지 항목별로 확인하고, 모형에 넣을 변수와 연락 비용·효과 가정을 정합니다.", "값은 학습용에서만 계산")
    if need_data() and (P := get_prep()):
        F, y = P["F_tr"], P["y_tr"]
        cands = [c for c in core.CANDIDATES if c in F.columns]
        t_split, t_na, t_out, t_num, t_enc, t_var, t_cost = st.tabs(["데이터 분할", "결측치", "이상치", "수치형 변환", "인코딩", "변수 선정", "비용·효과 가정"])

        with t_split:
            st.markdown("#### 데이터 분할")
            sp = pd.DataFrame({"세트": ["학습용(Train)", "검증용(Valid)", "평가용(Test)"],
                               "역할": ["모형 학습, 탐색, 전처리 값 계산", "모형·설정·cut-off 선택", "모든 선택이 끝난 뒤 최종 확인(한 번만)"],
                               "고객 수": [len(P["y_tr"]), len(P["y_va"]), len(P["y_te"])],
                               "연체 고객": [int(P["y_tr"].sum()), int(P["y_va"].sum()), int(P["y_te"].sum())],
                               "연체율": [P["y_tr"].mean(), P["y_va"].mean(), P["y_te"].mean()]})
            table(sp, {"고객 수": "{:,}", "연체 고객": "{:,}", "연체율": "{:.2%}"})
            st.caption(f"층화 추출로 {100 - setup['valid_pct'] - setup['test_pct']} : {setup['valid_pct']} : {setup['test_pct']}로 나눴습니다. 세 세트의 연체율이 같게 유지되어, 검증용·평가용 성과가 실제 고객 구성에서의 성과를 그대로 반영합니다. "
                       f"세 세트에 겹치는 고객은 없습니다. 비율은 **{PAGES[0]}**에서 바꿀 수 있습니다.")
            st.markdown("<div class='bar'>아래 탭의 대체값, 평균, 표준편차, 인코딩 값 목록은 모두 학습용에서만 계산하고 검증용·평가용에는 그대로 적용합니다.</div>", unsafe_allow_html=True)

        with t_na:
            st.markdown("#### 결측치: 빈칸이 얼마나 있고 어떻게 채우나요")
            raw_cols = [c for c in core.ORIGINAL if c in P["R_tr"].columns]
            na = pd.DataFrame({"변수": [core.kor(c) for c in raw_cols], "학습용": [int(P["R_tr"][c].isna().sum()) for c in raw_cols],
                               "검증용": [int(P["R_va"][c].isna().sum()) for c in raw_cols], "평가용": [int(P["R_te"][c].isna().sum()) for c in raw_cols]})
            na["합계"] = na[["학습용", "검증용", "평가용"]].sum(axis=1)
            k = st.columns(4)
            card(k[0], "빈칸이 있는 변수", f"{int((na['합계'] > 0).sum()):,}개", f"원본 변수 {len(raw_cols):,}개 중")
            card(k[1], "빈칸 수", f"{int(na['합계'].sum()):,}칸", "세 세트 합계")
            card(k[2], "값을 채운 고객", f"{P['filled']['tr'] + P['filled']['va'] + P['filled']['te']:,}명", f"학습 {P['filled']['tr']:,} · 검증 {P['filled']['va']:,} · 평가 {P['filled']['te']:,}")
            card(k[3], "정보 부족 고객", f"{len(P['lack']):,}명", "채우지 않고 분리")
            st.write("")
            if (na["합계"] > 0).any():
                table(na[na["합계"] > 0].sort_values("합계", ascending=False), {c: "{:,}" for c in ["학습용", "검증용", "평가용", "합계"]})
            else:
                st.success("이 데이터에는 빈칸이 없습니다. 아래 방법은 빈칸이 있는 파일을 올렸을 때 자동으로 적용됩니다. (6단계 예시 파일에는 일부러 빈칸을 넣어 두었습니다.)")
            fill = P["fill"]
            how = pd.DataFrame([
                ("신용한도", "학습용 중앙값", "치우친 금액이라 평균은 고액 고객에게 끌려감", f"{fill['LIMIT_BAL']:,.0f}"),
                ("청구액 6개", "학습용 중앙값", "크게 치우친 금액", f"최근 달 {fill['BILL_AMT1']:,.0f}"),
                ("상환액 6개", "학습용 중앙값", "크게 치우친 금액", f"최근 달 {fill['PAY_AMT1']:,.0f}"),
                ("상환상태 6개", "학습용 최빈값", "순서가 있는 코드라 평균은 뜻이 없음", f"최근 달 {fill['PAY_0']:,.0f}"),
                ("핵심 12개 항목의 절반 이상이 빈 고객", "채우지 않고 '정보 부족'으로 분리", "추측한 값으로 연락 순서를 정하지 않기 위함", "-"),
            ], columns=["대상", "채우는 방법", "이유", "학습용에서 구한 값"])
            st.markdown("**채우는 방법** (대체값은 학습용에서만 계산. 핵심 12개 항목 = 상환상태 6개 + 청구액 6개)")
            table(how)

        with t_out:
            st.markdown("#### 이상치: 큰 값을 어떻게 다뤘나요")
            num_c = [c for c in ["BILL_AMT1", "LIMIT_BAL", "PAY_AMT1", "UTIL", "BILL_TREND", "PAY_RATIO", "PAY_RATIO6"] if c in F.columns]
            left, right = st.columns([1, 2.4])
            with left:
                oc = st.selectbox("변수 선택", num_c, format_func=core.kor, key="out_var")
                o = core.iqr_outliers(F[oc])
                st.markdown(f"<div class='card'><div class='sub'>상자 그림 기준 경계 밖 고객</div><div class='big'>{o['경계 밖 고객 수']:,}명</div><div class='sub'>학습용의 {o['경계 밖 비율']:.2%}</div></div>", unsafe_allow_html=True)
            with right:
                st.altair_chart(box_chart({"학습용 전체": F[oc]}, core.kor(oc), 150), width="stretch")
                table(pd.DataFrame([o]).drop(columns=["경계 밖 고객 수", "경계 밖 비율"]), {c: "{:,.2f}" for c in ["최솟값", "1사분위", "중앙값", "3사분위", "최댓값", "아래 경계", "위 경계"]})
            if oc in ("PAY_RATIO", "PAY_RATIO6"):
                st.info("**처리** · 상환 비율은 1을 넘으면 1로 맞췄습니다. 1이면 이미 전액 상환이고, 그보다 큰 숫자는 직전 청구액이 아주 작아서 나눗셈이 커진 결과일 뿐 상환 능력의 차이가 아니기 때문입니다.")
            else:
                st.info("**처리** · 금액 변수는 큰 값이 있어도 자르지 않고 그대로 둡니다. 계산으로 생긴 값이 아니라 실제 고객의 정보이기 때문입니다. 경계 밖이라고 해서 틀린 값이라는 뜻은 아닙니다.")
            b2 = F["BILL_AMT2"]; ratio_raw = (F["PAY_AMT1"] / b2.where(b2 > 0))
            k = st.columns(4)
            card(k[0], "상환 비율: 처리 전 최댓값", f"{ratio_raw.max():,.2f}배", "최근 상환액 ÷ 직전 청구액")
            card(k[1], "1배를 넘는 고객", f"{int((ratio_raw > 1).sum()):,}명", "1로 맞춤(고객은 삭제하지 않음)")
            card(k[2], "갚을 금액이 없던 고객", f"{int((b2 <= 0).sum()):,}명", "'갚을 것이 없음 = 1'로 정함")
            card(k[3], "처리 후 최댓값", f"{F['PAY_RATIO'].max():,.2f}", "0(안 갚음) ~ 1(다 갚음)")
            st.caption("판단 기준은 '큰 값이 계산 때문에 생겼는가, 실제 고객의 값인가'입니다. 상환 비율의 큰 값은 나눗셈 때문에, 금액의 큰 값은 실제로 그런 고객이 있어서 생깁니다.")

        with t_num:
            st.markdown("#### 수치형 변환: 숫자로 바꾸고, 새 변수를 만들고, 단위를 맞춥니다")
            st.markdown("**① 글자로 들어온 값을 숫자로**")
            st.write("엑셀에서 숫자가 글자로 저장되었거나 'N/A' 같은 글자가 섞여 있어도 멈추지 않습니다. 숫자로 바꿀 수 있으면 바꾸고, 바꿀 수 없으면 빈칸으로 보고 결측치 방법으로 채웁니다.")
            st.markdown("**② 원본 변수로 새 변수 만들기 (고객 한 명의 값만으로 계산)**")
            table(pd.DataFrame([(core.kor(c), VAR_HELP[c], "넣음" if c in setup["features"] else "-") for c in core.DERIVED], columns=["파생 변수", "계산 방법과 뜻", "모형 입력"]))
            st.markdown("**③ 표준화: 단위가 다른 변수를 평균 0, 표준편차 1로**")
            X = core.design(F, P["features"], P["levels"])
            sc = pd.DataFrame({"변수": [core.kor(c) for c in X.columns], "학습용 평균": P["scaler"].mean_, "학습용 표준편차": P["scaler"].scale_,
                               "표준화 전 최솟값": X.min().to_numpy(), "표준화 전 최댓값": X.max().to_numpy()})
            Z = P["scaler"].transform(X)
            sc["표준화 후 최솟값"], sc["표준화 후 최댓값"] = Z.min(axis=0), Z.max(axis=0)
            table(sc, {c: "{:,.2f}" for c in sc.columns[1:]}, height=320)
            st.caption("신용한도는 수십만 단위, 한도 사용률은 0~1 단위입니다. 단위를 맞추지 않으면 로지스틱 회귀와 신경망이 숫자가 큰 변수에 끌려갑니다. "
                       "평균과 표준편차는 학습용에서만 계산합니다. 중앙값 기준(로버스트) 방식은 값이 좁은 구간에 몰린 변수에서 극단값이 오히려 커져 쓰지 않았습니다.")

        with t_enc:
            st.markdown("#### 인코딩: 범주형 변수 → 숫자 변환, 그룹화")
            st.write("**인코딩**은 '남·여', '대학·고교'처럼 종류를 나타내는 **범주형 변수를 모형이 계산할 수 있는 숫자로 바꾸는 일**입니다. "
                     "종류가 너무 잘게 나뉘어 있으면 먼저 비슷한 값끼리 **묶습니다(그룹화)**. 바꾸는 방법은 아래 세 가지이고, 변수의 성질에 따라 골라 씁니다.")
            e1, e2, e3 = st.columns(3)
            e1.markdown("<div class='card'><span class='tagline' style='margin-left:0'>라벨 인코딩</span><h4>종류마다 번호표 붙이기</h4>"
                        "<ul><li><b>예</b> · 남 → 1, 여 → 2</li><li>숫자는 이름표일 뿐, <b>크기에 뜻이 없습니다.</b></li>"
                        "<li><b>알맞은 곳</b> · 정답 열(0/1), 크기를 계산하지 않는 나무 모형</li>"
                        "<li><b>주의</b> · 로지스틱 회귀와 신경망은 '2는 1의 두 배'로 계산해 버립니다.</li>"
                        "<li><b>이 앱에서는</b> · 올린 파일의 성별·학력·결혼 코드가 이 상태입니다. 그대로는 모형에 넣지 않습니다.</li></ul></div>", unsafe_allow_html=True)
            e2.markdown("<div class='card'><span class='tagline' style='margin-left:0'>순서형(Ordinal) 인코딩</span><h4>순서대로 숫자 매기기</h4>"
                        "<ul><li><b>예</b> · 연체 없음 → 0, 1개월 연체 → 1, 2개월 연체 → 2</li><li>숫자가 클수록 정도가 큽니다. <b>크기에 뜻이 있습니다.</b></li>"
                        "<li><b>알맞은 곳</b> · 등급, 단계, 개월 수처럼 순서가 있는 변수</li>"
                        "<li><b>주의</b> · 한 칸의 간격이 같다고 보고 계산합니다.</li>"
                        "<li><b>이 앱에서는</b> · 상환상태 6개를 '연체 개월 수'로 바꿔 넣습니다.</li></ul></div>", unsafe_allow_html=True)
            e3.markdown("<div class='card'><span class='tagline' style='margin-left:0'>원-핫(One-Hot) 인코딩</span><h4>종류마다 0/1 칸 만들기</h4>"
                        "<ul><li><b>예</b> · 결혼 여부 → '미혼인가(0/1)', '기타인가(0/1)'</li><li>더미 변수라고도 합니다. 종류 사이에 <b>순서를 만들지 않습니다.</b></li>"
                        "<li><b>알맞은 곳</b> · 순서가 없고 종류가 적은 변수</li>"
                        "<li><b>주의</b> · 종류가 많으면 열이 그만큼 늘어납니다.</li>"
                        "<li><b>이 앱에서는</b> · 성별·학력·결혼을 '변수 선정' 탭에서 직접 넣을 때 씁니다.</li></ul></div>", unsafe_allow_html=True)
            st.caption("참고(수업 기준) · 범주가 5개를 넘는 변수는 더미(원-핫) 처리하지 않는 편이 좋습니다. 열이 범주 수만큼 늘고 범주마다 고객 수가 적어져 결과가 불안정해지기 때문입니다. "
                       "이럴 때는 먼저 그룹화로 범주를 줄이거나, 순서가 있으면 순서형으로 넣습니다.")

            # ── 이 데이터의 범주형 변수별 처리 ──
            st.markdown("**이 데이터의 범주형 변수는 이렇게 바꿨습니다** (값 목록은 학습용에서만 확인)")
            try:
                raw_tr = read_bytes(st.session_state["train_bytes"], st.session_state["train_name"]).reindex(F.index)   # 그룹화 전 원래 코드(학습용 고객만)
            except Exception:
                raw_tr = pd.DataFrame(index=F.index)
            n_pay_raw = int(pd.Series(F["PAY_0_RAW"]).nunique())
            n_pay = int(F["PAY_0"].nunique())
            plan = [("상환상태 6개 (최근 달 ~ 5개월 전)", n_pay_raw, "-2 · -1 · 0 → 0(연체 없음)", n_pay, "있음", "순서형 인코딩",
                     ("범주가 5개를 넘고 " if n_pay > 5 else "") + "연체가 길수록 연체율이 높아지는 순서가 있어, 더미로 펼치지 않고 연체 개월 수 그대로 넣음",
                     "넣음" if any(f_ in setup["features"] for f_ in core.PAY) else "파생 변수로 반영")]
            grp_txt = {"SEX": "없음", "EDUCATION": "설명서에 없는 값 0 · 5 · 6 → 기타", "MARRIAGE": "설명서에 없는 값 0 → 기타"}
            for f_ in core.NOMINAL:
                if f_ in F.columns:
                    n_before = int(pd.to_numeric(raw_tr[f_], errors="coerce").nunique()) if f_ in raw_tr.columns else int(F[f_].nunique())
                    n_after = int(F[f_].nunique())
                    plan.append((core.kor(f_), n_before, grp_txt[f_], n_after, "없음", "원-핫 인코딩" if n_after <= 5 else "그룹화 후 원-핫 인코딩",
                                 f"순서가 없고 범주가 {n_after:,}개로 적어 0/1 열로 펼침" if n_after <= 5 else f"범주가 {n_after:,}개로 많아 더 묶는 것을 권함",
                                 "넣음" if f_ in setup["features"] else "넣지 않음(추천에서 제외)"))
            plan.append(("정답 (다음 달 연체 여부)", 2, "없음", 2, "해당 없음", "라벨 인코딩", "연체 발생 = 1, 정상 납부 = 0으로 번호표만 붙임", "정답"))
            st.table(pd.DataFrame(plan, columns=["변수", "원래 범주 수", "그룹화", "그룹화 후 범주 수", "순서", "쓴 방법", "이유", "모형 입력"]).set_index("변수"))   # 글이 길어 줄바꿈되는 표로 보여 줌

            # ── 한 변수를 세 방법으로 바꿔 보기 ──
            st.divider()
            st.markdown("#### 직접 비교: 한 변수를 세 방법으로 바꾸면")
            demo_opts = [f_ for f_ in core.NOMINAL if f_ in F.columns] + ["PAY_0"]
            demo_name = lambda c: "최근 달 상환상태" if c == "PAY_0" else core.kor(c)
            d1, d2 = st.columns([1, 2.6])
            with d1:
                dv = st.selectbox("변수 선택", demo_opts, format_func=demo_name, key="enc_demo")
                if dv == "PAY_0":
                    codes = sorted(pd.Series(F["PAY_0_RAW"]).dropna().unique().tolist())
                    names = ["연체 없음" if v <= 0 else f"{int(v):,}개월 연체" for v in codes]
                    counts = [int((F["PAY_0_RAW"] == v).sum()) for v in codes]
                    ordinal = [f"{int(max(v, 0)):,}" for v in codes]
                    has_order = True
                else:
                    codes = sorted(F[dv].dropna().unique().tolist())
                    names = [core.VALUE_NAMES[dv].get(int(v), str(v)) for v in codes]
                    counts = [int((F[dv] == v).sum()) for v in codes]
                    ordinal = ["쓰지 않음"] * len(codes)
                    has_order = False
                n_cat = len(codes)
                use = "순서형 인코딩" if has_order else ("원-핫 인코딩" if n_cat <= 5 else "그룹화 후 원-핫 인코딩")
                st.markdown(f"<div class='card'><div class='sub'>범주 수</div><div class='big'>{n_cat:,}개</div>"
                            f"<div class='sub'>순서 {'있음' if has_order else '없음'} · 이 앱의 선택: <b>{use}</b></div></div>", unsafe_allow_html=True)
            with d2:
                code_txt = [f"{int(v):,}" for v in codes]
                oh_names = [f"코드 {c_}" for c_ in code_txt] if dv == "PAY_0" else names          # 원-핫 열 이름
                cmp_ = pd.DataFrame({"파일의 코드": code_txt, "뜻": names, "학습용 고객 수": [f"{c_:,}명" for c_ in counts], "라벨 인코딩(번호표)": [f"{i:,}" for i in range(n_cat)],
                                     "순서형 인코딩(크기에 뜻)": ordinal, "원-핫 인코딩(0/1 열)": ["기준(모든 열이 0)" if i == 0 else f"'{oh_names[i]}' 열만 1" for i in range(n_cat)]})
                st.table(cmp_.set_index("파일의 코드"))
            oh = pd.DataFrame(np.eye(n_cat, dtype=int)[:, 1:], columns=[oh_names[i] for i in range(1, n_cat)])
            oh.insert(0, "값", [f"{c_} ({n_})" for c_, n_ in zip(code_txt, names)])
            with st.expander(f"원-핫 인코딩으로 펼치면 생기는 0/1 열 {n_cat - 1:,}개 보기", expanded=(n_cat > 5)):
                table(oh)
            if dv == "PAY_0":
                st.info(f"**판단** · 최근 달 상환상태는 범주가 {n_cat:,}개라 원-핫으로 펼치면 열이 {n_cat - 1:,}개 생기고, 고객이 몇 명뿐인 열도 생깁니다. "
                        "순서가 있는 변수이므로 0 이하 코드를 '연체 없음(0)'으로 묶은 뒤 **연체 개월 수(순서형)** 로 넣었습니다. 열은 1개로 충분합니다.")
            elif n_cat <= 5:
                st.info(f"**판단** · {rpt.josa(core.kor(dv), '은', '는')} 범주가 {n_cat:,}개이고 순서가 없습니다. 라벨 인코딩 숫자를 그대로 넣으면 모형이 크기로 오해하므로, "
                        f"넣을 때는 **원-핫 인코딩**으로 0/1 열 {n_cat - 1:,}개를 만듭니다. 첫 범주는 기준으로 두어 열을 만들지 않습니다.")
            else:
                st.warning(f"**판단** · {rpt.josa(core.kor(dv), '은', '는')} 범주가 {n_cat:,}개로 5개를 넘습니다. 원-핫으로 펼치기 전에 비슷한 값끼리 더 묶는 것이 좋습니다.")

            # ── 실제로 적용한 내용 ──
            st.divider()
            st.markdown("#### 실제로 적용한 내용")
            st.markdown("**① 그룹화 + 순서형 인코딩: 상환상태 코드 → 연체 개월 수**")
            rawc = pd.Series(F["PAY_0_RAW"].to_numpy(), dtype=float)
            g = pd.DataFrame({"코드": rawc, "y": y.to_numpy()}).groupby("코드")["y"].agg(["size", "mean"]).reset_index()
            g.columns = ["원래 코드", "고객 수", "연체율"]
            g["바꾼 값(연체 개월 수)"] = g["원래 코드"].clip(lower=0)
            g["뜻"] = np.where(g["원래 코드"] <= 0, "연체 없음", g["원래 코드"].map(lambda v: f"{v:,.0f}개월 연체"))
            a, b = st.columns([1, 1.3])
            with a:
                table(g, {"원래 코드": "{:,.0f}", "고객 수": "{:,}", "연체율": "{:.2%}", "바꾼 값(연체 개월 수)": "{:,.0f}"})
            with b:
                d = g.assign(연체율_pct=g["연체율"] * 100, 코드=g["원래 코드"].map(lambda v: f"{v:,.0f}"), 묶음=np.where(g["원래 코드"] <= 0, "0으로 합친 값", "그대로 둔 값"))
                ch = alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("코드:N", sort=list(d["코드"]), title="가장 최근 달 상환상태의 원래 코드", axis=alt.Axis(labelAngle=0)), y=alt.Y("연체율_pct:Q", title="다음 달 연체율(%)"),
                    color=alt.Color("묶음:N", scale=alt.Scale(domain=["0으로 합친 값", "그대로 둔 값"], range=[GRAY, BLUE]), legend=alt.Legend(orient="top", title=None)),
                    tooltip=["코드:N", alt.Tooltip("고객 수:Q", format=","), alt.Tooltip("연체율:Q", format=".2%")])
                st.altair_chart(ch.properties(height=300), width="stretch")
            st.info("**판단** · 0 이하 코드(-2, -1, 0)는 공식 설명서에 뜻이 다 나와 있지 않고 연체율에도 순서가 없어, 모두 '연체 없음(0)'으로 합쳤습니다(그룹화). "
                    "1 이상은 연체 개월 수라 길수록 연체율이 차례로 커지므로 숫자 그대로 씁니다(순서형).")
            st.markdown("**② 그룹화 + 원-핫 인코딩: 순서 없는 범주형(성별·학력·결혼)**")
            st.write("이 변수들은 추천 변수에서 빠져 있습니다. '변수 선정' 탭에서 직접 넣으면, 숫자의 크기에 뜻이 없으므로 값마다 0/1 열로 펼쳐서 넣습니다. "
                     "학력과 결혼은 설명서에 없는 값을 먼저 '기타'로 묶어 범주를 5개 이하로 줄였습니다. 값 목록은 학습용에서만 정합니다.")
            enc_rows = []
            for f_ in core.NOMINAL:
                if f_ in F.columns:
                    lv = sorted(F[f_].dropna().unique().tolist())
                    names = [core.VALUE_NAMES[f_].get(int(v), str(v)) for v in lv]
                    enc_rows.append((core.kor(f_), ", ".join(f"{int(v)} = {n}" for v, n in zip(lv, names)), names[0], ", ".join(f"{core.kor(f_)}: {n}" for n in names[1:]),
                                     "넣음" if f_ in setup["features"] else "-"))
            if enc_rows:
                table(pd.DataFrame(enc_rows, columns=["변수", "값", "기준(열을 만들지 않는 값)", "만들어지는 0/1 열", "모형 입력"]))
            else:
                st.caption("이 파일에는 성별·학력·결혼 열이 없습니다.")
            st.markdown(f"**지금 모형에 들어가는 열 {len(P['columns']):,}개**")
            keywords([core.kor(c) for c in P["columns"]])

        with t_var:
            st.markdown("#### 변수 선정: 추천 14개에서 시작해 직접 넣고 뺄 수 있습니다")
            st.write("원본 23개와 파생 9개를 합친 후보 중에서, 분석 검증 노트북에서 근거를 확인해 고른 **추천 14개**가 미리 선택되어 있습니다. "
                     "바꾸면 전처리부터 모형 학습까지 같은 절차로 다시 계산합니다.")
            corr = F[cands].astype(float).corrwith(pd.Series(y.values, index=F.index))
            ev = pd.DataFrame({"변수": [core.kor(c) for c in cands], "구분": ["파생" if c in core.DERIVED else "원본" for c in cands],
                               "추천": ["추천" if c in core.FEATURES else "-" for c in cands], "지금 선택": ["넣음" if c in setup["features"] else "-" for c in cands],
                               "연체와의 상관계수": corr.to_numpy(), "근거": [REC_WHY[c] if c in core.FEATURES else exc_why(c) for c in cands]})

            def _rec_vars():
                st.session_state["var_pick"] = list(core.FEATURES)

            st.session_state.setdefault("var_pick", [c for c in setup["features"] if c in cands])
            with st.form("var_form"):
                pick = st.multiselect("모형에 넣을 변수", cands, format_func=lambda c: core.kor(c) + (" ★" if c in core.FEATURES else ""), key="var_pick",
                                      help="★는 추천 변수입니다. 지우거나 목록에서 골라 추가한 뒤 아래 버튼을 눌러야 반영됩니다.")
                f1, f2, _ = st.columns([1, 1.2, 2])
                apply_ = f1.form_submit_button("이 변수로 적용", type="primary", width="stretch")
                f2.form_submit_button("추천 14개로 되돌리기", on_click=_rec_vars, width="stretch")
            if apply_:
                if not pick:
                    st.error("변수를 1개 이상 선택해 주세요.")
                elif list(pick) != list(setup["features"]):
                    setup["features"] = list(pick)
                    st.session_state["trained_key"] = None
                    st.rerun()
            pending = list(st.session_state.get("var_pick", [])) != list(setup["features"])
            if pending:
                st.warning("선택을 바꿨지만 아직 적용하지 않았습니다. '이 변수로 적용'을 누르면 반영됩니다.")
            is_rec = set(setup["features"]) == set(core.FEATURES)
            vif = core.vif_table(core.design(F, P["features"], P["levels"]))
            k = st.columns(4)
            card(k[0], "지금 넣는 변수", f"{len(setup['features']):,}개", "추천 14개 그대로" if is_rec else "추천과 다르게 바꿈")
            card(k[1], "추천 중 뺀 변수", f"{len(set(core.FEATURES) - set(setup['features'])):,}개", "")
            card(k[2], "추천 밖에서 넣은 변수", f"{len(set(setup['features']) - set(core.FEATURES)):,}개", "")
            card(k[3], "겹침 정도(VIF 최댓값)", f"{vif.max():,.2f}", f"{core.kor(vif.idxmax())} · 10 이상이면 겹침")
            st.write("")
            demog = [c for c in setup["features"] if c in core.DEMOG]
            if demog:
                st.warning("**차별 소지 주의** · " + ", ".join(core.kor(c) for c in demog) + "을(를) 넣었습니다. 금융위원회 금융분야 AI 가이드라인은 특정 집단을 부당하게 차별하지 않는 공정성을 원칙으로 두고, "
                           "신용정보법 제36조의2는 고객이 자동화된 평가의 이유를 물을 수 있게 합니다. '성별 때문에 먼저 연락했다'는 설명은 받아들여지기 어렵습니다. 비교용으로만 써 주세요.")
            if vif.max() >= 10:
                st.warning(f"**겹치는 변수 주의** · {core.kor(vif.idxmax())}의 VIF가 {vif.max():,.2f}로 10 이상입니다. 같은 정보를 담은 변수가 함께 들어가 로지스틱 회귀의 계수(고객별 사유)를 해석하기 어려워집니다.")
            if not is_rec:
                st.info("추천과 다른 변수로 바꿨으므로 결과가 보고서의 숫자와 달라집니다. 4단계에서 다시 학습해 주세요.")
            st.markdown("**후보 변수와 근거**")
            table(ev, {"연체와의 상관계수": "{:.2f}"}, height=460)
            st.caption("고른 기준은 세 가지입니다. ① 금융권에서 실제로 보는 개념인가 ② 서로 겹치지 않는가 ③ 국내에 적용할 때 차별 소지가 없는가. "
                       "상관계수는 학습용에서만 계산했습니다. 데이터에 없어 쓰지 못한 변수(소득, 다른 금융사 대출, 신용점수)는 7단계 한계에 적었습니다.")

        with t_cost:
            st.markdown("#### 비용과 효과 가정")
            st.warning("아래 값은 공개 자료와 해외 연구를 참고한 **분석용 가정**입니다. 실제 도입 시에는 협력 금융사의 단가, 인력, 고객 반응 자료에 맞춰 조정해야 합니다. 값을 바꾸면 5~6단계 결과가 바로 다시 계산됩니다.")
            a, b, c = st.columns(3)
            with a:
                st.markdown("**1단계: 문자·앱 알림**")
                cfg["sms_krw"] = st.number_input("문자 1건 비용(원)", 0.0, 1000.0, float(cfg["sms_krw"]), 1.0, help="기업용 장문 문자 공개 요금표 최저 27.1~29.6원(삼성SDS, 2023.3.1 시행 약관). 비교값 25원, 40원")
                cfg["sms_eff_pct"] = st.number_input("문자로 연체를 막는 비율(%)", 0.0, 100.0, float(cfg["sms_eff_pct"]), 1.0, help="해외 실험에서 약 7~14%. 일반 문자는 효과가 없었다는 실험도 있어 0%도 확인해 보세요.")
            with b:
                st.markdown("**2단계: 담당자 개별 안내**")
                cfg["call_krw"] = st.number_input("개별 안내 1명 비용(원)", 0.0, 100000.0, float(cfg["call_krw"]), 100.0, help="5분 × 시간당 18,000원으로 가정. 다시 연락하는 경우를 고려하면 3,000원")
                cfg["call_mult"] = st.number_input("개별 안내 효과 (문자의 몇 배)", 1.0, 10.0, float(cfg["call_mult"]), 0.5, help="직접 비교한 실험은 없음. 간접 근거의 범위는 1~4배. 1배면 개별 안내를 할 이유가 없어집니다.")
                cfg["false_krw"] = st.number_input("정상 고객에게 안내했을 때 추가 손해(원)", 0.0, 100000.0, float(cfg["false_krw"]), 100.0, help="고객 불만 비용. 근거 자료가 없어 기본 0원")
            with c:
                st.markdown("**손실과 인력**")
                cfg["loss_pct"] = st.number_input("연체 시 손실률(청구액의 %)", 0.0, 100.0, float(cfg["loss_pct"]), 1.0, help="저축은행은 1개월 이상 연체 시 충당금 최저 적립률이 1%에서 10%로 올라 9%p가 추가 비용. 3개월 이상 20%, 바젤 기준 45%")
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
        st.write("")
        report_panel("prep", 3)


# ══════════════════════════════════════════════════════════════
# 4. 모형 학습·비교
# ══════════════════════════════════════════════════════════════
elif page == PAGES[3]:
    header("4단계", "모형 학습과 비교", "같은 분할, 같은 전처리에서 세 모형을 학습하고 비교합니다. 로지스틱 회귀가 기준 모형입니다. 모형별 탭에서는 설정과 cut-off를 직접 바꿔 볼 수 있습니다.", "선택은 검증용으로만")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        best = T["best"]
        t_final, t_lg, t_tree, t_mlp = st.tabs(["최종 비교", "로지스틱 회귀 직접 조정", "의사결정나무 직접 조정", "신경망 직접 조정"])

        with t_final:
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
                st.altair_chart(roc_chart({core.MODEL_NAMES[k_]: (T["y_te"], T["proba"][k_]["te"]) for k_ in ["logit", "tree", "mlp"]}, height=360), width="stretch")
                st.caption("왼쪽 위로 볼록할수록 좋은 모형입니다. 점선은 무작위로 고를 때입니다.")
            with b:
                st.markdown("#### 혼동행렬 (평가용, 최종 모형)")
                cut = st.slider("cut-off (이 확률 이상이면 연체로 예측)", 0.01, 0.90, 0.50, 0.01)
                m = core.metrics_at(T["y_te"], D["p_te"], cut)
                st.altair_chart(cm_chart(m, len(T["y_te"])), width="stretch")
                metric_row(m)
                st.caption("**FN**(연체할 고객을 놓침)이 가장 비싼 실수이고, **FP**(정상 고객에게 헛된 연락)는 싼 실수입니다. cut-off를 낮추면 FN이 줄고 FP가 늘어납니다.")

            st.divider()
            st.markdown("#### 무엇을 보고 판단하나요 (로지스틱 회귀 계수)")
            lg = best["logit"]["_est"]
            cf = pd.DataFrame({"변수": [core.kor(f) for f in T["columns"]], "계수": lg.coef_[0]})
            cf["방향"] = np.where(cf["계수"] >= 0, "연체 확률을 올림", "연체 확률을 내림")
            ch = alt.Chart(cf).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("변수:N", sort=alt.EncodingSortField("계수", order="descending"), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                x=alt.X("계수:Q", title="표준화 계수 (클수록 영향이 큼)"),
                color=alt.Color("방향:N", scale=alt.Scale(domain=["연체 확률을 올림", "연체 확률을 내림"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["변수:N", alt.Tooltip("계수:Q", format=".2f")]).properties(height=30 * len(cf))
            st.altair_chart(ch, width="stretch")
            st.caption("계수는 다른 변수가 같을 때의 영향입니다. 관련이 있다는 뜻이지 원인이라는 뜻은 아닙니다. 이 계수로 6단계 명단의 고객별 사유를 만듭니다.")

        # ── 모형별 직접 조정 탭: 설정과 cut-off를 바꿔 가며 검증용 성과를 바로 확인 ──
        def tune_tab(key: str):
            auto = best[key]
            name = core.MODEL_NAMES[key].split("(")[0]
            st.markdown(f"#### {name}: 설정과 cut-off를 바꾸면 성과가 어떻게 달라지나요")
            st.caption("**검증용 데이터**로만 계산합니다. 평가용은 최종 확인 전까지 열지 않습니다. 여기서 바꿔 본 설정은 연습용이며, 5~6단계에는 '최종 비교' 탭의 선택 결과가 쓰입니다.")
            left, right = st.columns([1, 2.6])
            with left:
                st.markdown("**설정**")
                if key == "logit":
                    grid_c = [0.001, 0.01, 0.1, 1, 10, 100]
                    c_ = st.select_slider("C (규제를 푸는 정도)", grid_c, value=auto["_params"]["C"], key="tu_C", help="작을수록 계수를 강하게 눌러 단순한 모형이 됩니다.")
                    params = {"C": c_}
                elif key == "tree":
                    d_ = st.slider("나무 깊이", 2, 12, int(auto["_params"]["깊이"]), 1, key="tu_depth", help="깊을수록 규칙이 세밀해지지만 과적합이 커집니다.")
                    l_ = st.select_slider("잎 최소 고객 수", [20, 50, 100, 200, 500], value=int(auto["_params"]["잎 최소 고객"]), key="tu_leaf", help="규칙 하나에 들어가야 하는 최소 고객 수. 클수록 단순합니다.")
                    params = {"깊이": d_, "잎 최소 고객": l_}
                else:
                    hs = {"8": (8,), "16": (16,), "32": (32,), "32 → 16": (32, 16), "64 → 32": (64, 32)}     # 은닉층의 뉴런 수(층이 2개면 화살표)
                    auto_h = next(k_ for k_, v_ in hs.items() if v_ == tuple(auto["_params"]["은닉층"]))
                    h_ = hs[st.select_slider("은닉층 크기", list(hs), value=auto_h, key="tu_hidden", help="숫자가 크고 층이 많을수록 복잡한 모형입니다.")]
                    a_ = st.select_slider("alpha (규제 강도)", [0.0001, 0.01, 1], value=auto["_params"]["alpha"], key="tu_alpha", help="클수록 단순한 모형이 됩니다.")
                    params = {"은닉층": h_, "alpha": a_}
                cut = st.slider("cut-off", 0.01, 0.90, 0.50, 0.01, key=f"tu_cut_{key}", help="이 확률 이상이면 연체로 예측합니다.")
                same = all(params[k_] == (tuple(v_) if isinstance(v_, (list, tuple)) else v_) for k_, v_ in auto["_params"].items())
                st.markdown(f"<div class='card'><div class='sub'>자동으로 고른 설정</div><div style='font-weight:600'>{auto['설정']}</div>"
                            f"<div class='sub'>{'지금 같은 설정입니다' if same else '지금은 다른 설정을 보고 있습니다'}</div></div>", unsafe_allow_html=True)
            with st.spinner("이 설정으로 학습하는 중입니다..."):
                r = custom_cached(st.session_state["train_bytes"], st.session_state["train_name"], st.session_state["target"], *setup_args(), key, tuple(sorted(params.items())))
            auc_tr, auc_va = roc_auc_score(T["y_tr"], r["p_tr"]), roc_auc_score(T["y_va"], r["p_va"])
            m = core.metrics_at(T["y_va"], r["p_va"], cut)
            with right:
                k = st.columns(4)
                card(k[0], "검증용 AUC", f"{auc_va:.4f}", f"자동 선택 설정 {auto['검증용 AUC']:.4f} 대비 {auc_va - auto['검증용 AUC']:+.4f}")
                card(k[1], "학습용 AUC", f"{auc_tr:.4f}", "학습에 쓴 데이터에서의 성능")
                card(k[2], "차이(학습 − 검증)", f"{auc_tr - auc_va:.4f}", "클수록 과적합")
                if key == "tree":
                    card(k[3], "규칙(잎) 수", f"{r['est'].get_n_leaves():,}개", "적을수록 읽기 쉬움")
                else:
                    card(k[3], "연체로 예측한 고객", f"{m['TP'] + m['FP']:,}명", f"검증용 {len(T['y_va']):,}명 중")
                st.write("")
                metric_row(m)
                g1, g2 = st.columns([1.15, 1])
                with g1:
                    curves = {"지금 설정": (T["y_va"], r["p_va"])}
                    if not same:
                        curves["자동으로 고른 설정"] = (T["y_va"], T["proba"][key]["va"])
                    st.altair_chart(roc_chart(curves, point=(1 - m["특이도"], m["민감도(재현율)"]), height=340, short=True), width="stretch")
                with g2:
                    st.altair_chart(cm_chart(m, len(T["y_va"]), 250, compact=True), width="stretch")
                    st.caption(f"cut-off {cut:.2f}에서 연체 고객 {m['TP'] + m['FN']:,}명 중 {m['TP']:,}명을 찾고 {m['FN']:,}명을 놓칩니다.")
            st.info("**읽는 법** · 검은 점이 지금 cut-off의 위치입니다. cut-off를 낮추면 점이 오른쪽 위로 움직여 연체 고객을 더 찾지만 헛된 연락도 늘어납니다. "
                    "AUC는 cut-off와 관계없이 곡선 전체로 계산하므로 cut-off를 바꿔도 변하지 않고, 설정을 바꿀 때만 달라집니다.")

        with t_lg:
            tune_tab("logit")
        with t_tree:
            tune_tab("tree")
        with t_mlp:
            tune_tab("mlp")
        st.write("")
        report_panel("model", 4)


elif page == PAGES[4]:
    header("5단계", "cut-off와 전략 비교", "정확도가 아니라 돈으로 기준을 정하고, 현재 방식과 예상 절감액을 비교합니다.", "비용으로 정하는 기준")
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
        st.write("")
        report_panel("strategy", 5)


# ══════════════════════════════════════════════════════════════
# 6. 이번 달 관리 명단
# ══════════════════════════════════════════════════════════════
elif page == PAGES[5]:
    header("6단계", "이번 달 관리 명단", "이번 달 고객 파일을 올리면 누구에게 문자를 보내고 누구에게 담당자가 개별 안내할지 정해 드립니다. 정답 열은 없어도 됩니다.", "명단 · 사유 · 기대 절감액")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        R = {**T, **D}
        a, b = st.columns([1.4, 1])
        with a:
            up = st.file_uploader("이번 달 고객 파일 (CSV 또는 엑셀)", type=["csv", "xlsx", "xls"], key="month_up")
            if up is not None and st.session_state.get("month_up_id") != up.file_id:   # 새로 올린 파일일 때만 반영
                st.session_state.update(month_K_saved=None, month_bytes=up.getvalue(), month_name=up.name, month_up_id=up.file_id)
        with b:
            st.write("파일이 없다면 예시로 확인할 수 있습니다.")
            if st.button("예시: 이번 달 고객 1,000명", width="stretch"):
                st.session_state.update(month_K_saved=None, month_bytes=sample_bytes("sample_this_month.csv"), month_name="예시: 이번 달 고객 1,000명")
            if st.button("예시: 분포가 달라진 가상 상황", width="stretch"):
                st.session_state.update(month_K_saved=None, month_bytes=sample_bytes("sample_this_month_shift.csv"), month_name="예시: 분포가 달라진 가상 상황")
        if st.session_state.get("month_bytes") is None:
            st.info("이번 달 고객 파일을 올리거나 예시를 선택해 주세요.")
            report_panel("month", 6)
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
        st.session_state["month_K_saved"] = int(K)          # 8단계 보고서가 같은 인원으로 계산하도록 남겨 둠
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
            "주요 사유": core.reasons(R, S), "_gain": gain})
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
            lack_view = lack[show_cols].apply(pd.to_numeric, errors="coerce").map(lambda v: "빈칸" if pd.isna(v) else f"{v:,.0f}")   # 비어 있는 칸을 '빈칸'으로 표시
            st.dataframe(lack_view, hide_index=True, width="stretch", height=220)
            st.download_button("정보 부족 고객 내려받기 (CSV)", lack.to_csv(index=False).encode("utf-8-sig"), "정보부족_고객.csv", "text/csv")

        st.divider()
        st.markdown("#### 분포 변화 점검")
        st.write("이번 달 고객의 분포가 학습 때와 얼마나 달라졌는지 PSI로 봅니다. 많이 달라졌다면 모형이 배운 것과 다른 고객이므로 다시 학습해야 합니다.")
        psi = core.psi_table(T["F_tr"], S, [f for f in T["features"] if f not in core.NOMINAL])   # 모형에 넣은 변수 중 숫자형만 점검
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
        st.write("")
        report_panel("month", 6)


# ══════════════════════════════════════════════════════════════
# 7. 가정·한계·출처
# ══════════════════════════════════════════════════════════════
elif page == PAGES[6]:
    header("7단계", "가정, 한계, 출처", "이 도구의 결과를 읽을 때 알아야 할 내용입니다.", "결과를 읽기 전에")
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
                 "- **공정성**: 추천 변수에서는 성별·결혼·학력·나이를 제외했습니다. 3단계에서 직접 넣어 볼 수는 있지만 비교용이며, 도입 전 집단별 결과 점검이 필요합니다.")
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
            "- 보고서 구성: [한국신용평가 평가보고서 예(2022.5.10)](https://files-scs.pstatic.net/2023/02/13/KuxhK4MCn6/_rs20220510-28.pdf), "
            "[한국기업평가 평가종류 및 Watch/Outlook](https://www.korearatings.com/cms/frCmnCon/index.do?MENU_ID=120), "
            "[한국기업평가 주요평가요소](https://www.korearatings.com/cms/frCmnCon/index.do?MENU_ID=250), "
            "[딜사이트 2024.5.13(한국기업평가 등급변동요인)](https://dealsite.co.kr/articles/122555), "
            "[아시아경제 2025.12.24(NICE신용평가 등급전망)](https://view.asiae.co.kr/article/2025122413435462395)\n"
            "- 개별 안내 효과: [Karlan 외 2013](https://www.povertyactionlab.org/sites/default/files/research-paper/316_74%20text%20messages%20Aug2013.pdf), [Cochrane 2013](https://pubmed.ncbi.nlm.nih.gov/24310741/), [Choi 외 2025](https://www.nber.org/system/files/working_papers/w33669/w33669.pdf)")
        st.caption("분석 과정과 판단 근거는 분석 검증 노트북(연체예방_분석검증.ipynb)에 단계별로 정리되어 있습니다.")
        st.caption("보고서 구성 자료는 8단계 분석 보고서의 순서를 정할 때만 참고했습니다. 평가보고서의 앞쪽 요약(평가 개요, 주요 지표, 평가 의견, 주요 등급논리)과 "
                   "등급전망·등급변동요인처럼 '결론이 달라지는 조건'을 미리 밝히는 방식을 따랐고, 문구와 디자인은 가져오지 않았습니다.")
        st.markdown("#### 자료 처리")
        st.write("- 올린 파일은 이 접속에서만 쓰고 저장하지 않습니다. 로그아웃하거나 창을 닫으면 사라집니다.\n"
                 "- 보고서의 해석 문장은 표의 숫자를 바탕으로 자동으로 작성합니다. 문장을 다듬는 과정에서 **표에 있는 집계 숫자와 설정만** 외부 글쓰기 서비스로 전달되며, "
                 "고객 한 명 한 명의 정보와 명단은 전달하지 않습니다.\n"
                 "- 자동으로 작성한 문장은 보고서에 있는 숫자만 쓰는지, 과장하거나 단정하는 표현이 없는지 검사한 뒤에 싣습니다. 그래도 최종 판단은 표의 숫자를 기준으로 해 주세요.")


# ══════════════════════════════════════════════════════════════
# 8. 분석 보고서: 1~7단계 결과를 보고서(HTML·PDF)와 표 전체(엑셀)로 묶어 내려받음
# ══════════════════════════════════════════════════════════════
elif page == PAGES[7]:
    header("8단계", "분석 보고서", "마지막 단계입니다. 1~7단계에서 확인한 결과를 한 장의 보고서로 묶어 파일로 내려받습니다. 표마다 쉬운 해석 문장이 붙고, 단계별 표 전체를 엑셀 파일로도 받을 수 있습니다.", "한 파일로 정리")
    T = get_model()
    if T:
        C = cost_dict()
        D = core.decide(T, C, cfg["cap_pct"] / 100)
        has_month = st.session_state.get("month_bytes") is not None
        left, right = st.columns([1, 1.35])
        with left:
            st.markdown("#### 보고서 설정")
            author = st.text_input("작성자·기관 이름 (선택)", key="rep_author", max_chars=40, help="보고서 머리띠에 들어갑니다. 비워 두어도 됩니다.")
            inc_month = st.checkbox("이번 달 관리 명단 요약 넣기", value=has_month, disabled=not has_month,
                                    help="6단계에서 이번 달 고객 파일을 올리면 켤 수 있습니다. 연락 대상 인원, 기대 절감액, 개별 안내 상위 10명이 들어갑니다.")
            if not has_month:
                st.caption(f"이번 달 파일이 아직 없습니다. **{PAGES[5]}**에서 파일을 올리면 명단 요약도 보고서에 들어갑니다.")
            appendix = st.checkbox("부록에 단계별 표 전체 넣기", value=True, key="rep_appendix",
                                   help="본문에 싣지 않은 표(변수 목록, 모형별 성과, 혼동행렬, cut-off별 비교, 개별 안내 대상 전체 등)를 보고서 끝에 붙입니다. 끄면 보고서가 짧아집니다.")
            st.caption("올린 고객 파일의 내용은 보고서와 엑셀 파일을 만드는 데만 쓰고 저장하지 않습니다.")
        with right:
            st.markdown("#### 보고서에 들어가는 내용")
            pick = report_picks()
            steps_ = [("01 데이터 현황", "data", "1단계"), ("02 데이터 탐색", "explore", "2단계"), ("03 전처리·변수·가정", "prep", "3단계"),
                      ("04 모형 학습과 비교", "model", "4단계"), ("05 cut-off와 전략 비교", "strategy", "5단계"), ("06 이번 달 관리 명단", "month", "6단계")]

            def _sec_txt(sid):
                on = [nm for k, nm, d in rpt.ITEMS[sid] if pick.get(k, d)]
                add = sum(1 for k, _, d in rpt.ITEMS[sid] if not d and pick.get(k, d))
                return (", ".join(on) if on else "선택한 항목 없음 (해석만 들어감)"), f"{len(on)}개" + (f" (추가 {add})" if add else "")

            table(pd.DataFrame(
                [("머리띠·핵심 지표", "최종 모형, 예상 절감액, 연락 대상, cut-off", "전체", "고정"),
                 ("분석 개요", "제안 방식과 현재 방식을 한 표로 비교", "5단계", "고정"),
                 ("주요 지표", "최종 모형의 학습용·검증용·평가용 성과를 나란히", "4단계", "고정"),
                 ("분석 의견", "결론 한 문장과 요약. 세 모형의 성과를 짧게 비교한 뒤 최종 모형과 선택 이유를 말함", "전체", "고정"),
                 ("주요 판단 근거", "결론을 뒷받침하는 근거 4가지. 소제목이 곧 결론", "2~5단계", "고정"),
                 ("결론이 달라지는 조건", "가정이 달라질 때의 예상 절감액과 판정, 다시 점검할 조건", "5~6단계", "고정")]
                + [(nm, _sec_txt(sid)[0], st_, _sec_txt(sid)[1]) for nm, sid, st_ in steps_]
                + [("할 일·유의사항·용어 정의", "담당자가 할 일 3가지, 결과의 한계, 지표와 용어의 뜻", "7단계", "고정"),
                   ("부록: 전체 표", "변수 목록, 세트별 혼동행렬, 계수 전체, cut-off 0.01~0.90 비교, 개별 안내 대상 전체", "1~6단계", "왼쪽에서 선택"),
                   ("엑셀 파일", "단계별 표 전체를 시트별로. 이번 달 명단은 전체 고객", "1~6단계", "고정")],
                columns=["구성", "내용", "단계", "선택"]), height=420)
            with st.expander("01~06 단계에 지금 들어가는 항목 전체 보기"):
                for nm, sid, st_ in steps_:
                    st.markdown(f"**{nm}** ({_sec_txt(sid)[1]}) · {_sec_txt(sid)[0]}")
            st.caption("01~06 단계마다 체크한 표와 그래프가 들어가고, 끝에 '읽는 법'과 '해석'이 나란히 붙습니다. 내용은 모두 올린 데이터로 계산한 결과입니다. "
                       "넣을 항목은 각 단계 화면 아래의 **보고서에 넣을 내용**이나 바로 아래에서 고를 수 있습니다.")
            st.caption("지금 화면의 설정(분할 비율, 변수, 비용·효과 가정, 금액 단위)이 그대로 반영됩니다. 설정을 바꾸면 보고서를 다시 만들어 주세요.")
            st.caption(f"보고서의 순서는 신용 분야에서 익숙한 국내 신용평가사 평가보고서의 구성(평가 개요, 주요 지표, 평가 의견, 주요 등급논리, 등급변동요인, 유의사항, 등급 정의)을 참고했습니다. "
                       f"순서만 참고했으며 이 보고서는 신용등급이나 신용평가 의견이 아닙니다. 참고한 자료는 **{PAGES[6]}** 의 출처에 있습니다.")

        with st.expander("보고서에 넣을 내용 한 번에 고르기 (1~6단계)"):
            st.caption("각 단계 화면 아래의 체크 표시와 같은 내용입니다. 기본 보고서에 들어가는 항목은 처음부터 체크되어 있습니다. 여기서 바꾸면 단계 화면에도 똑같이 반영됩니다.")
            for i_, sid_ in enumerate(rpt.SECTION_IDS):
                report_panel(sid_, i_ + 1, where="all")
        if st.button("보고서 만들기", type="primary"):
            with st.spinner("단계별 결과와 표를 모으고 해석 문장을 작성하는 중입니다. 길면 1분쯤 걸립니다..."):
                st.session_state["report"] = make_report(T, D, C, inc_month, author, appendix)
        rep_key = report_key(inc_month, author, appendix)
        rep = st.session_state.get("report")
        if rep:
            st.divider()
            show_report(rep, rep_key, "p8")
