# 연체 예방 우선관리

대출을 내준 뒤, 이번 달 누구에게 먼저 연락할지 돈 기준으로 정해 주는 사후관리 웹앱입니다.

- 접속 비밀번호: `kmis`
- 실행: `pip install -r requirements.txt` 후 `streamlit run app.py`
- 파이썬 3.11 이상 (3.13에서 확인)

## 파일
| 파일 | 내용 |
|---|---|
| `app.py` | 화면 (7개 단계) |
| `core.py` | 분석 엔진: 분할, 전처리, 모형 학습, 비용 계산, 명단 |
| `sample_credit.csv` | 예시 데이터 30,000명 (UCI Default of Credit Card Clients) |
| `sample_credit_12000.csv` | 다른 결과 확인용 12,000명 |
| `sample_this_month.csv` | 이번 달 고객 예시 1,000명 (정답 없음, 일부 빈칸) |
| `sample_this_month_shift.csv` | 분포가 달라진 가상 상황 1,000명 |

## 화면 구성
1. 데이터 올리기 2. 데이터 탐색 3. 전처리·가정 설정 4. 모형 학습·비교 5. cut-off·전략 비교 6. 이번 달 관리 명단 7. 가정·한계·출처
