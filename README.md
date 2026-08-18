# FDShield ML

금융 거래 DTO를 받아 전처리하고, XGBoost 이진 분류 모델로 사기 확률을 추론하는 FastAPI 서버입니다. 각 예측에는 피처별 SHAP 값도 함께 반환합니다.

## 처리 흐름

```text
POST /ml/predict
  → PredictInputDTO 검증
  → 시간·금액 파생 피처 생성
  → 식별자와 원본 시간·금액 컬럼 제거
  → 범주형 피처 원-핫 인코딩
  → 모델 학습 피처 79개와 이름·순서 일치
  → XGBoost 사기 확률 추론
  → SHAP 계산
  → JSON 응답
```

모델과 SHAP explainer는 FastAPI `lifespan`에서 서버 시작 시 한 번 생성되고, `app.state`를 통해 모든 요청에서 재사용됩니다.

## 프로젝트 구조

```text
.
├── main.py                         # FastAPI 앱, 모델 및 SHAP explainer 로딩
├── app
│   ├── api/ml_input.py             # POST /ml/predict 컨트롤러
│   ├── config/preprocess_config.py # 전처리 컬럼 및 모델 피처 순서
│   ├── dto/PredictInputDTO.py      # 요청 DTO
│   ├── dto/PredictResultDTO.py     # 응답 DTO
│   ├── models/fraud_xgb_model.json # XGBoost 모델
│   └── service
│       ├── preprocessor.py         # 파생 피처 및 원-핫 인코딩
│       ├── binary_classificator.py # 확률 추론 및 SHAP 계산
│       └── prediction_service.py   # 전체 추론 흐름 조립
├── sample_predict_request.json     # 단건 테스트 요청
└── send_test_transactions.py       # 예측 API 테스트 거래 전송기
```

## 실행 환경 준비

Python 3.13 이상을 사용합니다.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install fastapi uvicorn sqlmodel pandas xgboost shap
```

현재 `pyproject.toml`의 `dependencies`는 비어 있으므로 필요한 패키지를 위 명령으로 직접 설치해야 합니다.

macOS에서는 XGBoost가 사용하는 OpenMP 런타임도 필요합니다.

```bash
brew install libomp
```

설치 확인:

```bash
venv/bin/python -c "import xgboost; print(xgboost.__version__)"
```

## 개발 서버 실행

프로젝트 루트에서 실행합니다. 모델 경로가 프로젝트 루트 기준 상대 경로이기 때문입니다.

```bash
venv/bin/uvicorn main:app --reload
```

`main:app`은 `main.py` 모듈 안의 `app = FastAPI(...)` 객체를 뜻합니다.

서버 주소:

```text
http://127.0.0.1:8000
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

정상 시작 로그는 다음과 같습니다.

```text
INFO: Waiting for application startup.
INFO: Application startup complete.
```

## 단건 예측 요청

준비된 샘플 JSON을 전송합니다.

```bash
curl -X POST http://127.0.0.1:8000/ml/predict \
  -H "Content-Type: application/json" \
  --data-binary @sample_predict_request.json
```

`datetime` 필드는 ISO 8601 문자열을 사용하고, `time_difference`는 초 단위 숫자로 보낼 수 있습니다.

```json
{
  "transaction_datetime": "2026-08-10T03:12:40+09:00",
  "time_difference": 135
}
```

Pydantic은 위의 `135`를 `timedelta(seconds=135)`로 변환합니다.

## 예측 응답

응답 형태:

```json
{
  "transaction_id": 1000001,
  "predict_result": 1,
  "predict_proba": 0.983,
  "shap_values": {
    "transaction_amount": 0.686,
    "distance_per_minute": 0.143
  }
}
```

- `transaction_id`: 요청에 포함된 거래 식별자입니다. 모델 입력에서는 제외하고 응답을 만들 때 다시 붙입니다.
- `predict_result`: 모델 분류 결과입니다. `0`은 정상, `1`은 사기 의심입니다.
- `predict_proba`: `model.classes_ == [0, 1]`일 때 클래스 `1`의 예측 확률입니다. 학습 라벨에서 `1`이 사기를 뜻해야 사기 확률로 해석할 수 있습니다.
- `shap_values`: 원-핫 인코딩된 모델 피처의 SHAP 값을 원본 피처명 기준으로 합산한 객체입니다.

운영 임계값은 별도 검증 데이터로 점검해야 합니다.

## SHAP 반환 처리

거래 한 건을 전처리하면 입력과 SHAP 결과 형태는 다음과 같습니다.

```text
입력 DataFrame:       (1, 79)
SHAP NumPy 배열:     (1, 79)
shap_values[0]:      (79,)
shap_values[0].tolist(): Python list 79개
```

현재 코드는 다음과 같이 첫 번째 거래의 SHAP 배열을 JSON 직렬화가 가능한 파이썬 리스트로 변환합니다.

```python
shap_values = explainer.shap_values(data)[0].tolist()
```

`.tolist()`가 직접 JSON을 만드는 것은 아닙니다. NumPy 배열을 파이썬 리스트로 바꾼 뒤, 후처리에서 원본 피처명 기준의 객체로 조립해 FastAPI가 JSON으로 직렬화합니다.

## 연속 전송 테스트

서버를 실행한 상태에서 다음 명령을 사용합니다.

```bash
venv/bin/python send_test_transactions.py
```

기본값은 30건을 초당 10건으로 보내며, 10번째 거래마다 사기 의심 패턴을 하나씩 섞습니다. 건수와 속도는 실행 시 변경합니다.

```bash
venv/bin/python send_test_transactions.py --count 100 --rps 10
venv/bin/python send_test_transactions.py --fraud-every 0  # 정상 패턴만 전송
venv/bin/python send_test_transactions.py --url http://localhost:8000/ml/predict
```

출력 예시:

```text
[001/30] scenario=normal | transaction_id=4000001 | result=normal | predict_proba=0.005100
[010/30] scenario=impossible_travel | transaction_id=4000010 | result=fraud | predict_proba=0.983200
```

이 전송기는 요청 완료 순서대로 결과를 출력합니다. 높은 동시성이나 실제 부하 한계 측정에는 별도 부하 테스트 도구를 사용하세요.

## 운영 worker

개발용 `--reload`를 제거하고 여러 worker 프로세스로 실행할 수 있습니다.

```bash
venv/bin/uvicorn main:app --workers 4
```

- 각 worker는 모델과 SHAP explainer를 따로 로드합니다.
- worker들은 여러 CPU 코어에서 병렬로 요청을 처리합니다.
- `--reload`와 `--workers`는 동시에 사용할 수 없습니다.
- 현재 컨트롤러는 일반 `def`이므로 각 FastAPI worker 내부에서도 스레드 풀을 사용합니다.

현재 개발 머신에서 모델 로딩과 HTTP 처리를 제외하고 거래 한 건씩 300회 반복 측정한 참고값은 다음과 같습니다.

```text
전처리          약 1.79 ms/건
predict_proba   약 2.54 ms/건
SHAP            약 4.32 ms/건
전체            약 9.10 ms/건
단일 직렬 처리  약 110건/초
```

실제 처리량은 CPU, 동시 요청 수, worker 수, JSON 변환 및 네트워크 비용에 따라 달라지므로 운영 환경에서 별도 부하 테스트가 필요합니다.

## 전처리 내용

시간 데이터에서는 다음 피처를 만듭니다.

```text
transaction_hour
transaction_day
transaction_day_of_week
transaction_is_dawn
transaction_is_weekend
days_since_registration
days_since_account_creation
days_since_last_atm
days_since_last_bank_branch
days_since_transaction_resumed
seconds_since_last_transaction
```

금액 데이터에서는 원래 거래액을 유지하면서 잔고·한도·최근 통계 대비 비율을 만듭니다.

```text
transaction_amount
amount_to_balance_ratio
amount_to_daily_limit_ratio
amount_to_one_month_max_ratio
amount_to_one_month_std_dev_ratio
amount_to_dawn_one_month_max_ratio
amount_to_dawn_one_month_std_dev_ratio
```

범주형 피처는 `pd.get_dummies()`로 원-핫 인코딩한 뒤 `MODEL_FEATURES`로 재정렬합니다. 한 요청에 존재하지 않는 범주 피처는 `0`으로 채워집니다.

## 현재 주의사항

### 숫자형 결측치

현재 파생 피처에서 계산할 수 없는 숫자 값을 `None`으로 반환합니다. 한 건짜리 DataFrame에서 해당 열이 전부 `None`이면 Pandas가 열 타입을 `object`로 만들 수 있고, XGBoost가 입력을 거부합니다.

XGBoost는 숫자형 `NaN`을 결측치로 처리할 수 있으므로 모델 입력을 만들 때 전체 피처를 숫자형으로 확정해야 합니다.

```python
encoded_df = encoded_df.reindex(
    columns=MODEL_FEATURES,
    fill_value=0,
).astype(float)
```

이 처리가 아직 `preprocessor.py`에 반영되지 않았으므로 낮 거래나 선택 날짜가 `null`인 요청을 테스트할 때 주의해야 합니다.

### 모델과 피처 일치

추론 시 다음 항목이 학습 때와 완전히 같아야 합니다.

- 피처 이름
- 피처 순서
- 원-핫 인코딩 범주 이름
- 파생 피처 계산 방식
- 결측치 처리 방식

현재 모델 입력 순서는 `app/config/preprocess_config.py`의 `MODEL_FEATURES`가 기준입니다.

### 확률 해석

현재 모델은 불균형 학습 가중치인 `scale_pos_weight`를 사용했습니다. 따라서 높은 `predict_proba`를 그대로 현실의 정확한 사기 발생 확률이라고 단정하지 않습니다.

실제 확률처럼 사용하려면 운영 분포와 비슷한 별도 라벨 데이터로 다음 과정을 거칩니다.

```text
XGBoost 학습
→ 별도 calibration 데이터로 확률 보정
→ 별도 validation 데이터로 임계값 선택
→ 손대지 않은 test 데이터로 최종 평가
```
