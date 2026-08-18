# FDShield ML

금융 거래 데이터를 받아 전처리하고, XGBoost 이진 분류 모델로 사기(이상 거래) 확률을 추론하는 FastAPI 서버입니다. 각 예측 시 피처별 SHAP 기여도 분석과 공통 응답 규격을 제공합니다.

---

## 📌 주요 기능 및 파이프라인

### 1. 예측 파이프라인 (`POST /ml/predict`)
```text
POST /ml/predict
  → [DTO 검증] PredictInputDTO 유효성 검사
  → [전처리] Preprocessor.predict_preprocess()
      - 시간·금액 파생 피처 생성
      - 식별자 및 원본 일시 컬럼 제외
      - 범주형 피처 원-핫 인코딩 & MODEL_FEATURES(79개) 정렬
  → [추론 & SHAP] binary_classifier.predict()
      - XGBoost 사기 확률(predict_proba) 및 클래스(0/1) 예측
      - TreeExplainer 기반 SHAP Value 계산
  → [후처리] predict_postprocessor.shap_decode()
      - 원-핫 인코딩된 피처의 SHAP 값을 원본 컬럼 단위로 디코딩/합산
  → [공통 응답] ApiResponse 포맷으로 JSON 반환
```

### 2. 학습 파이프라인 (`POST /ml/train`)
- 저장소 내 학습 데이터를 로드하여 전처리 및 XGBoost 모델 재학습 수행
- 학습 메트릭(`app/models/metrics/`) 및 모델 가중치 파일 갱신

---

## 📂 프로젝트 구조

```text
.
├── main.py                         # FastAPI 앱 초기화, Lifespan(모델/SHAP 로딩), 예외 핸들러 등록
├── pyproject.toml                  # 프로젝트 의존성 관리 설정 (uv 지원)
├── sample_predict_request.json     # 단건 예측 테스트용 샘플 데이터
├── send_test_transactions.py       # 예측 API 부하/연속 거래 시뮬레이션 전송기
├── app
│   ├── api
│   │   └── ml_input.py             # FastAPI 라우터 (/ml/predict, /ml/train)
│   ├── config
│   │   └── preprocess_config.py    # 전처리 설정 및 모델 입력 피처 순서 (MODEL_FEATURES)
│   ├── core
│   │   ├── common_response.py      # ApiResponse, ApiError 공통 응답 규격
│   │   └── exception_handlers.py   # 전역 예외 처리기 (Validation, 500 등)
│   ├── dto
│   │   ├── PredictInputDTO.py      # 거래 요청 DTO (Pydantic)
│   │   └── PredictResultDTO.py     # 예측 결과 DTO
│   ├── models                      # XGBoost 모델 파일 및 학습 메트릭 기록
│   └── service
│       ├── preprocessor.py         # 데이터 전처리 및 파생 변수 생성
│       ├── predict
│       │   ├── binary_classifier.py    # XGBoost 추론 및 SHAP 계산
│       │   ├── predict_postprocessor.py # SHAP 디코딩 후처리
│       │   └── predict_service.py      # 추론 전체 플로우 오케스트레이션
│       └── train
│           ├── model_training.py       # 모델 학습 및 평가 로직
│           └── train_service.py        # 학습 플로우 서비스
```

---

## 🛠️ 개발 환경 설정 및 설치

Python **3.13+** 환경을 권장하며, 패키지 매니저로 `uv` 또는 `pip`를 지원합니다.

### 1. 패키지 설치 (`uv` 권장)

```bash
# uv를 사용하는 경우 (자동 가상환경 생성 및 의존성 동기화)
uv sync

# 또는 pip / venv를 사용하는 경우
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

> [!NOTE]
> macOS 환경에서 XGBoost 구동 시 OpenMP 라이브러리가 필요할 수 있습니다:
> ```bash
> brew install libomp
> ```

---

## 🚀 서버 실행

### 1. 로컬 개발 서버 실행
```bash
uv run uvicorn main:app --reload
# 또는 venv 활성화 상태에서:
# uvicorn main:app --reload
```

* **API Base URL**: `http://127.0.0.1:8000`
* **Swagger 문서**: `http://127.0.0.1:8000/docs`

### 2. 운영 멀티 워커 실행
```bash
uv run uvicorn main:app --workers 4 --host 0.0.0.0 --port 8000
```

---

## 📡 API 명세

### 1. 사기 거래 예측 (`POST /ml/predict`)

#### 요청 예시 (`sample_predict_request.json`)
```bash
curl -X POST http://127.0.0.1:8000/ml/predict \
  -H "Content-Type: application/json" \
  -d @sample_predict_request.json
```

#### 정상 응답 (`200 OK`)
```json
{
  "success": true,
  "data": {
    "predict_result": 1,
    "predict_proba": 0.9832,
    "shap_values": {
      "transaction_amount": 0.686,
      "distance": 0.143,
      "time_difference": -0.052,
      "operating_system": 0.12
    }
  },
  "error": null
}
```

* `predict_result`: `0` (정상 거래), `1` (이상/사기 의심 거래)
* `predict_proba`: 사기 확률 ($0.0 \sim 1.0$)
* `shap_values`: 각 피처가 이상치 판단에 미친 영향도 (양수: 사기 확률 증가, 음수: 정상 확률 증가)

#### 에러 응답 예시 (`422 Validation Error` / `500 Internal Server Error`)
```json
{
  "success": false,
  "data": null,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "요청 값이 올바르지 않습니다.",
    "details": [
      {
        "type": "missing",
        "loc": ["body", "amt"],
        "msg": "Field required"
      }
    ]
  }
}
```

---

## 🧪 테스트 및 시뮬레이션

제공된 시뮬레이터(`send_test_transactions.py`)로 예측 API에 연속 거래를 전송할 수 있습니다.

```bash
# 기본 30건 전송 (초당 10건, 10건마다 사기 시나리오 삽입)
uv run python send_test_transactions.py

# 옵션 지정 전송
uv run python send_test_transactions.py --count 100 --rps 20 --url http://127.0.0.1:8000/ml/predict
```
