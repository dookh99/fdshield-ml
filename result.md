# 연속 추론 테스트 시나리오

`send_test_transactions.py`는 20초 동안 초당 10건, 총 200건을 전송한다.

```text
정상 패턴 입력: 180건 (90%)
사기 패턴 입력:  20건 (10%)
사기 유형:     10종, 유형별 2건
사기 삽입 위치: 매 10번째 요청
```

입력의 `fraud_pattern` 표시는 어떤 사기 징후를 넣었는지 구분하기 위한 테스트 메타데이터다. 최종 사기 여부는 모델의 `predict()` 결과인 응답의 `predict_result`(0: 정상, 1: 사기)를 그대로 사용한다. 모델이 실제로 사기로 판정한 요청에만 응답의 전체 `shap_values`를 추가로 출력한다.

## 사기 유형

| 유형 | 의도 | 사기처럼 만든 지표 |
|---|---|---|
| `impossible_travel` | 짧은 시간에 현실적으로 불가능한 거리 이동 | `distance=520.4`, `time_difference=180초`, 파생 `distance_per_minute` 급증 |
| `large_amount_anomaly` | 평소 거래 규모보다 매우 큰 거래 | `transaction_amount=4,800,000`, 잔고·최근 최대·표준편차 대비 금액 비율 급증 |
| `dawn_amount_anomaly` | 새벽 시간대의 이례적인 고액 거래 | `transaction_datetime=03:10`, `transaction_amount=1,500,000`, 새벽 최대·표준편차 대비 비율 급증 |
| `compromised_device` | 탈옥·악성 행동이 탐지된 단말 | `customer_rooting_jailbreak_indicator=true`, 악성 단말 행동 플래그 1·2·3 활성화 |
| `authentication_takeover` | 인증정보가 여러 번 바뀐 뒤 우회 접속 | 인증 변경 플래그 1~4, `VPN`, `roaming` 활성화 |
| `connection_failure_terminal` | 반복 접속 실패 후 평소 쓰지 않던 단말에서 거래 | 연결 실패 9회, `unused_terminal_status=true`, 악성 행동 플래그 5 활성화 |
| `dormant_account_reactivation` | 휴면계좌가 재개된 직후 고액 거래 | `unused_account_status=true`, 거래 5분 전 재개, `transaction_amount=2,100,000` |
| `suspicious_recipient` | 거래 이력이 없는 정지 수취계좌로 송금 | 수취계좌 정지, 타인 계좌, 해당 계좌 거래 횟수·이력 0 |
| `limit_manipulation` | 한도 조회·증액·초과가 함께 발생한 고액 ATM 거래 | ATM 한도 조회·증액, 한도 초과 해제 지표, 일일한도 초과, `transaction_amount=3,500,000` |
| `vulnerable_ios_first_use` | 취약 고객의 첫 iOS 거래와 우회 접속 | `customer_birth_date=1948-01-01`, 첫 iOS 사용, `VPN`, 타인 계좌 활성화 |

## 실행

FastAPI 서버를 먼저 실행한 뒤 프로젝트 루트에서 실행한다.

```bash
venv/bin/python send_test_transactions.py
```

`sample_predict_request.json`은 모든 사기 플래그가 꺼진 정상 기준 거래로 사용된다. 전송 스크립트는 이 데이터를 복제해 정상 변형 또는 위 사기 유형을 덮어쓴다.
