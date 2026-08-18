"""현재 ML 예측 API에 테스트 거래를 전송하는 CLI.

예시:
    venv/bin/python send_test_transactions.py
    venv/bin/python send_test_transactions.py --count 100 --rps 10
    venv/bin/python send_test_transactions.py --url http://localhost:8000/ml/predict
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_URL = "http://127.0.0.1:8000/ml/predict"
DEFAULT_SAMPLE_PATH = Path(__file__).with_name("sample_predict_request.json")
KST = timezone(timedelta(hours=9))


# DTO의 enum 제약이 생겨도 정상 데이터가 유효하도록 현재 전처리 설정의 범주값만 사용한다.
NORMAL_VALUES = {
    "customer_gender": ("male", "female"),
    "customer_loan_type": ("a", "b", "c", "d", "e"),
    "account_account_type": ("a", "b", "c", "d"),
    "channel": ("mobile", "internet", "atm", "others"),
    "operating_system": ("android", "ios", "windows", "macos", "linux", "others"),
    "type_general_automatic": ("general", "automatic"),
    "access_medium": ("a", "b", "c", "d", "e", "f", "g", "h"),
}

FRAUD_SCENARIOS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("impossible_travel", {"distance": 520.4, "time_difference": 180}),
    (
        "large_amount_anomaly",
        {
            "transaction_amount": 4_800_000,
            "account_initial_balance": 5_000_000,
            "account_balance": 5_000_000,
            "account_one_month_max_amount": 600_000,
            "account_one_month_std_dev": 110_000.0,
        },
    ),
    (
        "dawn_amount_anomaly",
        {
            "transaction_amount": 1_500_000,
            "account_dawn_one_month_max_amount": 120_000,
            "account_dawn_one_month_std_dev": 30_000,
        },
    ),
    (
        "compromised_device",
        {
            "customer_rooting_jailbreak_indicator": True,
            "customer_flag_terminal_malicious_behavior_1": True,
            "customer_flag_terminal_malicious_behavior_2": True,
            "customer_flag_terminal_malicious_behavior_3": True,
        },
    ),
    (
        "authentication_takeover",
        {
            "customer_flag_change_of_authentication_1": True,
            "customer_flag_change_of_authentication_2": True,
            "customer_vpn_indicator": True,
            "customer_mobile_roaming_indicator": True,
        },
    ),
    (
        "suspicious_recipient",
        {
            "recipient_account_suspend_status": True,
            "another_person_account": True,
            "number_of_transaction_with_the_account": 0,
            "transaction_history_with_the_account": 0,
        },
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ML 예측 API 테스트 거래 전송기")
    parser.add_argument(
        "--url",
        default=os.getenv("PREDICT_API_URL", DEFAULT_URL),
        help=f"예측 API URL (기본값: {DEFAULT_URL})",
    )
    parser.add_argument("--count", type=int, default=30, help="총 전송 건수 (기본값: 30)")
    parser.add_argument("--rps", type=float, default=10.0, help="초당 전송 건수 (기본값: 10)")
    parser.add_argument(
        "--fraud-every",
        type=int,
        default=10,
        help="N건마다 사기 패턴 삽입. 0이면 삽입하지 않음 (기본값: 10)",
    )
    parser.add_argument("--timeout", type=float, default=10.0, help="요청 제한 시간(초) (기본값: 10)")
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
        help="DTO 전체 필드가 들어 있는 기준 JSON 파일",
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count는 1 이상이어야 합니다.")
    if args.rps <= 0:
        parser.error("--rps는 0보다 커야 합니다.")
    if args.fraud_every < 0:
        parser.error("--fraud-every는 0 이상이어야 합니다.")
    if args.timeout <= 0:
        parser.error("--timeout은 0보다 커야 합니다.")
    return args


def load_base_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(f"샘플 파일을 찾을 수 없습니다: {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"샘플 JSON 형식이 올바르지 않습니다: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit("샘플 JSON은 객체여야 합니다.")
    return payload


def apply_normal_variation(payload: dict[str, Any], index: int, started_at: datetime) -> None:
    transaction_time = started_at + timedelta(seconds=index * 6)
    payload.update(
        {
            "transaction_datetime": transaction_time.isoformat(),
            "transaction_amount": 20_000 + (index % 9) * 15_000,
            "distance": round(0.2 + (index % 12) * 0.25, 2),
            "time_difference": 900 + (index % 8) * 600,
            "number_of_transaction_with_the_account": 15 + (index % 30),
            "transaction_history_with_the_account": 15 + (index % 30),
        }
    )
    for field, values in NORMAL_VALUES.items():
        payload[field] = values[index % len(values)]


def build_transactions(
    base_payload: dict[str, Any], count: int, fraud_every: int
) -> list[tuple[str, dict[str, Any]]]:
    """각 요청의 식별자와 시간값을 고유하게 만들어 DTO에 맞는 payload를 생성한다."""
    started_at = datetime.now(KST).replace(microsecond=0)
    transactions: list[tuple[str, dict[str, Any]]] = []
    fraud_index = 0

    for index in range(count):
        payload = copy.deepcopy(base_payload)
        apply_normal_variation(payload, index, started_at)
        payload["transaction_id"] = 4_000_001 + index
        payload["account_account_number"] = 123_456_789_401 + index
        payload["recipient_account_number"] = str(987_654_321_401 + index)

        scenario_name = "normal"
        if fraud_every and (index + 1) % fraud_every == 0:
            scenario_name, updates = FRAUD_SCENARIOS[fraud_index % len(FRAUD_SCENARIOS)]
            payload.update(updates)
            if scenario_name == "dawn_amount_anomaly":
                payload["transaction_datetime"] = transaction_time = (
                    started_at + timedelta(days=index % 7, hours=-11)
                ).replace(hour=3, minute=10).isoformat()
                payload["transaction_resumed_date"] = (
                    datetime.fromisoformat(transaction_time) - timedelta(minutes=5)
                ).isoformat()
            fraud_index += 1
        transactions.append((scenario_name, payload))
    return transactions


def send_transaction(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            try:
                return response.status, json.loads(body)
            except json.JSONDecodeError:
                return 0, {"detail": f"JSON이 아닌 응답을 받았습니다: {body}"}
    except HTTPError as error:
        return error.code, decode_error_body(error.read())
    except (URLError, TimeoutError) as error:
        return 0, {"detail": str(getattr(error, "reason", error))}


def decode_error_body(body: bytes) -> dict[str, Any]:
    text = body.decode("utf-8", errors="replace")
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return {"detail": text}
    return decoded if isinstance(decoded, dict) else {"detail": decoded}


def main() -> int:
    args = parse_args()
    transactions = build_transactions(load_base_payload(args.sample), args.count, args.fraud_every)
    started_at = time.monotonic()
    successful = failed = predicted_fraud = 0
    interval = 1 / args.rps

    print(f"start | url={args.url} | total={args.count} | rps={args.rps:g}")
    for number, (scenario, payload) in enumerate(transactions, start=1):
        scheduled_at = started_at + (number - 1) * interval
        if remaining := scheduled_at - time.monotonic():
            if remaining > 0:
                time.sleep(remaining)

        status_code, response = send_transaction(args.url, payload, args.timeout)
        if status_code == 200:
            successful += 1
            probability = response.get("predict_proba")
            prediction = response.get("predict_result")
            predicted_fraud += prediction == 1
            result_text = "fraud" if prediction == 1 else "normal" if prediction == 0 else "unknown"
            probability_text = f"{probability:.6f}" if isinstance(probability, (int, float)) else "unknown"
            print(
                f"[{number:03d}/{args.count}] scenario={scenario} | "
                f"transaction_id={payload['transaction_id']} | result={result_text} | "
                f"predict_proba={probability_text}"
            )
        else:
            failed += 1
            print(
                f"[{number:03d}/{args.count}] scenario={scenario} | "
                f"transaction_id={payload['transaction_id']} | status={status_code} | "
                f"error={json.dumps(response, ensure_ascii=False)}"
            )

    elapsed = time.monotonic() - started_at
    print(
        f"done | elapsed={elapsed:.2f}s | success={successful} | error={failed} | "
        f"model_fraud={predicted_fraud} | model_normal={successful - predicted_fraud}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
