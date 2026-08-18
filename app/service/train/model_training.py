"""
[이진 탐색기 학습 코드]
이진 탐색 모델(현재는 xgboost)을 학습시키고 모델 가중치 데이터를 저장한다.
전처리가 완료된 데이터를 불러와서 학습용/검증용으로 나눈 후,
    모델을 학습시키고,
    검증용 데이터를 예측하게 해서 성능을 평가한다.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from xgboost import XGBClassifier


def _get_best_iteration(model: XGBClassifier) -> int | None:
    try:
        return int(model.best_iteration)
    except AttributeError:
        return None


def _get_best_score(model: XGBClassifier) -> float | None:
    try:
        return float(model.best_score)
    except AttributeError:
        return None


def _save_metrics(metrics: dict, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def train_model(
    train_data,
    label,
    metrics_output_path: str | Path | None = None,
) -> XGBClassifier:

    # 데이터 학습용, 테스트 용으로 분리
    x_train, x_valid, y_train, y_valid = train_test_split(
        train_data, label, test_size=0.2, stratify=label, random_state=42
    )

    # 모델 정의, 학습
    model = XGBClassifier(
        # 부스팅
        n_estimators=10000, # 트리의 조합
        learning_rate=0.01, # 각 트리에 대한 학습률(너무 높으면 과적합 될수도?)
        # 트리 복잡도
        max_depth=6,
        # 무작위성
        subsample=0.8,
        colsample_bytree=0.8,
        # 불균형
        scale_pos_weight=65.1,
        # 기타
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=1000,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=500)

    # 예측, 평가
    decision_threshold = 0.5
    y_probability = model.predict_proba(x_valid)[:, 1]
    y_pred = (y_probability >= decision_threshold).astype(int)
    # 사기를 몇 건 잡고, 몇 건 놓쳤는지
    matrix = confusion_matrix(y_valid, y_pred, labels=[0, 1])
    print("[matrix]\n", matrix)
    # precision / recall / f1 분류 리포트
    classifi_report = classification_report(y_valid, y_pred, digits=3)
    print("[classification_report]\n" + classifi_report)
    # PR-AUC 불균형 이진 분류 지표
    pr_auc = average_precision_score(y_valid, y_probability)
    roc_auc = roc_auc_score(y_valid, y_probability)
    print("[pr_auc]\n" + str(pr_auc))
    print("[roc_auc]\n" + str(roc_auc))

    # 재현과 모델 비교에 필요한 검증 결과를 실행별 JSON으로 저장한다.
    learning_curve = {
        dataset_name: {
            metric_name: [float(score) for score in scores]
            for metric_name, scores in dataset_metrics.items()
        }
        for dataset_name, dataset_metrics in model.evals_result().items()
    }
    metrics = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision_threshold": decision_threshold,
        "data_split": {
            "random_state": 42,
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_valid)),
            "feature_count": int(x_train.shape[1]),
            "train_positive_count": int(y_train.sum()),
            "validation_positive_count": int(y_valid.sum()),
        },
        "evaluation": {
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "confusion_matrix": {
                "labels": [0, 1],
                "values": matrix.astype(int).tolist(),
            },
            "classification_report": classification_report(
                y_valid, y_pred, output_dict=True, zero_division=0
            ),
        },
        "training": {
            "best_iteration": _get_best_iteration(model),
            "best_score": _get_best_score(model),
            "learning_curve": learning_curve,
        },
    }

    if metrics_output_path is not None:
        saved_path = _save_metrics(metrics, metrics_output_path)
        print(f"[metrics_path] {saved_path}")

    return model
