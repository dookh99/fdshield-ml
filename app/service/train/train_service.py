"""
[모델 학습 플로우 코드]
데이터를 전처리하고, 모델을 학습시키는 전체 흐름을 관리한다.
"""
from datetime import datetime, timezone
from pathlib import Path

from app.service.train.model_training import train_model

def ml_train_flow(preprocessor) -> None:
    train_features, label = preprocessor.train_preprocess()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_path = Path("app/models") / f"xgb_model_weights_{run_id}.json"
    metrics_path = Path("app/models/metrics") / f"xgb_training_metrics_{run_id}.json"

    model = train_model(
        train_features, label, metrics_output_path=metrics_path
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)

    print(f"{model_path} 저장 완료")
    print(f"{metrics_path} 저장 완료")
