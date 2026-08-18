"""
[ML 예측 서비스]
컨트롤러 -> 전처리 -> 추론 -> 후처리 -> 컨트롤러 흐름 관장
"""
from app.dto.PredictInputDTO import PredictInputDTO
from app.service.predict.predict_postprocessor import shap_decode
from app.service.predict.binary_classifier import predict

def ml_predict_flow(transaction: PredictInputDTO, preprocessor, model, explainer) -> dict:
    encoded_df = preprocessor.predict_preprocess(transaction)
    predict_result = predict(model, explainer, encoded_df)
    decoded_result = shap_decode(predict_result)

    return decoded_result