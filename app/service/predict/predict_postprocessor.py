"""
[데이터 조립 코드]
추론 결과와 SHAP 지표를 조립한다.
"""
from app.config.preprocess_config import MODEL_FEATURES, CATEGORICAL_FIELDS

def shap_decode(data):

    shap = data["shap_values"]

    decoded_shap_value = {}
    for feature, value in zip(MODEL_FEATURES, shap):
        category = next((category for category in CATEGORICAL_FIELDS if feature.startswith(category + "_")), None)
        key = category or feature
        decoded_shap_value[key] = round(decoded_shap_value.get(key, 0) + value, 3)

        sorted_shap_values = sorted(decoded_shap_value.items(), key=lambda x: x[1], reverse=True)

    return {
        "predict_proba": data["predict_proba"],
        "shap_values": sorted_shap_values,
    }
