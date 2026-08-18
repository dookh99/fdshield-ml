"""
[사기 예측 코드]
전처리, 인코딩이 완료된 데이터를 받아
ML모델에게 예측하게 해서 사기 여부를 판별한다.
"""
import pandas as pd

def predict(model, explainer, data: pd.DataFrame):

    # 모델 불러오기
    xgb_model = model

    #예측, 평가
    predict_result = xgb_model.predict(data)
    predict_proba = xgb_model.predict_proba(data)

    #SHAP 값 계산
    shap_values = explainer.shap_values(data)[0].tolist()

    return {
        "predict_result": int(predict_result[0]),
        "predict_proba": float(predict_proba[0, 1]),
        "shap_values": shap_values,
    }
