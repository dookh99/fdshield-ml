"""
[ML 서버 컨트롤러]
거래 데이터를 보내고, 예측 결과, 피쳐 기여도 데이터를 반환하는 컨트롤러
"""
from fastapi import APIRouter, Request, status

from app.core.common_response import ApiResponse, success_response
from app.dto.PredictInputDTO import PredictInputDTO
from app.service.predict.predict_service import ml_predict_flow
from app.service.train.train_service import ml_train_flow

router = APIRouter(prefix="/ml", tags=["machine learning"])

@router.post("/predict", response_model=ApiResponse, status_code=status.HTTP_200_OK)
def ml_input(transaction: PredictInputDTO, request: Request) -> ApiResponse:
    preprocessed_data = ml_predict_flow(
        transaction,
        request.app.state.preprocessor,
        request.app.state.model,
        request.app.state.explainer,
    )
    return success_response(preprocessed_data)

@router.post("/train", status_code=status.HTTP_200_OK)
def ml_train(request: Request) -> ApiResponse:
    ml_train_flow(request.app.state.preprocessor)
    return success_response()