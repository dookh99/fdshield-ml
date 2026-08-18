import os
from contextlib import asynccontextmanager

import shap
from fastapi import FastAPI
from xgboost import XGBClassifier
from app.api.ml_input import router as ml_input_router
from app.core.exception_handlers import register_exception_handlers
from app.service.preprocessor import Preprocessor
from dotenv import load_dotenv

load_dotenv(override=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    preprocessor = Preprocessor()

    model = XGBClassifier()
    model_path = os.environ.get("PREDICT_MODEL")
    model.load_model(model_path)

    explainer = shap.TreeExplainer(model)

    app.state.preprocessor = preprocessor
    app.state.model = model
    app.state.explainer = explainer

    yield

    del app.state.model
    del app.state.explainer

app = FastAPI(lifespan=lifespan)
app.include_router(ml_input_router)
register_exception_handlers(app)

def main():
    print('PyCharm-main')

if __name__ == '__main__':
    print('PyCharm')
