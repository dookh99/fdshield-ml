"""
[거래 데이터 전처리 프로세스]
ML서버에 들어온 데이터를 원 핫 인코딩 하여 ML 추론에 사용할 수 있도록 한다.
"""
import os

import pandas as pd
import numpy as np

from app.dto.PredictInputDTO import PredictInputDTO
from app.config.preprocess_config import TIME_SPACE_FIELDS, AMOUNT_FIELDS, EXCLUDED_FIELDS, CATEGORICAL_FIELDS, MODEL_FEATURES

class Preprocessor:
    def __init__(self):
        self.time_space_fields = TIME_SPACE_FIELDS
        self.amount_fields = AMOUNT_FIELDS
        self.excluded_fields = EXCLUDED_FIELDS
        self.category_fields = CATEGORICAL_FIELDS
        self.model_feature_fields = MODEL_FEATURES

    @staticmethod
    def _time_space_data_transform(data: pd.DataFrame) -> pd.DataFrame:
        customer_birth_date = pd.to_datetime(data["customer_birth_date"])
        transaction_datetime = pd.to_datetime(data["transaction_datetime"])
        registration_time = pd.to_datetime(data["customer_registration_datetime"])
        account_creation_time = pd.to_datetime(data["account_creation_datetime"])
        last_atm_transaction_datetime = pd.to_datetime(data["last_atm_transaction_datetime"])
        last_bank_branch_transaction_datetime = pd.to_datetime(data["last_bank_branch_transaction_datetime"])
        transaction_resumed_date = pd.to_datetime(data["recipient_transaction_resumed_date"])
        time_difference = pd.to_timedelta(data["time_difference"])
        distance = data["distance"]

        # 고객 생년월일 -> 나이
        customer_age = np.where(
            (transaction_datetime.dt.month - customer_birth_date.dt.month > 0) | ((transaction_datetime.dt.month - customer_birth_date.dt.month == 0) & (transaction_datetime.dt.day - customer_birth_date.dt.day >= 0)),
            transaction_datetime.dt.year - customer_birth_date.dt.year,
            transaction_datetime.dt.year - customer_birth_date.dt.year - 1
        )

        # 거래 일시 성분 추출
        transaction_hour = transaction_datetime.dt.hour
        transaction_day = transaction_datetime.dt.day
        transaction_day_of_week = transaction_datetime.dt.weekday
        transaction_is_dawn = transaction_hour.between(0, 6).astype(int)
        transaction_is_weekend = transaction_day_of_week.ge(5).astype(int)

        # 경과 시간 추출
        days_since_registration = (transaction_datetime - registration_time).dt.days

        days_since_account_creation = (transaction_datetime - account_creation_time).dt.days

        days_since_last_atm = (transaction_datetime - last_atm_transaction_datetime).dt.days
        days_since_last_bank_branch = (transaction_datetime - last_bank_branch_transaction_datetime).dt.days
        days_since_transaction_resumed = (transaction_datetime - transaction_resumed_date).dt.days

        seconds_since_last_transaction = time_difference.dt.total_seconds()
        distance_per_minute = (distance / (seconds_since_last_transaction / 60)).where(seconds_since_last_transaction > 0)

        return pd.DataFrame({
            "customer_age": customer_age,
            "transaction_hour": transaction_hour,
            "transaction_day": transaction_day,
            "transaction_day_of_week": transaction_day_of_week,
            "transaction_is_dawn": transaction_is_dawn,
            "transaction_is_weekend": transaction_is_weekend,
            "days_since_registration": days_since_registration,
            "days_since_account_creation": days_since_account_creation,
            "days_since_last_atm": days_since_last_atm,
            "days_since_last_bank_branch": days_since_last_bank_branch,
            "days_since_transaction_resumed": days_since_transaction_resumed,
            "seconds_since_last_transaction": seconds_since_last_transaction,
            "distance_since_last_transaction": distance,
            "distance_per_minute": distance_per_minute
        }, index=data.index)

    @staticmethod
    def _amount_data_transform(data: pd.DataFrame, is_dawn: pd.Series) -> pd.DataFrame:
        transaction_amount = data["transaction_amount"]

        balance = data["account_initial_balance"]
        daily_limit_amount = data["account_amount_daily_limit"]
        one_month_max_amount = data["account_one_month_max_amount"]
        one_month_std_dev = data["account_one_month_std_dev"]
        dawn_one_month_max_amount = data["account_dawn_one_month_max_amount"]
        dawn_one_month_std_dev = data["account_dawn_one_month_std_dev"]

        amount_to_balance_ratio = transaction_amount.div(balance).where(balance > 0)
        amount_to_daily_limit_ratio = transaction_amount.div(daily_limit_amount).where(daily_limit_amount > 0)
        amount_to_one_month_max_ratio = transaction_amount.div(one_month_max_amount).where(one_month_max_amount > 0)
        amount_to_one_month_std_dev_ratio = transaction_amount.div(one_month_std_dev).where(one_month_std_dev > 0)
        amount_to_dawn_one_month_max_ratio = transaction_amount.div(dawn_one_month_max_amount).where((dawn_one_month_max_amount > 0) & is_dawn.eq(1))
        amount_to_dawn_one_month_std_dev_ratio = transaction_amount.div(dawn_one_month_std_dev).where((dawn_one_month_std_dev > 0) & is_dawn.eq(1))

        return pd.DataFrame({
            "transaction_amount": transaction_amount,
            "amount_to_balance_ratio": amount_to_balance_ratio,
            "amount_to_daily_limit_ratio": amount_to_daily_limit_ratio,
            "amount_to_one_month_max_ratio": amount_to_one_month_max_ratio,
            "amount_to_one_month_std_dev_ratio": amount_to_one_month_std_dev_ratio,
            "amount_to_dawn_one_month_max_ratio": amount_to_dawn_one_month_max_ratio,
            "amount_to_dawn_one_month_std_dev_ratio": amount_to_dawn_one_month_std_dev_ratio,
        }, index=data.index)

    def _one_hot_encoding(self, data: pd.DataFrame) -> pd.DataFrame:

        encoded_df = pd.get_dummies(data, columns=self.category_fields, dtype=int)

        encoded_df = encoded_df.reindex(columns=self.model_feature_fields, fill_value=0).astype(float)

        return encoded_df

    def _preprocess_df(self, df: pd.DataFrame) -> pd.DataFrame:
        # 시공간 데이터 성분 추출
        time_space_df = df[self.time_space_fields].copy()
        transformed_time_space_df = self._time_space_data_transform(time_space_df)
        # 금액 데이터 성분 추출
        amount_df = df[self.amount_fields].copy()
        transformed_amount_df = self._amount_data_transform(
            amount_df, transformed_time_space_df["transaction_is_dawn"]
        )

        # 기존 시간, 금액 컬럼 제거, 식별자 컬럼 제거
        transaction_df = df.copy().drop(columns=self.excluded_fields)
        # 시간, 금액 성분 추출 데이터 추가
        transaction_df = pd.concat([transaction_df, transformed_time_space_df, transformed_amount_df], axis=1)
        # 원 핫 인코딩
        encoded_df = self._one_hot_encoding(transaction_df)

        return encoded_df

    def predict_preprocess(self, transaction: PredictInputDTO) -> pd.DataFrame:
        transaction_df = pd.DataFrame([transaction.model_dump()])

        encoded_df = self._preprocess_df(transaction_df)

        return encoded_df

    def train_preprocess(self):
        train_csv = os.environ.get("TRAIN_DATA_PATH")
        train_data_df = pd.read_csv(train_csv, encoding="utf-8")
        train_data_label = pd.read_csv("app/datas/datas_ml/train.csv", encoding="utf-8")

        train_data_df = train_data_df.dropna(subset=["is_fraud"]).copy()
        train_data_df["is_fraud"] = train_data_df["is_fraud"].astype(int)

        # 학습 데이터, 라벨 구분
        train_features, label = train_data_df.drop(columns=["is_fraud"]), train_data_df["is_fraud"]

        encoded_features = self._preprocess_df(train_features)

        return encoded_features, label

    def train_preprocess2(self):
        train_data_df = pd.read_csv("app/datas/datas_ml/train.csv", encoding="utf-8")
        train_data_label = pd.read_csv("app/datas/datas_ml/train_label.csv", encoding="utf-8")

        # 라벨 추출
        label = train_data_label.copy().get("is_fraud")

        encoded_features = self._preprocess_df(train_data_df)

        return encoded_features, label


if __name__ == "__main__":
    preprocessor = Preprocessor()
    preprocessor.train_preprocess2()
