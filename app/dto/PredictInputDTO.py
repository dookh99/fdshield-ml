"""
[웹 백엔드 서버에서 보내는 거래 데이터용 DTO]
현재는 전체 다 보낸 식으로 구성되어있음. 추후 필요한 것만 남겨야 함.
"""
from pydantic import BaseModel
from datetime import datetime, timedelta

class PredictInputDTO(BaseModel):
    customer_birth_date: datetime
    customer_gender: str
    customer_registration_datetime: datetime
    customer_credit_rating: int
    customer_flag_change_of_authentication_1: bool
    customer_flag_change_of_authentication_2: bool
    customer_flag_change_of_authentication_3: bool
    customer_flag_change_of_authentication_4: bool
    customer_rooting_jailbreak_indicator: bool
    customer_mobile_roaming_indicator: bool
    customer_vpn_indicator: bool
    customer_loan_type: str
    customer_flag_terminal_malicious_behavior_1: bool
    customer_flag_terminal_malicious_behavior_2: bool
    customer_flag_terminal_malicious_behavior_3: bool
    customer_flag_terminal_malicious_behavior_5: bool
    customer_flag_terminal_malicious_behavior_6: bool
    customer_inquery_atm_limit: bool
    customer_increase_atm_limit: bool
    account_account_type: str
    account_creation_datetime: datetime
    account_initial_balance: int
    account_balance: int
    account_indicator_release_limit_excess: bool
    account_amount_daily_limit: int
    account_indicator_openbanking: bool
    account_remaining_amount_daily_limit_exceeded: int
    recipient_release_suspension: bool
    account_one_month_max_amount: int
    account_one_month_std_dev: float
    account_dawn_one_month_max_amount: int
    account_dawn_one_month_std_dev: int
    transaction_datetime: datetime
    transaction_amount: int
    channel: str
    operating_system: str | None
    type_general_automatic: str
    access_medium: str | None
    transaction_num_connection_failure: int = 0
    another_person_account: bool
    distance: float = 0
    time_difference: timedelta = 0
    unused_terminal_status: bool
    last_atm_transaction_datetime: datetime | None = None
    last_bank_branch_transaction_datetime: datetime | None = None
    flag_deposit_more_than_ten_million: bool
    unused_account_status: bool
    recipient_account_suspend_status: bool
    number_of_transaction_with_the_account: int = 0
    transaction_history_with_the_account: int = 0
    recipient_transaction_resumed_date: datetime | None = None
