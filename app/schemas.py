from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


YesNo = Literal["Yes", "No"]
InternetServiceType = Literal["DSL", "Fiber optic", "No"]
InternetServiceStatus = Literal["Yes", "No", "No internet service"]
MultipleLinesStatus = Literal["Yes", "No", "No phone service"]
ContractType = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodType = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerFeatures(BaseModel):
    """
    Input schema for a single customer.

    These fields match the raw feature columns from the IBM Telco Customer
    Churn dataset after removing customerID and Churn.
    """

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0)

    PhoneService: YesNo
    MultipleLines: MultipleLinesStatus
    InternetService: InternetServiceType
    OnlineSecurity: InternetServiceStatus
    OnlineBackup: InternetServiceStatus
    DeviceProtection: InternetServiceStatus
    TechSupport: InternetServiceStatus
    StreamingTV: InternetServiceStatus
    StreamingMovies: InternetServiceStatus

    Contract: ContractType
    PaperlessBilling: YesNo
    PaymentMethod: PaymentMethodType

    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 75.35,
                "TotalCharges": 905.30,
            }
        }
    )


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    churn_probability: Optional[float] = None
    model_name: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_error: Optional[str] = None