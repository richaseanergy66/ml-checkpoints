from pydantic import BaseModel, Field
from typing import Literal

class LoanApplication(BaseModel):
    """One loan applicant. Fields mirror the 16 raw training columns exactly."""
    Age: int = Field(..., ge=18, le=100)
    Income: float = Field(..., ge=0)
    LoanAmount: float = Field(..., ge=0)
    CreditScore: int = Field(..., ge=300, le=850)
    MonthsEmployed: int = Field(..., ge=0)
    NumCreditLines: int = Field(..., ge=1)
    InterestRate: float = Field(..., ge=0)
    LoanTerm: int = Field(..., ge=1)
    DTIRatio: float = Field(..., ge=0, le=1)
    Education: Literal["High School", "Bachelor's", "Master's", "PhD"]
    EmploymentType: Literal["Full-time", "Part-time", "Self-employed", "Unemployed"]
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    HasMortgage: Literal["Yes", "No"]
    HasDependents: Literal["Yes", "No"]
    LoanPurpose: Literal["Auto", "Business", "Education", "Home", "Other"]
    HasCoSigner: Literal["Yes", "No"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "Age": 35, "Income": 60000, "LoanAmount": 150000, "CreditScore": 640,
                "MonthsEmployed": 48, "NumCreditLines": 3, "InterestRate": 14.5,
                "LoanTerm": 36, "DTIRatio": 0.45, "Education": "Bachelor's",
                "EmploymentType": "Full-time", "MaritalStatus": "Married",
                "HasMortgage": "Yes", "HasDependents": "Yes", "LoanPurpose": "Home",
                "HasCoSigner": "No",
            }
        }
    }
