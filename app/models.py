from pydantic import BaseModel

class EligibilityResponse(BaseModel):
    eligible: bool
    credit_score: int
    reason: str
