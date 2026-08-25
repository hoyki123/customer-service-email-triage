"""Pydantic schemas shared by the classifier and the aggregation step."""

from enum import Enum

from pydantic import BaseModel, Field


class Intent(str, Enum):
    REFUND_RETURN = "refund_return"
    SHIPPING = "shipping"
    PRODUCT_QUESTION = "product_question"
    OTHER = "other"


class EmailClassification(BaseModel):
    """What we ask Claude to return for a single email."""

    category: Intent
    confidence: float = Field(
        ge=0,
        le=1,
        description="How clearly the email fits `category`, 0-1.",
    )
    rationale: str = Field(
        description="One sentence pointing to the specific phrase or ask that drove the category."
    )
