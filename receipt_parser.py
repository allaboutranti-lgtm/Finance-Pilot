"""
receipt_parser.py — Multimodal Vision AI Receipt Extractor (v0.2b)

Concepts you will learn here:
1. Secrets management: loading API keys safely from .env (never hardcoded!)
2. Structured Outputs with Pydantic: forcing an AI model to return valid,
   predictable JSON matching a strict schema (not messy free text)
3. Multimodal AI: sending BOTH an image + text instructions to Gemini Vision
4. Verification guardrails: checking whether extracted line items add up to
   the receipt total (never blindly trust AI math!)
"""

from datetime import date as dt_date
import os
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Load GEMINI_API_KEY from the local .env file
load_dotenv()

VALID_CATEGORIES = Literal[
    "Groceries",
    "Dining",
    "Transport",
    "Utilities",
    "Subscriptions",
    "Shopping",
    "Health",
    "Entertainment",
    "Other",
]


class ReceiptLineItem(BaseModel):
    """A single purchased item on a receipt."""

    item: str = Field(description="Clean human-readable name of the purchased item.")
    amount: float = Field(description="Price of this line item as a positive number.")
    category: VALID_CATEGORIES = Field(
        description="Best-fitting spending category for this item."
    )


class ParsedReceipt(BaseModel):
    """Structured representation of an entire receipt."""

    merchant: str = Field(description="Store or business name on the receipt.")
    date: str = Field(
        description=(
            "Purchase date in YYYY-MM-DD format. "
            "If unreadable or missing, use today's date."
        )
    )
    items: list[ReceiptLineItem] = Field(
        description="List of purchased line items. Exclude subtotal, tax, and total lines."
    )
    tax: float = Field(default=0.0, description="Sales tax amount (0.0 if none listed).")
    total: float = Field(description="Final total paid on the receipt.")
    confidence: Literal["high", "medium", "low"] = Field(
        description="Your confidence in the accuracy of the extracted text and numbers."
    )
    notes: str = Field(
        default="",
        description="Any ambiguity, blurry text, discounts, or missing fields.",
    )


def _build_client() -> genai.Client:
    """Create a Gemini SDK client using GEMINI_API_KEY from .env."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "Missing GEMINI_API_KEY in .env. Please add your key to the .env file."
        )
    return genai.Client(api_key=api_key)


def parse_receipt_image(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    model: str = "gemini-3.5-flash-lite",
) -> tuple[ParsedReceipt, str | None]:
    """
    Send a receipt image to Gemini Vision and return:
    - ParsedReceipt (validated Pydantic object)
    - math_warning (str or None) if line items + tax do not match total
    """
    client = _build_client()
    today_str = dt_date.today().strftime("%Y-%m-%d")

    prompt = (
        "You are a precise receipt extraction engine. Read this receipt image carefully "
        "and extract the merchant name, purchase date (YYYY-MM-DD; default to "
        f"{today_str} if not visible), each individual line item with its price and best "
        "category, the tax amount, and the final total. "
        "Do NOT include subtotal, tax, tip, or total as line items unless there are no "
        "individual items listed."
    )

    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ParsedReceipt,
            temperature=0.0,  # 0.0 = most deterministic / accurate for extraction
        ),
    )

    receipt = ParsedReceipt.model_validate_json(response.text)

    # Guardrail: verify extracted math!
    items_sum = round(sum(item.amount for item in receipt.items), 2)
    expected_total = round(items_sum + receipt.tax, 2)
    diff = abs(expected_total - round(receipt.total, 2))
    math_warning = None
    if diff > 0.05:
        math_warning = (
            f"Math check: line items (${items_sum:.2f}) + tax (${receipt.tax:.2f}) = "
            f"${expected_total:.2f}, but receipt total says ${receipt.total:.2f}. "
            "Please review the table before saving!"
        )

    return receipt, math_warning
