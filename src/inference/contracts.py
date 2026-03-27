from __future__ import annotations

FEATURE_VIEW_NAME = "customer_features"
FEATURE_COLUMNS = [
    "total_spend_90d",
    "order_count_90d",
    "avg_order_value_90d",
    "avg_delivery_delay_days",
    "avg_payment_installments",
    "avg_payment_type_count",
    "recency_days",
]
TARGET_COLUMN = "label_spend_next_30d"


def feast_feature_refs() -> list[str]:
    return [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLUMNS]
