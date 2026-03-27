from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = ROOT / "data" / "processed" / "customer_features.parquet"
ENTITY_KEY = "customer_id"
TIMESTAMP_FIELD = "event_timestamp"

customer = Entity(name=ENTITY_KEY, join_keys=[ENTITY_KEY])

customer_features_source = FileSource(
    path=str(FEATURE_PATH),
    timestamp_field=TIMESTAMP_FIELD,
)

customer_feature_view = FeatureView(
    name="customer_features",
    entities=[customer],
    ttl=timedelta(days=365),
    schema=[
        Field(name="total_spend_90d", dtype=Float32),
        Field(name="order_count_90d", dtype=Int64),
        Field(name="avg_order_value_90d", dtype=Float32),
        Field(name="avg_delivery_delay_days", dtype=Float32),
        Field(name="avg_payment_installments", dtype=Float32),
        Field(name="avg_payment_type_count", dtype=Float32),
        Field(name="recency_days", dtype=Float32),
    ],
    source=customer_features_source,
    online=True,
)
