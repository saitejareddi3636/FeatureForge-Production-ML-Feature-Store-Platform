from __future__ import annotations

from datetime import datetime, timezone

from src.features.customer_features import build_customer_feature_frame


def test_customer_feature_generation_basic(spark) -> None:
    customers = spark.createDataFrame(
        [("c1", "u1"), ("c2", "u2")],
        ["customer_id", "customer_unique_id"],
    )
    orders = spark.createDataFrame(
        [
            ("o1", "c1", "delivered", datetime(2018, 8, 1, tzinfo=timezone.utc), datetime(2018, 8, 10), datetime(2018, 8, 9)),
            ("o2", "c1", "delivered", datetime(2018, 8, 15, tzinfo=timezone.utc), datetime(2018, 8, 19), datetime(2018, 8, 20)),
            ("o3", "c1", "delivered", datetime(2018, 9, 5, tzinfo=timezone.utc), datetime(2018, 9, 10), datetime(2018, 9, 12)),
        ],
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = spark.createDataFrame(
        [("o1", 10.0, 2.0), ("o2", 20.0, 3.0), ("o3", 50.0, 4.0)],
        ["order_id", "price", "freight_value"],
    )
    payments = spark.createDataFrame(
        [("o1", "credit_card", 2, 12.0), ("o2", "voucher", 1, 23.0), ("o3", "credit_card", 5, 54.0)],
        ["order_id", "payment_type", "payment_installments", "payment_value"],
    )

    features_df, labels_df = build_customer_feature_frame(
        customers=customers,
        orders=orders,
        order_items=items,
        order_payments=payments,
        point_in_time_reference=datetime(2018, 9, 1, tzinfo=timezone.utc),
    )

    feature_rows = {r["customer_id"]: r.asDict() for r in features_df.collect()}
    label_rows = {r["customer_id"]: r.asDict() for r in labels_df.collect()}
    assert feature_rows["u1"]["order_count_90d"] == 2
    assert round(feature_rows["u1"]["total_spend_90d"], 2) == 35.0
    assert round(label_rows["u1"]["label_spend_next_30d"], 2) == 54.0
