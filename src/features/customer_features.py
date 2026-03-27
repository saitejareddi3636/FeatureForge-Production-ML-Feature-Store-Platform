from __future__ import annotations

from datetime import datetime, timezone

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_customer_feature_frame(
    customers: DataFrame,
    orders: DataFrame,
    order_items: DataFrame,
    order_payments: DataFrame,
    point_in_time_reference: datetime,
    target_horizon_days: int = 30,
) -> tuple[DataFrame, DataFrame]:
    reference_ts = F.lit(point_in_time_reference.isoformat()).cast("timestamp")

    delivered_orders = (
        orders.filter(F.col("order_status") == F.lit("delivered"))
        .filter(F.col("order_purchase_timestamp").isNotNull())
    )

    order_value = (
        order_items.groupBy("order_id")
        .agg((F.sum("price") + F.sum("freight_value")).alias("order_value"))
        .withColumn("order_value", F.coalesce(F.col("order_value"), F.lit(0.0)))
    )

    payments = order_payments.groupBy("order_id").agg(
        F.countDistinct("payment_type").alias("payment_type_count"),
        F.avg("payment_installments").alias("avg_payment_installments"),
        F.sum("payment_value").alias("payment_value_sum"),
    )

    order_fact = (
        delivered_orders.join(order_value, on="order_id", how="left")
        .join(payments, on="order_id", how="left")
        .withColumn("order_value", F.coalesce(F.col("order_value"), F.lit(0.0)))
        .withColumn("avg_payment_installments", F.coalesce(F.col("avg_payment_installments"), F.lit(1.0)))
        .withColumn("payment_type_count", F.coalesce(F.col("payment_type_count"), F.lit(1)))
        .withColumn("payment_value_sum", F.coalesce(F.col("payment_value_sum"), F.col("order_value")))
        .withColumn(
            "delivery_delay_days",
            F.when(
                F.col("order_delivered_customer_date").isNull()
                | F.col("order_estimated_delivery_date").isNull(),
                F.lit(0.0),
            ).otherwise(
                F.datediff(F.col("order_delivered_customer_date"), F.col("order_estimated_delivery_date")).cast(
                    "double"
                )
            ),
        )
    )

    customer_orders = order_fact.join(customers.select("customer_id", "customer_unique_id"), on="customer_id", how="inner")
    historical_orders = customer_orders.filter(F.col("order_purchase_timestamp") < reference_ts)

    features = (
        historical_orders.groupBy("customer_unique_id")
        .agg(
            F.sum("order_value").alias("total_spend_90d"),
            F.countDistinct("order_id").alias("order_count_90d"),
            F.avg("order_value").alias("avg_order_value_90d"),
            F.max("order_purchase_timestamp").alias("latest_purchase_ts"),
            F.avg("delivery_delay_days").alias("avg_delivery_delay_days"),
            F.avg("avg_payment_installments").alias("avg_payment_installments"),
            F.avg("payment_type_count").alias("avg_payment_type_count"),
        )
        .withColumn("recency_days", F.datediff(reference_ts, F.col("latest_purchase_ts")).cast("double"))
        .drop("latest_purchase_ts")
        .withColumnRenamed("customer_unique_id", "customer_id")
        .withColumn("event_timestamp", reference_ts)
    )

    features = features.withColumn("order_count_90d", F.coalesce(F.col("order_count_90d"), F.lit(0)).cast("long"))
    for col in [
        "total_spend_90d",
        "avg_order_value_90d",
        "avg_delivery_delay_days",
        "avg_payment_installments",
        "avg_payment_type_count",
        "recency_days",
    ]:
        features = features.withColumn(col, F.coalesce(F.col(col), F.lit(0.0)).cast("double"))

    horizon_end_expr = F.expr(
        f"timestamp '{point_in_time_reference.strftime('%Y-%m-%d %H:%M:%S')}' + INTERVAL {int(target_horizon_days)} DAYS"
    )

    labels = (
        customer_orders.filter(F.col("order_purchase_timestamp") >= reference_ts)
        .filter(F.col("order_purchase_timestamp") < horizon_end_expr)
        .groupBy("customer_unique_id")
        .agg(F.sum("order_value").alias("label_spend_next_30d"))
        .withColumnRenamed("customer_unique_id", "customer_id")
        .withColumn("event_timestamp", reference_ts)
    )

    labels = labels.withColumn("label_spend_next_30d", F.coalesce(F.col("label_spend_next_30d"), F.lit(0.0)).cast("double"))
    return features, labels


def default_point_in_time() -> datetime:
    return datetime(2018, 9, 1, tzinfo=timezone.utc)
