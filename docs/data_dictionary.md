| Feature                | Type                    | Description                                                                           |
|:-----------------------|:------------------------|:--------------------------------------------------------------------------------------|
| recency_days           | numeric                 | Days since the customer's last purchase in the observation window.                    |
| tenure_days            | numeric                 | Days between first and snapshot purchase.                                             |
| frequency_orders       | numeric                 | Distinct invoices in the observation window.                                          |
| monetary_total         | numeric                 | Total revenue from the customer in the observation window.                            |
| avg_order_value        | numeric                 | Mean revenue per invoice.                                                             |
| items_total            | numeric                 | Total units purchased.                                                                |
| items_per_order        | numeric                 | Mean units per invoice.                                                               |
| unique_products        | numeric                 | Distinct stock codes purchased.                                                       |
| avg_unit_price         | numeric                 | Mean unit price paid.                                                                 |
| max_order_value        | numeric                 | Largest single invoice value.                                                         |
| avg_basket_items       | numeric                 | Mean units per basket.                                                                |
| purchase_interval_mean | numeric                 | Mean days between distinct purchase dates.                                            |
| purchase_interval_std  | numeric                 | Standard deviation of days between purchases.                                         |
| weekend_order_share    | numeric                 | Share of orders placed on Saturday or Sunday.                                         |
| q4_revenue_share       | numeric                 | Share of revenue earned in Oct–Dec.                                                   |
| nov_dec_revenue_share  | numeric                 | Share of revenue earned in Nov–Dec.                                                   |
| orders_last_30d        | numeric                 | Orders in the 30 days before the snapshot.                                            |
| orders_last_90d        | numeric                 | Orders in the 90 days before the snapshot.                                            |
| monetary_last_90d      | numeric                 | Revenue in the 90 days before the snapshot.                                           |
| return_rate            | numeric                 | Returned units divided by purchased plus returned units.                              |
| cancellation_rate      | numeric                 | Cancelled invoices divided by all invoices.                                           |
| country                | categorical/text/target | Most frequent customer country.                                                       |
| country_region         | categorical/text/target | REST Countries region for the customer country.                                       |
| product_text           | categorical/text/target | Concatenated product descriptions purchased in the observation window (TF-IDF input). |
| churn                  | categorical/text/target | Target: 1 when the customer has no purchase in the future label window.               |
| future_orders          | categorical/text/target | Orders in the label window (evaluation only; never a feature).                        |
| future_revenue         | categorical/text/target | Revenue in the label window (evaluation only; never a feature).                       |
| snapshot_date          | categorical/text/target | Feature cutoff date.                                                                  |