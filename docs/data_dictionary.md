# Synthetic data dictionary

All identifiers and records are generated. The schema models a generic marketplace and payment funnel; it is not copied from PayPal or any other company.

## Entity tables

### `users`

| Field | Meaning |
|---|---|
| `user_id` | Synthetic buyer identifier |
| `market` | Buyer market |
| `signup_ts` | Account creation timestamp |
| `preferred_category` | Latent preference exposed for lab debugging; remove it in harder exercises |
| `price_affinity` | Normalized latent price preference |
| `activity_segment` | Synthetic lifecycle segment |
| `risk_score` | Synthetic propensity for adverse outcomes |

### `merchants`

Contains `merchant_id`, market, vertical, quality score, risk band, and margin rate. Margin is a fictional platform-economics field.

### `items`

Contains item/merchant keys, category, generated title, USD-normalized price, quality, inventory, a skewed popularity prior, availability time, and a cold-start flag.

## Fact tables

### `impressions`

One row per position in a recommendation slate. The natural key is (`request_id`, `position`). It includes the logging-policy name and propensity so IPS/SNIPS experiments are possible. Outcome convenience columns exist only for the lab; production logging should derive them from event joins.

### `events`

Append-only impression, click, add-to-cart, and purchase events. `event_ts` is client/business time; `ingest_ts` is arrival time. A small number of retries, late events, and bots are deliberately injected.

### `transactions`

Authorized and captured purchases with delayed refund/chargeback outcomes. This table exercises label maturity and prevents treating every authorization as final success.

## Deliberate traps

- Exposure and position bias in the logging policy.
- Zipf-distributed popularity and sparse long-tail items.
- New items becoming available during the observation window.
- Event-time versus ingestion-time skew.
- Transport retries that require business-key deduplication.
- Bot traffic.
- Refunds and chargebacks arriving after conversion labels appear positive.
- Missing non-key attributes (the injection hook is configurable and intended for extension).
- Same request can expose the same item more than once; position, not item, is the impression key.

