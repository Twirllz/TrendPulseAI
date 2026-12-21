# Data Schema

TrendPulse AI expects anonymous time-indexed topic/platform observations.

## Preferred columns

```text
timestamp
topic_id
topic_text
platform
mentions
posts
likes
comments
shares
views
unique_users
sentiment
```

`topic_id` can be omitted when text/keywords or `embedding_*` columns are available for clustering.

## Accepted aliases

Common names such as `Timestamp`, `Category`, `Platform`, `Likes`, `Comments`, `Shares`, `Views`, `created_at`, `source`, `reposts`, `retweets`, `impressions`, `authors` and `unique_authors` are normalized automatically.

## Missing fields

- missing `mentions`: inferred from `posts`, otherwise one event per row
- missing `posts`: one post per row
- missing `unique_users`: conservative proxy with a warning
- missing `sentiment`: neutral `0.0`
- missing `platform`: `Unknown`

Real unique-user counts and real platform labels are strongly recommended for production false-hype analysis.

## Time aggregation

The pipeline aggregates by topic + platform into hourly windows, then creates one topic row per hour. Silent windows are filled so 1/3/6/12/24 horizons represent actual elapsed windows rather than the next N non-empty observations.
