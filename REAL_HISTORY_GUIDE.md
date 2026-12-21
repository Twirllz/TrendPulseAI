# Real Historical Validation Guide

The packaged Competition Demo is synthetic. Use this workflow when you want to make a real historical early-warning claim.

## Minimum historical data

Collect anonymous time-indexed snapshots or events with:

- timestamp
- topic / topic text
- platform/source
- mentions or one event per row
- likes, comments, shares and views when available
- anonymous unique-user counts when available
- sentiment when available

The system can infer missing mentions from posts/events and can use a conservative fallback for missing unique-user counts, but real unique-user aggregates are strongly preferred.

## Recommended history

For hourly forecasting, collect at least several days of data per topic and preserve the original chronology. Include both successful breakouts and short-lived spikes.

## Evaluation procedure

1. Export the history to one CSV matching `data/sample_input_template.csv`.
2. Start the app.
3. Open **Signal feed & demo controls**.
4. Choose **Custom temporal CSV**.
5. Upload the file once.
6. Open **Replay Lab**.
7. Report:
   - sustained breakout count
   - early WATCH hit rate
   - Average Early Warning
   - median full-alert lead time
   - short-lived spike suppression
   - false high-alert count

Do not tune thresholds on the same historical period that you use for the final competition claim. Prefer an earlier training/tuning period and a later evaluation period.

## Production collection

CSV is not required in production. A collector can write the same anonymous schema directly from approved platform APIs, public feeds or your own data warehouse. Keep platform credentials outside the repository.
