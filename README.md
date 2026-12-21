# ⚡ TrendPulse AI — Competition Ultimate v4.0

**Viral intelligence for anonymous temporal social signals**

TrendPulse AI is a Python + Streamlit decision-support system that tries to answer a harder question than “is this popular?”:

> **Is this topic genuinely becoming contagious, or is it only a short-lived spike — and if it is real, how soon may it break out, how confident are we, why is it happening, where is it spreading, and what should we do next?**

**Author:** [Twirllz](https://github.com/Twirllz)  
**Stack:** Python, Streamlit, scikit-learn, XGBoost, PyTorch GRU, SHAP, Plotly

---

## What makes this version competition-oriented

The project is intentionally designed as a complete intelligence product rather than a single classifier.

### Core outputs

For every topic, the system returns:

- breakout / viral probability for **1h, 3h, 6h, 12h and 24h**
- expected growth for the same horizons
- **Confidence** as a separate quantity from probability
- **Model Agreement** across ensemble members
- **Trend Intensity / Momentum** (0–100)
- **Authenticity** (0–100)
- **False-Hype Risk** (0–100)
- estimated **time to breakout**
- lifecycle stage: **Emerging → Igniting → Exploding → Sustaining → Cooling → Dead**
- origin platform and cross-platform diffusion path
- local **Why Now?** explanation
- interpretable **Viral DNA**
- recommended action, priority platform and opportunity window
- historical early-warning lead time through chronological replay

---

# 1. Product architecture

```text
ANONYMOUS TEMPORAL DATA
        │
        ▼
TOPIC ID / SEMANTIC CLUSTERING
        │
        ▼
HOURLY TOPIC + PLATFORM AGGREGATION
        │
        ▼
LEAKAGE-SAFE FEATURE ENGINEERING
        │
        ├───────────────┬────────────────┬────────────────┐
        ▼               ▼                ▼                ▼
Random Forest    HistGradientBoosting   XGBoost       GRU sequence model
        │               │                │          last 12 windows
        └───────────────┴────────────────┴────────────────┘
                                │
                                ▼
                         MODEL ENSEMBLE
                     probability + agreement
                                │
                  ┌─────────────┴──────────────┐
                  ▼                            ▼
           FALSE-HYPE GUARD             FORECAST ENGINE
        authenticity / fragility       1/3/6/12/24 hours
                  │                            │
                  └─────────────┬──────────────┘
                                ▼
                         LIFECYCLE ENGINE
                                │
                                ▼
                     CROSS-PLATFORM DIFFUSION
                                │
                                ▼
                   EXPLAINABLE AI / WHY NOW?
                       SHAP + safe fallback
                                │
                     ┌──────────┴──────────┐
                     ▼                     ▼
                  VIRAL DNA            ACTION ENGINE
                     │                     │
                     └──────────┬──────────┘
                                ▼
                         WHAT SHOULD I DO?
```

---

# 2. Early-virality features

The model does not rely on raw volume alone. Features are created from information available **at or before the current time window**:

- `mention_growth_rate` — growth of mentions
- `engagement_rate` — engagement per post
- `share_ratio` — shares / total engagement
- `acceleration` — change in growth rate
- `unique_user_growth` — audience expansion
- `sentiment_change` — sudden sentiment movement
- `cross_platform_presence` — number of active sources
- `topic_age` — hours since first observation
- `rolling_mean`, `rolling_std` — recent historical baseline
- `z_score` — abnormality relative to the topic's own history
- `engagement_velocity`
- `share_velocity`
- `mention_acceleration`
- `engagement_acceleration`
- `new_user_ratio`
- `abnormal_activity_score`
- `platform_growth_count`
- `platform_spread_growth`
- `platform_entropy`
- `source_concentration`
- `trend_consistency`
- `momentum_score`

The rolling baseline is shifted by one window, so the current point is not used to construct its own historical baseline.

---

# 3. False-Hype Detector

A large spike does **not** automatically become a viral alert.

The False-Hype Guard increases risk when it detects combinations such as:

- abnormal volume without contagious spread
- weak sharing
- weak unique-user expansion
- narrow platform presence
- high source concentration
- no new platform spread
- inconsistent growth
- deceleration after a spike

The dashboard therefore separates:

```text
Viral Potential:  87%
Authenticity:      82%
False-Hype Risk:   18/100
Confidence:        76%
```

**Important:** False-Hype Risk is a behavioral fragility score from anonymous aggregate signals. It is **not** bot identification and is not an accusation of manipulation.

---

# 4. Viral DNA

Viral DNA is an interpretable fingerprint of the current trend shape:

```text
Velocity       █████████░ 91
Acceleration   ████████░░ 84
Engagement     █████████░ 89
Spread         ███████░░░ 73
Persistence    ██████░░░░ 61
Audience       ████████░░ 80
```

It is built from transparent early-trend signals and is shown both as progress bars and a radar chart.

Viral DNA is **not a second probability model**. The ensemble remains responsible for the breakout probability.

---

# 5. Model ensemble and uncertainty

The tabular prediction is a validation-weighted ensemble of:

- Random Forest
- HistGradientBoosting
- XGBoost

A GRU reads the previous **12 temporal windows** and contributes a supporting 6-hour temporal signal when PyTorch is available.

The system exposes disagreement instead of hiding it:

```text
Viral Probability: 74%
Model Agreement:   LOW — 58%
Confidence:        MEDIUM — 61%
```

The Forecast Lab also visualizes the range of member predictions. This is labeled **model range**, not a formal statistical confidence interval.

---

# 6. Confidence is not probability

Probability answers:

> “How likely is a breakout under the trained model?”

Confidence answers:

> “How much should the system trust this specific prediction?”

Confidence combines:

1. held-out model reliability,
2. agreement between ensemble members,
3. alignment between predicted probability and observed momentum,
4. the amount of history available,
5. agreement with the GRU when the deep model is available.

This avoids presenting every high probability with the same level of certainty.

---

# 7. Lifecycle engine

Every topic is placed in one current phase:

```text
Emerging
   ↓
Igniting
   ↓
Exploding
   ↓
Sustaining
   ↓
Cooling
   ↓
Dead
```

The dashboard highlights the active phase visually and keeps lifecycle separate from the binary alert decision.

---

# 8. Forecasting and time-to-breakout

The system predicts both **probability** and **growth intensity** for:

- 1 hour
- 3 hours
- 6 hours
- 12 hours
- 24 hours

Example output:

```text
6h Viral Probability: 84%
Expected 6h Growth:   +97%
Model Confidence:      74%
Estimated Breakout:    ~3–6 hours
```

The Forecast Lab contains:

- observed + forecast mention curve
- forecast uncertainty cone based on held-out growth error
- multi-horizon probability curve
- model disagreement range
- expected growth bars
- model-by-model probability comparison

---

# 9. Cross-platform diffusion

The Spread Map identifies:

- the earliest meaningful origin platform
- adoption time on each platform
- lag from the origin
- current platform share
- platform entropy / diversity
- source concentration
- the observed migration path

Example:

```text
Microblog
   ↓ +2h
PhotoSocial
   ↓ +3h
ForumNet
   ↓ +4h
ShortVideo
```

Visuals include a Sankey diffusion graph, adoption-lag chart, current-share donut and 48-hour platform activity heatmap.

---

# 10. Explainable AI — “Why Now?”

A prediction without a reason is not enough for this project.

The Trend X-Ray uses **SHAP** for the Random Forest member when available and falls back to a one-feature counterfactual explanation if SHAP cannot run.

Example:

```text
+ Mention growth            +0.081
+ Cross-platform presence   +0.064
+ Share velocity            +0.051
+ Growth acceleration       +0.038
- Source concentration      -0.017
```

The UI also generates concise natural-language evidence such as:

> “The strongest breakout drivers are mention growth, cross-platform presence and share velocity; together they support the igniting state.”

---

# 11. Action Engine

TrendPulse AI turns prediction into a decision-support output.

Possible outputs include:

```text
HIGH OPPORTUNITY
Recommended action: Create content / activate campaign now
Priority platform:  ShortVideo
Opportunity window: ~3–6 hours
```

or:

```text
FALSE HYPE RISK
Recommended action: Verify before amplification
Priority platform:  Origin platform
Opportunity window: Wait for cross-platform confirmation
```

Recommendations adapt to lifecycle, false-hype risk, sentiment and platform diffusion.

---

# 12. What-If Simulator

The simulator lets a user stress-test the current trend without modifying the original data.

Adjustable signals:

- Velocity Δ%
- Acceleration Δ%
- Engagement Δ%
- Cross-platform spread Δ%
- Persistence Δ%

The trained ensemble is re-run on the simulated state and the UI displays:

- current probability
- simulated probability
- probability delta
- simulated confidence
- simulated alert
- simulated false-hype risk
- a probability waterfall chart

This turns the project from a prediction dashboard into a **decision-support tool**.

---

# 13. Historical Backtest + Model Replay

The Replay Lab replays each topic chronologically and asks whether the system produced an early signal **before an observed sustained breakout**.

Primary competition KPI:

> **Early Warning Lead Time**

The packaged synthetic benchmark currently produces with the shipped model artifacts:

- **6 sustained breakout cases**
- **6/6 early WATCH detections**
- **22.7h average WATCH lead time** in the bounded 24-hour pre-breakout evaluation window
- **23.0h median WATCH lead time**
- **5/6 pre-breakout full viral alerts**
- **5.0h median full-alert lead time**
- **2 short-lived spikes**
- **2/2 short-lived spikes suppressed from full escalation near the event**

These numbers are a **synthetic reproducible competition benchmark**, not an external real-world performance claim.

### Real historical testing

To make a real historical claim, load a real anonymized temporal stream through the **single centralized data source control**. Replay Lab then runs the same chronological evaluation on that data — no code change and no second upload are required.

See `docs/REAL_HISTORY_GUIDE.md`.

---

# 14. Streamlit experience

The old sidebar navigation has been removed.

The app uses a top horizontal workspace dock:

1. **⚡ Pulse Board** — breakout radar, signal river, priority queue
2. **🧬 Trend X-Ray** — Viral DNA, False-Hype Detector, Why Now, actions, simulator
3. **🌐 Spread Map** — origin and cross-platform migration
4. **🔮 Forecast Lab** — forecast cone, uncertainty and model agreement
5. **🎬 Replay Lab** — historical backtest, early-warning KPI and scrub-able replay
6. **🧠 Model Lab** — architecture, held-out metrics, model weights, feature importance
7. **⚙ Data Studio** — schema, data coverage and quality

The dashboard contains multiple independent visualizations rather than a single score screen.

---

# 15. Why there is a CSV uploader

The default **Competition Demo requires no upload**.

There is exactly **one optional CSV uploader**, inside the centralized **Signal feed & demo controls** panel. It exists only to replace the packaged stream with historical competition or real-world data.

Users do **not** manually type mention, like, comment, share or view counts into the dashboard.

CSV is only one offline transport. A production collector/API can feed the same time-indexed anonymous schema directly.

---

# 16. Input schema

Each row is a topic/platform observation at a point in time:

| Column | Meaning |
|---|---|
| `timestamp` | observation timestamp |
| `topic_id` | topic or cluster ID; optional if text is supplied |
| `topic_text` | optional text / keywords for clustering |
| `platform` | source or platform |
| `mentions` | mention count in the interval |
| `posts` | post/content count |
| `likes` | likes/reactions |
| `comments` | comments/replies |
| `shares` | shares/reposts |
| `views` | views/impressions |
| `unique_users` | anonymous unique participant count |
| `sentiment` | value in `[-1, 1]` or Positive/Neutral/Negative |

If `topic_id` is missing, text or `embedding_*` columns can be clustered into topics.

A ready-to-use example is available at:

```text
data/sample_input_template.csv
```

---

# 17. Quick start — Windows

Recommended: **Python 3.11 or 3.12**.

### One-click

Double-click:

```text
run.bat
```

The launcher:

1. creates `.venv`
2. installs core dependencies if required
3. attempts to enable PyTorch / GRU
4. starts Streamlit

If PyTorch cannot be installed, the dashboard still runs with the tabular ensemble; the GRU simply becomes unavailable.

### Manual full install

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-deep.txt
python -m streamlit run app.py
```

### Core-only install

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

---

# 18. macOS / Linux

```bash
chmod +x run.sh
./run.sh
```

or:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-deep.txt
python -m streamlit run app.py
```

---

# 19. Tests

Run the full automated suite:

```bash
pytest -q
```

Run the end-to-end competition validation:

```bash
python scripts/validate_project.py
```

The test suite covers:

- input normalization
- alias handling
- topic clustering
- temporal feature engineering
- finite / bounded features
- multi-horizon model prediction
- false-hype behavior
- lifecycle vocabulary including `Dead`
- Viral DNA
- uncertainty/model-range logic
- What-If Simulator
- platform diffusion
- action recommendations
- historical replay / early-warning lead time
- app contract: one uploader and no sidebar navigation

UI branches are also smoke-tested with `tests/ui_smoke_runner.py`.

---

# 20. Project structure

```text
TrendPulseAI_Competition_Ultimate/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-deep.txt
├── run.bat
├── run.sh
│
├── ui/
│   ├── theme.py
│   ├── components.py
│   └── charts.py
│
├── src/
│   ├── data.py
│   ├── topic_clustering.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── deep_temporal.py
│   ├── uncertainty.py
│   ├── viral_dna.py
│   ├── simulation.py
│   ├── alerting.py
│   ├── forecasting.py
│   ├── platform_spread.py
│   ├── explainability.py
│   ├── evidence.py
│   ├── recommendations.py
│   ├── backtesting.py
│   └── pipeline.py
│
├── models/
├── data/
├── tests/
├── scripts/
└── docs/
```

---

# 21. Scientific limitations

A competition project becomes stronger when it states its limits clearly.

- The packaged temporal benchmark is synthetic and is designed to demonstrate the full pipeline reproducibly.
- Real performance should be reported only after replaying a real historical temporal stream.
- Viral behavior is platform- and time-dependent; a deployed model should be periodically retrained and monitored for drift.
- False-Hype Risk estimates behavioral fragility; it does not identify bots or prove manipulation.
- The model range shown in Forecast Lab is disagreement between model members, not a formal confidence interval.
- External platform collection requires legal API access / credentials and is intentionally separated from the ML core.

---

# 22. Suggested 60-second competition demo

1. Open **⚡ Pulse Board** and point to the Breakout Radar.
2. Open **Signal feed & demo controls**, enable **Story Mode**, and move the replay clock.
3. Open **🧬 Trend X-Ray** for the strongest trend.
4. Show **Viral Potential vs Authenticity vs Confidence**.
5. Show the lifecycle state and **Estimated Breakout**.
6. Show **Viral DNA** and the **False-Hype Check**.
7. Point to **Why Now?** and the top SHAP drivers.
8. Show the **Action Engine**.
9. Change the **What-If Simulator** sliders.
10. Open **🎬 Replay Lab** and show **Average Early Warning** plus the scrub-able Model Replay.

The story is simple:

> **TrendPulse AI does not ask only whether a topic is popular. It asks whether the momentum is real, whether the models agree, how early we can detect the breakout, why it is happening, where it is spreading, and what decision should be made before the opportunity window closes.**

---

## Tagline

**TrendPulse AI — Detect the signal before the crowd sees the trend.**
