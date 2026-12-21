# Test Report — TrendPulse AI v4.0

## Final automated status

- Python syntax / bytecode compilation: **PASS**
- Pytest suite: **21/21 PASS**
- End-to-end competition validation: **PASS**
- Bundled model load + multi-horizon prediction: **PASS**
- Optional GRU model load / prediction in the build environment: **PASS**
- False-Hype genuine-vs-spike story: **PASS**
- Viral DNA bounds / composite: **PASS**
- What-If Simulator re-scoring: **PASS**
- Platform diffusion path: **PASS**
- Historical replay / lead-time calculation: **PASS**
- Single centralized CSV uploader contract: **PASS**
- No sidebar navigation contract: **PASS**

## UI branch smoke tests

Every top-level Streamlit workspace was imported and executed with a lightweight Streamlit test stub while the real model, data pipeline and Plotly chart-building code remained active:

- ⚡ Pulse Board — PASS
- 🧬 Trend X-Ray — PASS
- 🌐 Spread Map — PASS
- 🔮 Forecast Lab — PASS
- 🎬 Replay Lab — PASS
- 🧠 Model Lab — PASS
- ⚙ Data Studio — PASS

The execution environment used to assemble the archive does not have the `streamlit` package installed, so a real browser/server launch could not be performed in that environment. The supplied launcher installs Streamlit from `requirements.txt` on the target machine.

## Reproducible packaged-demo validation

The v4 validation script produced:

```text
PASS — TrendPulse AI v4 competition validation
  topic windows:             1,920
  genuine story:             VIRAL ALERT · ETA 6h · confidence 74%
  genuine authenticity:      76%
  false-hype story:          WATCH · risk 51/100
  viral DNA composite:       79/100
  platform path:             Microblog -> PhotoSocial -> ForumNet -> ShortVideo -> VideoHub
  sustained breakouts:       6
  average WATCH lead:        22.7h
  median full-alert lead:    5.0h
  short spikes suppressed:   2/2
  CSV uploaders in UI:       1 (optional, centralized)
  sidebar navigation:        removed
```

These replay numbers refer to the packaged **synthetic competition benchmark** and must not be presented as external real-world accuracy.

## Commands

```bash
python -m compileall -q .
pytest -q
python scripts/validate_project.py
```
