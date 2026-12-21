from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.uncertainty import ProbabilityBand
from src.viral_dna import ViralDNA

BG = "rgba(0,0,0,0)"
GRID = "rgba(255,255,255,.055)"
TEXT = "#dbe6f2"
CYAN = "#28d7ff"
VIOLET = "#8f67ff"
PINK = "#ff4f87"
AMBER = "#ffbf5a"
GREEN = "#43e6a0"
RED = "#ff6075"


def _style(fig: go.Figure, height: int = 380, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=35, b=18),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#101925", font_color="#f6f8fb"),
        legend=dict(orientation="h", y=1.08, x=0),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def breakout_radar(board: pd.DataFrame) -> go.Figure:
    work = board.copy()
    work["bubble"] = np.clip(np.abs(work["6h growth"]) + 35.0, 18.0, 230.0)
    fig = px.scatter(
        work,
        x="Intensity", y="6h probability", size="bubble", color="Alert",
        hover_name="Topic", text="Stage",
        hover_data={"Confidence": ":.0f", "Authenticity": ":.0f", "False-hype risk": ":.0f", "ETA": True, "bubble": False},
        range_x=[0, 100], range_y=[0, 100], size_max=54,
        color_discrete_map={"VIRAL ALERT": RED, "WATCH": AMBER, "NO ALERT": GREEN},
    )
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.add_hline(y=72, line_dash="dot", line_color="rgba(255,255,255,.20)")
    fig.add_vline(x=63, line_dash="dot", line_color="rgba(255,255,255,.20)")
    return _style(fig, 465, legend_title_text="")


def signal_river(features: pd.DataFrame, topic_ids: list[str]) -> go.Figure:
    river = features[features["topic_id"].astype(str).isin([str(x) for x in topic_ids])].copy()
    fig = px.line(river, x="timestamp", y="mentions", color="topic_label", line_shape="spline")
    fig.update_traces(line_width=2.2)
    return _style(fig, 320, legend_title_text="")


def momentum_quadrant(history: pd.DataFrame) -> go.Figure:
    recent = history.sort_values("timestamp").tail(36).copy()
    recent["size"] = np.clip(recent["mentions"], 1, None)
    fig = px.scatter(
        recent, x="mention_growth_rate", y="acceleration", size="size", color="momentum_score",
        color_continuous_scale="Turbo", hover_data=["timestamp", "mentions", "share_ratio", "unique_user_growth"],
        labels={"mention_growth_rate": "Mention growth", "acceleration": "Acceleration", "momentum_score": "Intensity"},
        size_max=30,
    )
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,.18)")
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,.18)")
    return _style(fig, 355)


def signal_timeline(history: pd.DataFrame) -> go.Figure:
    recent = history.sort_values("timestamp").tail(48)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=recent["timestamp"], y=recent["mentions"], name="Mentions", mode="lines", line=dict(color=CYAN, width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=recent["timestamp"], y=100 * recent["mention_growth_rate"], name="Growth %", mode="lines", line=dict(color=VIOLET, width=1.8)), secondary_y=True)
    fig.add_trace(go.Scatter(x=recent["timestamp"], y=100 * recent["share_ratio"], name="Share ratio %", mode="lines", line=dict(color=PINK, width=1.5, dash="dot")), secondary_y=True)
    fig.update_yaxes(title_text="Mentions / window", secondary_y=False)
    fig.update_yaxes(title_text="Growth / share (%)", secondary_y=True)
    return _style(fig, 390, hovermode="x unified")


def viral_dna_radar(dna: ViralDNA) -> go.Figure:
    values = list(dna.as_dict().values())
    names = list(dna.as_dict().keys())
    values_closed = values + [values[0]]
    names_closed = names + [names[0]]
    fig = go.Figure(go.Scatterpolar(r=values_closed, theta=names_closed, fill="toself", line=dict(color=CYAN, width=2), fillcolor="rgba(40,215,255,.13)", name="Viral DNA"))
    fig.update_layout(polar=dict(bgcolor=BG, radialaxis=dict(range=[0,100], gridcolor=GRID, tickfont=dict(size=9)), angularaxis=dict(gridcolor=GRID)), showlegend=False)
    return _style(fig, 330)


def false_hype_chart(components: dict[str, float]) -> go.Figure:
    df = pd.DataFrame({"Signal": list(components.keys()), "Risk": list(components.values())}).sort_values("Risk")
    fig = px.bar(df, x="Risk", y="Signal", orientation="h", text=df["Risk"].map(lambda x: f"{x:.0f}"), range_x=[0,100])
    fig.update_traces(marker_color=AMBER, textposition="outside")
    return _style(fig, 360, xaxis_title="Risk contribution (0–100)", yaxis_title=None)


def why_now_chart(impacts: pd.DataFrame) -> go.Figure:
    work = impacts.head(10).copy()
    work["Signal"] = work["feature"].str.replace("_", " ").str.title()
    work = work.sort_values("impact")
    fig = go.Figure(go.Bar(x=work["impact"], y=work["Signal"], orientation="h", marker_color=[GREEN if x >= 0 else RED for x in work["impact"]], text=[f"{x:+.3f}" for x in work["impact"]], textposition="outside"))
    fig.add_vline(x=0, line_color="rgba(255,255,255,.18)")
    return _style(fig, 400, xaxis_title="Local effect on breakout probability", yaxis_title=None)


def forecast_cone(history: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    recent = history.sort_values("timestamp").tail(42)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["timestamp"], y=recent["mentions"], mode="lines+markers", name="Observed", line=dict(color=CYAN, width=2.4), marker=dict(size=4)))
    if not forecast.empty:
        last_x = recent["timestamp"].iloc[-1]
        last_y = recent["mentions"].iloc[-1]
        x = [last_x] + forecast["timestamp"].tolist()
        y = [last_y] + forecast["forecast_mentions"].tolist()
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Forecast", line=dict(color=VIOLET, width=2.5, dash="dash")))
        x_band = forecast["timestamp"].tolist() + forecast["timestamp"].tolist()[::-1]
        y_band = forecast["upper"].tolist() + forecast["lower"].tolist()[::-1]
        fig.add_trace(go.Scatter(x=x_band, y=y_band, fill="toself", fillcolor="rgba(143,103,255,.14)", line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name="Forecast uncertainty"))
    return _style(fig, 420, hovermode="x unified", yaxis_title="Mentions / hour")


def probability_band_chart(bands: list[ProbabilityBand]) -> go.Figure:
    hs = [b.horizon for b in bands]
    p = [100*b.probability for b in bands]
    low = [100*b.low for b in bands]
    high = [100*b.high for b in bands]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hs+hs[::-1], y=high+low[::-1], fill="toself", fillcolor="rgba(40,215,255,.12)", line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", name="Model range"))
    fig.add_trace(go.Scatter(x=hs, y=p, mode="lines+markers+text", text=[f"{x:.0f}%" for x in p], textposition="top center", name="Ensemble", line=dict(color=CYAN, width=2.8), marker=dict(size=8)))
    fig.update_xaxes(tickmode="array", tickvals=hs, ticktext=[f"{h}h" for h in hs])
    fig.update_yaxes(range=[0,100])
    return _style(fig, 350, xaxis_title="Forecast horizon", yaxis_title="Breakout probability", hovermode="x")


def growth_horizon_chart(growth: dict[int, float]) -> go.Figure:
    df = pd.DataFrame({"Horizon": [f"{h}h" for h in sorted(growth)], "Growth": [100*growth[h] for h in sorted(growth)]})
    fig = px.bar(df, x="Horizon", y="Growth", text=df["Growth"].map(lambda x:f"{x:+.0f}%"))
    fig.update_traces(marker_color=VIOLET, textposition="outside")
    fig.add_hline(y=0, line_color="rgba(255,255,255,.18)")
    return _style(fig, 340, yaxis_title="Expected mention growth", xaxis_title=None)


def model_member_chart(member_probabilities: dict[int, dict[str, float]], deep_probability: float | None = None) -> go.Figure:
    rows = []
    for horizon, members in sorted(member_probabilities.items()):
        for name, value in members.items():
            rows.append({"Horizon": f"{horizon}h", "Model": name.replace("_", " ").title(), "Probability": 100*value})
    if deep_probability is not None:
        rows.append({"Horizon":"6h", "Model":"GRU Temporal", "Probability":100*deep_probability})
    df = pd.DataFrame(rows)
    fig = px.bar(df, x="Horizon", y="Probability", color="Model", barmode="group", range_y=[0,100])
    return _style(fig, 350, legend_title_text="", yaxis_title="Member probability")


def whatif_waterfall(current: float, simulated: float) -> go.Figure:
    current_pct = 100*current
    simulated_pct = 100*simulated
    delta = simulated_pct-current_pct
    fig = go.Figure(go.Waterfall(
        x=["Current", "Scenario impact", "Simulated"],
        y=[current_pct, delta, simulated_pct],
        measure=["absolute", "relative", "total"],
        text=[f"{current_pct:.0f}%", f"{delta:+.0f}pp", f"{simulated_pct:.0f}%"],
        textposition="outside",
        connector={"line":{"color":"rgba(255,255,255,.18)"}},
    ))
    fig.update_yaxes(range=[0, max(105, simulated_pct+15)])
    return _style(fig, 300, yaxis_title="6h viral probability")


def spread_sankey(report) -> go.Figure | None:
    table = report.platform_table.reset_index(drop=True)
    if len(table) < 2:
        return None
    labels = table["platform"].astype(str).tolist()
    idx = {p:i for i,p in enumerate(labels)}
    sources, targets, values, custom = [], [], [], []
    for _, edge in report.edges.iterrows():
        sources.append(idx[str(edge["source"])])
        targets.append(idx[str(edge["target"])])
        target_total = float(table.loc[table["platform"].astype(str)==str(edge["target"]), "total_mentions"].iloc[0])
        values.append(max(1.0, target_total))
        custom.append(f"+{float(edge['lag_hours']):.1f}h")
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, pad=26, thickness=18, color="rgba(40,215,255,.72)", line=dict(color="rgba(255,255,255,.16)", width=.5)),
        link=dict(source=sources, target=targets, value=values, customdata=custom, color="rgba(143,103,255,.18)", hovertemplate="%{source.label} → %{target.label}<br>Adoption lag %{customdata}<extra></extra>"),
    ))
    return _style(fig, 390)


def platform_lag_chart(report) -> go.Figure:
    df = report.platform_table.sort_values("lag_hours", ascending=False)
    fig = px.bar(df, x="lag_hours", y="platform", orientation="h", text=df["lag_hours"].map(lambda x:f"+{x:.1f}h"))
    fig.update_traces(marker_color=CYAN, textposition="outside")
    return _style(fig, 330, xaxis_title="Hours after origin platform", yaxis_title=None)


def platform_share_donut(report) -> go.Figure:
    df = report.platform_table.copy()
    fig = go.Figure(go.Pie(labels=df["platform"], values=df["current_mentions"], hole=.68, textinfo="label+percent"))
    fig.update_traces(marker=dict(line=dict(color="#071018", width=2)))
    fig.add_annotation(text=f"Entropy<br><b>{report.normalized_entropy:.0%}</b>", x=.5, y=.5, showarrow=False, font=dict(size=14, color=TEXT))
    return _style(fig, 330, showlegend=False)


def platform_activity_heatmap(normalized: pd.DataFrame, topic_id: str) -> go.Figure:
    work = normalized[normalized["topic_id"].astype(str)==str(topic_id)].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.floor("1h")
    pivot = work.pivot_table(index="platform", columns="timestamp", values="mentions", aggfunc="sum", fill_value=0)
    pivot = pivot.iloc[:, -48:]
    fig = px.imshow(np.log1p(pivot), x=pivot.columns, y=pivot.index, aspect="auto", color_continuous_scale="Turbo", labels={"color":"log mentions"})
    return _style(fig, 330, xaxis_title="Time", yaxis_title=None)


def anomaly_timeline(history: pd.DataFrame) -> go.Figure:
    recent = history.sort_values("timestamp").tail(60)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["timestamp"], y=recent["z_score"], name="Z-score", line=dict(color=PINK, width=2.2), fill="tozeroy", fillcolor="rgba(255,79,135,.08)"))
    fig.add_hline(y=2.0, line_dash="dot", line_color=AMBER, annotation_text="unusual activity")
    fig.add_hline(y=0, line_color="rgba(255,255,255,.15)")
    return _style(fig, 310, yaxis_title="Activity anomaly (σ)")


def backtest_lead_chart(summary: pd.DataFrame) -> go.Figure:
    work = summary[summary["event_type"]=="Sustained breakout"].copy()
    if work.empty:
        return _style(go.Figure(), 300)
    long = work[["topic_label","watch_lead_hours","alert_lead_hours"]].melt("topic_label", var_name="Signal", value_name="Lead hours").dropna()
    long["Signal"] = long["Signal"].map({"watch_lead_hours":"WATCH", "alert_lead_hours":"VIRAL ALERT"})
    fig = px.bar(long, x="topic_label", y="Lead hours", color="Signal", barmode="group")
    return _style(fig, 350, xaxis_title=None, yaxis_title="Hours before observed breakout", legend_title_text="")


def replay_timeline(timeline: pd.DataFrame, event, watch_time=None, alert_time=None) -> go.Figure:
    tl = timeline.sort_values("timestamp")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=tl["timestamp"], y=tl["mentions"], name="Observed mentions", line=dict(color=CYAN, width=2.3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=tl["timestamp"], y=100*tl["probability_6h"], name="6h probability", line=dict(color=VIOLET, width=1.8, dash="dot")), secondary_y=True)
    fig.add_trace(go.Scatter(x=tl["timestamp"], y=tl["momentum"], name="Trend intensity", line=dict(color=PINK, width=1.4)), secondary_y=True)
    def marker(when, color, label, dash="solid"):
        if when is None or pd.isna(when): return
        when = pd.Timestamp(when).to_pydatetime()
        fig.add_shape(type="line", x0=when, x1=when, xref="x", y0=0, y1=1, yref="paper", line=dict(color=color,width=2,dash=dash))
        fig.add_annotation(x=when,y=1.03,xref="x",yref="paper",text=label,showarrow=False,font=dict(color=color,size=10))
    marker(event, RED, "Observed breakout")
    marker(watch_time, AMBER, "First WATCH", "dash")
    marker(alert_time, GREEN, "First VIRAL ALERT", "dash")
    fig.update_yaxes(title_text="Mentions", secondary_y=False)
    fig.update_yaxes(title_text="Probability / intensity", range=[0,100], secondary_y=True)
    return _style(fig, 430, hovermode="x unified")


def model_metrics_chart(metrics: dict) -> go.Figure:
    rows=[]
    for h, vals in metrics.get("horizons",{}).items():
        for metric in ["roc_auc","pr_auc","f1"]:
            rows.append({"Horizon":f"{h}h","Metric":metric.upper().replace("_","-"),"Score":vals.get(metric,0)})
    df=pd.DataFrame(rows)
    fig=px.line(df,x="Horizon",y="Score",color="Metric",markers=True,range_y=[0,1])
    return _style(fig, 340, legend_title_text="")


def error_metrics_chart(metrics: dict) -> go.Figure:
    rows=[]
    for h, vals in metrics.get("horizons",{}).items():
        rows.append({"Horizon":f"{h}h","Brier":vals.get("brier",0),"Growth MAE":vals.get("growth_mae",0)})
    df=pd.DataFrame(rows)
    fig=make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(x=df["Horizon"],y=df["Brier"],name="Brier ↓",marker_color=CYAN),secondary_y=False)
    fig.add_trace(go.Scatter(x=df["Horizon"],y=df["Growth MAE"],name="Growth MAE ↓",mode="lines+markers",line=dict(color=AMBER,width=2)),secondary_y=True)
    return _style(fig, 340)


def model_weight_chart(bundle, horizon: int = 6) -> go.Figure:
    weights=bundle.classifiers[horizon]["weights"]
    df=pd.DataFrame({"Model":[k.replace("_"," ").title() for k in weights],"Validation weight":[100*v for v in weights.values()]})
    fig=px.bar(df,x="Model",y="Validation weight",text=df["Validation weight"].map(lambda x:f"{x:.0f}%"))
    fig.update_traces(marker_color=VIOLET,textposition="outside")
    return _style(fig, 300, yaxis_title="Ensemble weight", xaxis_title=None)


def data_coverage_heatmap(normalized: pd.DataFrame) -> go.Figure:
    pivot=normalized.pivot_table(index="topic_label",columns="platform",values="mentions",aggfunc="sum",fill_value=0)
    fig=px.imshow(np.log1p(pivot),aspect="auto",color_continuous_scale="Turbo",labels={"color":"log mentions"})
    return _style(fig, 360, xaxis_title="Platform", yaxis_title="Topic")


def global_feature_importance(bundle, horizon: int = 6, top_n: int = 15) -> go.Figure:
    pipe = bundle.classifiers[horizon]["models"]["random_forest"]
    model = pipe.named_steps["model"] if hasattr(pipe, "named_steps") else pipe
    values = getattr(model, "feature_importances_", np.zeros(len(bundle.model_features)))
    df = pd.DataFrame({"Feature": bundle.model_features, "Importance": values}).nlargest(top_n, "Importance").sort_values("Importance")
    fig = px.bar(df, x="Importance", y="Feature", orientation="h")
    fig.update_traces(marker_color=CYAN)
    return _style(fig, 420, yaxis_title=None)
