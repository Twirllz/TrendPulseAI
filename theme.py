from __future__ import annotations

import streamlit as st


CSS = r"""
<style>
:root {
  --tp-bg:#05080e; --tp-panel:#0a111b; --tp-panel2:#0d1622; --tp-line:rgba(255,255,255,.075);
  --tp-text:#f4f7fb; --tp-muted:#8d9aad; --tp-cyan:#28d7ff; --tp-violet:#8f67ff;
  --tp-pink:#ff4f87; --tp-amber:#ffbf5a; --tp-green:#43e6a0; --tp-red:#ff6075;
}
html, body, [class*="css"] { font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.stApp {
  background:
    radial-gradient(circle at 15% -10%, rgba(40,215,255,.13), transparent 31%),
    radial-gradient(circle at 88% 0%, rgba(143,103,255,.15), transparent 30%),
    radial-gradient(circle at 50% 100%, rgba(255,79,135,.06), transparent 32%),
    #05080e;
  color:var(--tp-text);
}
.block-container {max-width:1560px; padding-top:1.05rem; padding-bottom:3rem;}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none !important;}
header[data-testid="stHeader"] {background:transparent;}
footer {visibility:hidden;}

.tp-shell {position:relative; overflow:hidden; padding:1.2rem 1.35rem 1.15rem; border:1px solid var(--tp-line); border-radius:24px; background:linear-gradient(135deg,rgba(13,22,34,.92),rgba(7,12,20,.88)); box-shadow:0 28px 80px rgba(0,0,0,.34); margin-bottom:.85rem;}
.tp-shell:before {content:""; position:absolute; width:260px; height:260px; right:-80px; top:-120px; border-radius:50%; background:radial-gradient(circle,rgba(40,215,255,.17),transparent 64%); pointer-events:none;}
.tp-brandrow {display:flex; align-items:center; gap:.75rem; flex-wrap:wrap;}
.tp-logo {display:inline-flex; align-items:center; justify-content:center; width:42px; height:42px; border-radius:13px; background:linear-gradient(135deg,#28d7ff,#8f67ff 55%,#ff4f87); font-weight:950; color:white; box-shadow:0 0 34px rgba(40,215,255,.22);}
.tp-kicker {font-size:.69rem; letter-spacing:.17em; text-transform:uppercase; color:#7fe7ff; font-weight:800;}
.tp-title {font-size:2.22rem; line-height:1.02; font-weight:900; letter-spacing:-.048em; margin:.1rem 0 .25rem;}
.tp-sub {color:#9eacbd; max-width:1040px; font-size:.94rem; line-height:1.55;}
.tp-pill {display:inline-flex; align-items:center; gap:.34rem; margin:.72rem .35rem 0 0; padding:.28rem .62rem; border:1px solid rgba(255,255,255,.10); border-radius:999px; background:rgba(255,255,255,.035); color:#c9d5e2; font-size:.71rem;}
.tp-live {display:inline-block; width:7px; height:7px; border-radius:50%; background:#43e6a0; box-shadow:0 0 13px #43e6a0;}

/* top navigation as a pill dock */
div[role="radiogroup"] {gap:.38rem !important; flex-wrap:wrap; padding:.3rem; border:1px solid var(--tp-line); border-radius:17px; background:rgba(9,15,24,.72); margin-bottom:.55rem;}
div[role="radiogroup"] label {border:1px solid transparent; border-radius:12px; padding:.32rem .45rem; transition:.18s ease;}
div[role="radiogroup"] label:hover {border-color:rgba(40,215,255,.20); background:rgba(40,215,255,.045);}

.tp-kpi {min-height:124px; border-radius:19px; padding:.95rem 1rem; background:linear-gradient(150deg,rgba(13,22,34,.95),rgba(8,13,21,.92)); border:1px solid var(--tp-line); box-shadow:inset 0 1px rgba(255,255,255,.025), 0 12px 35px rgba(0,0,0,.13);}
.tp-kpi-label {color:#8190a4; text-transform:uppercase; letter-spacing:.115em; font-size:.65rem; font-weight:750;}
.tp-kpi-value {font-size:1.58rem; font-weight:900; letter-spacing:-.035em; margin:.34rem 0 .18rem;}
.tp-kpi-sub {font-size:.73rem; color:#7f8fa3; line-height:1.35;}
.tp-accent-cyan {color:#59e2ff}.tp-accent-green{color:#5bf0ad}.tp-accent-amber{color:#ffd072}.tp-accent-red{color:#ff7890}.tp-accent-violet{color:#ad92ff}

.tp-section {display:flex; align-items:flex-end; justify-content:space-between; gap:1rem; margin:1.15rem 0 .55rem;}
.tp-section h3 {font-size:1.08rem; margin:0; letter-spacing:-.015em;}
.tp-section p {color:#75869b; font-size:.73rem; margin:0; text-align:right;}

.tp-alert {border-radius:19px; padding:1rem 1.08rem; margin:.55rem 0 .9rem; border:1px solid var(--tp-line); position:relative; overflow:hidden;}
.tp-alert.high {background:linear-gradient(95deg,rgba(255,79,135,.15),rgba(255,96,117,.035)); border-color:rgba(255,96,117,.34);}
.tp-alert.watch {background:linear-gradient(95deg,rgba(255,191,90,.13),rgba(255,191,90,.025)); border-color:rgba(255,191,90,.28);}
.tp-alert.none {background:linear-gradient(95deg,rgba(67,230,160,.10),rgba(67,230,160,.018)); border-color:rgba(67,230,160,.23);}
.tp-alert-title {font-size:1rem; font-weight:900;}.tp-alert-copy{color:#aebac8;font-size:.84rem;margin-top:.22rem;line-height:1.45}

.tp-lifecycle {display:grid; grid-template-columns:repeat(6,1fr); gap:7px; margin:.45rem 0 .85rem;}
.tp-stage {position:relative; padding:.66rem .3rem; border-radius:12px; text-align:center; color:#66778c; font-size:.71rem; font-weight:800; background:rgba(255,255,255,.021); border:1px solid rgba(255,255,255,.06);}
.tp-stage.active {color:white; border-color:rgba(40,215,255,.42); background:linear-gradient(135deg,rgba(40,215,255,.13),rgba(143,103,255,.15)); box-shadow:0 0 24px rgba(40,215,255,.07);}
.tp-stage.active:after{content:"";position:absolute;bottom:-2px;left:20%;right:20%;height:2px;background:linear-gradient(90deg,#28d7ff,#8f67ff);border-radius:99px;}

.tp-dna {padding:.94rem 1rem; border-radius:18px; border:1px solid var(--tp-line); background:rgba(9,15,24,.68);}
.tp-dna-row {display:grid; grid-template-columns:112px 1fr 38px; gap:.7rem; align-items:center; margin:.54rem 0;}
.tp-dna-name{font-size:.76rem;color:#a9b7c6;font-weight:720}.tp-dna-score{font-size:.72rem;color:#dce7f3;text-align:right;font-weight:850}
.tp-bar{height:7px;border-radius:99px;background:rgba(255,255,255,.065);overflow:hidden}.tp-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#28d7ff,#8f67ff 64%,#ff4f87);box-shadow:0 0 12px rgba(40,215,255,.18)}

.tp-plan {border-radius:20px; border:1px solid rgba(40,215,255,.22); background:linear-gradient(135deg,rgba(40,215,255,.075),rgba(143,103,255,.075),rgba(9,15,24,.88)); padding:1rem 1.08rem;}
.tp-plan-status{font-size:.67rem;letter-spacing:.15em;text-transform:uppercase;color:#70e5ff;font-weight:850}.tp-plan-title{font-size:1.18rem;font-weight:900;margin:.22rem 0 .45rem}.tp-plan-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:.55rem}.tp-plan-cell{padding:.68rem;border-radius:12px;background:rgba(255,255,255,.027);border:1px solid rgba(255,255,255,.055)}.tp-plan-cell b{display:block;font-size:.65rem;color:#75879b;text-transform:uppercase;letter-spacing:.09em;margin-bottom:.22rem}.tp-plan-cell span{font-size:.81rem;color:#dce6f1;font-weight:700}
.tp-action {border-left:2px solid #28d7ff; padding:.62rem .78rem; margin:.45rem 0; background:rgba(255,255,255,.022); border-radius:0 11px 11px 0;}.tp-action b{font-size:.82rem}.tp-action small{display:block;color:#7f90a4;line-height:1.35;margin-top:.15rem}

.tp-callout {padding:.88rem 1rem;border-radius:16px;border:1px solid var(--tp-line);background:rgba(255,255,255,.022);color:#aebcca;font-size:.84rem;line-height:1.5}.tp-callout strong{color:#f4f7fb}
.tp-driver {font-size:1.08rem;font-weight:850;line-height:1.45;padding:.8rem 0;color:#f1f6fb}.tp-driver span{color:#5ce5ff}
.tp-foot {color:#5f7188;font-size:.68rem;text-align:center;margin-top:1.4rem;padding-top:.8rem;border-top:1px solid rgba(255,255,255,.05)}

[data-testid="stMetric"] {background:rgba(9,15,24,.68);border:1px solid var(--tp-line);padding:.65rem .8rem;border-radius:15px;}
[data-testid="stDataFrame"] {border:1px solid var(--tp-line);border-radius:15px;overflow:hidden;}
[data-testid="stExpander"] {border:1px solid var(--tp-line);border-radius:15px;background:rgba(9,15,24,.45);}
.stButton > button, .stDownloadButton > button {border-radius:12px;border:1px solid rgba(40,215,255,.2);background:rgba(40,215,255,.055);}
@media(max-width:900px){.tp-lifecycle{grid-template-columns:repeat(3,1fr)}.tp-plan-grid{grid-template-columns:1fr}.tp-title{font-size:1.8rem}}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
