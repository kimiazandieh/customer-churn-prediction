"""Local Streamlit decision support for the IBM sample."""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import CATS, NUM, load, validate
from src.explain import explain
from src.policy import score

st.set_page_config(page_title="Retention | Telco", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:3.2rem;max-width:1360px}
[data-testid="stMetric"]{border:1px solid #d6e3e6;border-radius:14px;padding:14px 19px}
[data-testid="stMetricValue"]{color:#118379;font-weight:650}
h1,h2,h3{letter-spacing:-.035em}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def resources(version: int):
    return joblib.load("models/churn.joblib"), load("test")


def metrics(items: dict) -> None:
    for col, (label, v) in zip(st.columns(len(items)), items.items()):
        col.metric(label, v)


def chart(fig) -> None:
    fig.update_layout(
        height=335,
        margin={"l": 8, "r": 15, "t": 12, "b": 12},
        font_size=14,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


path = Path("models/churn.joblib")
if not path.exists() or not Path("data/processed/test.csv").exists():
    st.info(
        "Run python -m src.data and python -m scripts.train from the repository root."
    )
    st.stop()
bundle, (x, y) = resources(path.stat().st_mtime_ns)
p = score(bundle, x)
st.caption(
    "TELCO    /    CUSTOMER INTELLIGENCE                                         •    IBM SAMPLE"
)
st.title("Retention workspace")
section = st.radio(
    "View",
    ["Portfolio", "Model evidence", "Account review", "Batch scoring"],
    horizontal=True,
    label_visibility="collapsed",
)
if section == "Portfolio":
    st.subheader("Where is revenue exposed?")
    st.caption("Held-out accounts  ·  One month of exposure  ·  USD scenario")
    metrics(
        {
            "Accounts": f"{len(x):,}",
            "Observed churn": f"{y.mean():.1%}",
            "Revenue at risk": f"${p.monthly_at_risk.sum():,.0f}",
            "Proposed contacts": f"{p.contact.sum():,}",
        }
    )
    left, right = st.columns([1.2, 1])
    with left:
        key = st.selectbox(
            "Observed churn by",
            ["Contract", "InternetService", "PaymentMethod", "TechSupport", "Partner"],
        )
        g = y.groupby(x[key]).agg(["mean", "size"]).sort_values("mean")
        fig = px.bar(
            g,
            x="mean",
            y=g.index,
            orientation="h",
            text_auto=".1%",
            hover_data=["size"],
            color_discrete_sequence=["#117f79"],
        )
        fig.update_traces(textposition="outside", textangle=0)
        fig.update_xaxes(tickformat=".0%", range=[0, g["mean"].max() * 1.2], title=None)
        fig.update_yaxes(title=None)
        chart(fig)
    with right:
        s = st.select_slider(
            "Assumed share saved among would-be churners",
            options=[5, 10, 20, 30],
            value=20,
            format_func=lambda n: f"{n}%",
        )
        plans = pd.read_csv("reports/scenarios.csv")
        plans = plans[plans.save == s / 100]
        fig = px.bar(
            plans,
            x="strategy",
            y="label_based_net",
            text_auto="$,.0f",
            color="strategy",
            color_discrete_sequence=["#95a9b8", "#95a9b8", "#95a9b8", "#e57542"],
        )
        fig.update_xaxes(title=None)
        fig.update_yaxes(title="Simulated net contribution ($)")
        chart(fig)
    st.info(
        "Pilot onboarding support for new monthly subscribers. Keep a randomized control group. The simulation holds targeting fixed at $8 per contact, six months and a 60% margin. No intervention was observed."
    )
if section == "Model evidence":
    test = json.loads(Path("reports/test.json").read_text())
    st.subheader(f"{bundle['name']}  /  Test performance")
    metrics({k: f"{test[k]:.3f}" for k in ["roc_auc", "ap", "log_loss", "brier"]})
    st.dataframe(
        pd.read_csv("reports/comparison.csv").sort_values("cv_ap", ascending=False),
        hide_index=True,
        use_container_width=True,
    )
    st.image("reports/figures/performance.png", use_container_width=True)
    st.image("reports/figures/importance.png", use_container_width=True)
    st.caption(
        "SHAP measures raw model contributions. Permutation measures ranking loss. Neither identifies a causal effect."
    )
if section == "Account review":
    st.subheader("Review an account")
    row = st.number_input("Start from held-out row", 1, len(x), 1)
    seed = x.iloc[row - 1]
    fields = {}
    with st.expander("Edit service and billing details"):
        cols = st.columns(3)
        for i, (k, opts) in enumerate(CATS.items()):
            fields[k] = cols[i % 3].selectbox(
                k, opts, index=opts.index(seed[k]), key=f"{row}-{k}"
            )
        fields["SeniorCitizen"] = cols[0].selectbox(
            "SeniorCitizen", [0, 1], index=int(seed.SeniorCitizen), key=f"{row}-senior"
        )
        for i, k in enumerate(NUM):
            fields[k] = cols[i].number_input(
                k, 0.0, value=float(seed[k]), key=f"{row}-{k}"
            )
    try:
        sample = validate(pd.DataFrame([fields]))
        result = score(bundle, sample).iloc[0]
        metrics(
            {
                "Churn probability": f"{result.probability:.1%}",
                "Risk": result.risk,
                "Expected net": f"${result.expected_net:,.2f}",
            }
        )
        if result.contact:
            st.success(
                "Propose an onboarding check-in."
                if fields["tenure"] <= 6
                else "Review service issues and offer a voluntary plan consultation."
            )
        else:
            st.info("Keep standard support. No paid outreach under this scenario.")
        sv, base = explain(bundle, sample)
        c = sv.iloc[0].sort_values(key=abs).tail(9)
        chart(
            px.bar(
                x=c,
                y=c.index,
                orientation="h",
                color=c > 0,
                color_discrete_map={True: "#e57542", False: "#117f79"},
                labels={"x": "SHAP contribution", "y": ""},
            )
        )
        st.caption(
            f"Top nine contributions before calibration. Positive values raise the raw score. Baseline {base[0]:.3f}."
        )
    except ValueError as error:
        st.warning(str(error))
if section == "Batch scoring":
    st.subheader("Score a customer file")
    st.write(
        "Use the 19 predictor columns. A unique customerID is optional. Churn is ignored. Use only authorized data on a trusted local machine."
    )
    st.download_button(
        "Get CSV headers", x.head(0).to_csv(index=False), "template.csv", "text/csv"
    )
    upload = st.file_uploader("Choose CSV", type="csv")
    if upload:
        try:
            scored = score(bundle, pd.read_csv(upload)).sort_values("priority")
            st.dataframe(scored.head(100), hide_index=True, use_container_width=True)
            st.download_button(
                "Download predictions",
                scored.to_csv(index=False),
                "predictions.csv",
                "text/csv",
            )
        except (ValueError, TypeError) as error:
            st.error(str(error))
