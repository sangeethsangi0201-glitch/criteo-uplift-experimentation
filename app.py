import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Criteo Causal Uplift & Incrementality Engine", page_icon="📈", layout="wide")

st.markdown("""
<style>
.kpi-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    padding: 18px; border-radius: 12px; color: white;
    border-left: 5px solid #38bdf8; box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}
.kpi-title { font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-value { font-size: 1.75rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def generate_criteo_uplift_data(n_samples=6000, seed=42):
    rng = np.random.default_rng(seed)
    f0 = rng.normal(21.5, 4.2, n_samples)
    f1 = rng.normal(10.3, 1.8, n_samples)
    f2 = rng.normal(8.4, 1.1, n_samples)
    f3 = rng.exponential(2.5, n_samples)
    f4 = rng.normal(11.0, 2.0, n_samples)
    exposure = rng.binomial(1, 0.85, n_samples)
    treatment = rng.binomial(1, 0.85, n_samples)

    # True heterogeneous treatment effect (CATE) based on behavioral features
    base_logit = -5.2 + 0.08 * (f0 - 21.5) - 0.15 * (f3 - 2.5) + 0.12 * (f2 - 8.4)
    cate_effect = (
        0.95 * ((f0 > 20.0) & (f3 < 3.0)).astype(float)
        - 0.65 * (f3 > 5.0).astype(float)  # Sleeping dogs
        + 0.35 * (f2 > 8.8).astype(float)
    )
    prob_y0 = 1 / (1 + np.exp(-base_logit))
    prob_y1 = 1 / (1 + np.exp(-(base_logit + cate_effect)))

    y0 = rng.binomial(1, prob_y0)
    y1 = rng.binomial(1, prob_y1)
    conversion = np.where(treatment == 1, y1, y0)
    visit = np.clip(conversion + rng.binomial(1, np.where(treatment == 1, 0.052, 0.038)), 0, 1)

    df = pd.DataFrame({
        "f0_recency": np.round(f0, 2),
        "f1_frequency": np.round(f1, 2),
        "f2_intent_score": np.round(f2, 2),
        "f3_ad_fatigue": np.round(f3, 2),
        "f4_session_depth": np.round(f4, 2),
        "treatment": treatment,
        "exposure": exposure,
        "visit": visit,
        "conversion": conversion,
    })

    # Two-Model (T-Learner) Uplift Estimation
    features = ["f0_recency", "f1_frequency", "f2_intent_score", "f3_ad_fatigue", "f4_session_depth"]
    X_t = df[df["treatment"] == 1][features]
    y_t = df[df["treatment"] == 1]["conversion"]
    X_c = df[df["treatment"] == 0][features]
    y_c = df[df["treatment"] == 0]["conversion"]

    model_t = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=seed).fit(X_t, y_t)
    model_c = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=seed).fit(X_c, y_c)

    df["p_treat"] = model_t.predict_proba(df[features])[:, 1]
    df["p_control"] = model_c.predict_proba(df[features])[:, 1]
    df["uplift_score"] = df["p_treat"] - df["p_control"]

    def classify_quadrant(row):
        if row["uplift_score"] >= 0.015:
            return "Persuadables (High Lift)"
        elif row["uplift_score"] <= -0.01:
            return "Sleeping Dogs (Negative Lift)"
        elif row["p_control"] >= 0.025:
            return "Sure Things (Organic)"
        else:
            return "Lost Causes (Low Intent)"

    df["segment"] = df.apply(classify_quadrant, axis=1)
    return df

df = generate_criteo_uplift_data()

st.title("📈 Criteo Causal Uplift & Incrementality Engine")
st.caption("T-Learner Heterogeneous Treatment Effect (CATE) Modeling • Qini Curve Evaluation • Ad Budget ROI Optimizer")

# Sidebar Simulator Controls
st.sidebar.header("🎯 Campaign Targeting Controls")
top_pct = st.sidebar.slider("Target Top % Highest-Uplift Users", min_value=10, max_value=100, value=45, step=5)
cost_per_impression = st.sidebar.number_input("Ad Cost per Targeted User ($)", min_value=0.05, max_value=5.00, value=0.35, step=0.05)
revenue_per_conv = st.sidebar.number_input("Revenue per Incremental Conversion ($)", min_value=10.0, max_value=500.0, value=85.0, step=5.0)

df_sorted = df.sort_values("uplift_score", ascending=False).reset_index(drop=True)
cutoff_idx = int(len(df_sorted) * (top_pct / 100.0))
targeted = df_sorted.iloc[:cutoff_idx]

ate = df[df["treatment"] == 1]["conversion"].mean() - df[df["treatment"] == 0]["conversion"].mean()
targeted_uplift = targeted["uplift_score"].mean()
expected_inc_conv = targeted["uplift_score"].sum()
campaign_cost = len(targeted) * cost_per_impression
net_incremental_roi = (expected_inc_conv * revenue_per_conv) - campaign_cost

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="kpi-card"><div class="kpi-title">Overall ATE Lift</div><div class="kpi-value">+{ate*100:.2f}%</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="kpi-card"><div class="kpi-title">Targeted Cohort Lift</div><div class="kpi-value">+{targeted_uplift*100:.2f}%</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi-card"><div class="kpi-title">Incremental Conversions</div><div class="kpi-value">{expected_inc_conv:.0f}</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="kpi-card"><div class="kpi-title">Net Incremental Profit</div><div class="kpi-value">${net_incremental_roi:,.0f}</div></div>', unsafe_allow_html=True)

st.markdown("---")
tab1, tab2, tab3 = st.tabs(["📊 Uplift Segmentation & Qini Curve", "💰 Budget & ROI Simulator", "🗄️ Scored User Cohort"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        seg_counts = df["segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Users"]
        fig_seg = px.bar(
            seg_counts, x="Segment", y="Users", color="Segment",
            title="Causal Uplift Quadrant Distribution",
            color_discrete_sequence=["#10b981", "#3b82f6", "#64748b", "#ef4444"]
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    with col2:
        # Cumulative Qini Gain Curve
        df_sorted["cum_users_pct"] = (np.arange(1, len(df_sorted) + 1) / len(df_sorted)) * 100
        df_sorted["cum_model_gain"] = df_sorted["uplift_score"].cumsum()
        df_sorted["cum_random_gain"] = np.linspace(0, df_sorted["uplift_score"].sum(), len(df_sorted))

        fig_qini = go.Figure()
        fig_qini.add_trace(go.Scatter(x=df_sorted["cum_users_pct"], y=df_sorted["cum_model_gain"], name="T-Learner Uplift Model", line=dict(color="#10b981", width=3)))
        fig_qini.add_trace(go.Scatter(x=df_sorted["cum_users_pct"], y=df_sorted["cum_random_gain"], name="Random Targeting Baseline", line=dict(color="#94a3b8", dash="dash")))
        fig_qini.update_layout(title="Cumulative Incremental Gain (Qini) Curve", xaxis_title="% Population Targeted", yaxis_title="Cumulative Incremental Conversions")
        st.plotly_chart(fig_qini, use_container_width=True)

with tab2:
    deciles = []
    for pct in range(10, 105, 10):
        sub = df_sorted.iloc[:int(len(df_sorted) * pct / 100)]
        inc = sub["uplift_score"].sum()
        profit = (inc * revenue_per_conv) - (len(sub) * cost_per_impression)
        deciles.append({"Targeted %": pct, "Net Profit ($)": round(profit, 2), "Incremental Conversions": round(inc, 1)})
    dec_df = pd.DataFrame(deciles)
    fig_roi = px.line(dec_df, x="Targeted %", y="Net Profit ($)", markers=True, title="Net Incremental Profit Curve Across Targeting Thresholds")
    st.plotly_chart(fig_roi, use_container_width=True)
    st.dataframe(dec_df, use_container_width=True)

with tab3:
    st.subheader("Top Ranked Persuadable Users (Scored by CATE Uplift)")
    st.dataframe(df_sorted[["f0_recency", "f2_intent_score", "f3_ad_fatigue", "p_treat", "p_control", "uplift_score", "segment"]].head(50), use_container_width=True)
