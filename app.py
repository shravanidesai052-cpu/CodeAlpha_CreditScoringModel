import streamlit as st  # type: ignore[import-untyped]
import pandas as pd  # type: ignore[import-not-found]
import matplotlib.pyplot as plt  # type: ignore[import-not-found]
from pathlib import Path
from model_utils import train_and_evaluate,predict_one,get_feature_importance,fairness_report
from data_loader import load_german_credit

st.set_page_config(page_title="CrediWise | Credit Risk Lab",page_icon="◈",layout="wide")
st.markdown("""
<style>

/* ===== CREDIWISE VISUAL EFFECTS ===== */

/* Animated gradient background for hero */
.hero {
    background: linear-gradient(
        -45deg,
        #101d3b,
        #173d69,
        #176b78,
        #102e50
    );
    background-size: 300% 300%;
    animation: gradientMove 10s ease infinite;
    transition: all 0.4s ease;
}

@keyframes gradientMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* KPI cards hover animation */
.kpi {
    transition: transform 0.3s ease,
                box-shadow 0.3s ease,
                border-color 0.3s ease;
}

.kpi:hover {
    transform: translateY(-7px);
    box-shadow: 0 12px 28px rgba(23, 61, 105, 0.15);
    border-color: #38a6b5;
}

/* KPI number styling */
.kpi-value {
    transition: color 0.3s ease;
}

.kpi:hover .kpi-value {
    color: #087e8b;
}

/* Button hover effects */
div.stButton > button {
    transition: all 0.3s ease;
    box-shadow: 0 4px 12px rgba(23, 61, 105, 0.12);
}

div.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 22px rgba(23, 61, 105, 0.25);
    background: #087e8b;
    color: white;
}

/* Tab navigation effects */
.stTabs [data-baseweb="tab"] {
    transition: all 0.25s ease;
    border-radius: 8px 8px 0 0;
}

.stTabs [data-baseweb="tab"]:hover {
    background: rgba(23, 61, 105, 0.08);
    color: #087e8b;
}

/* Smooth chart and table containers */
[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stPlotlyChart"],
[data-testid="stImage"] {
    border-radius: 12px;
    transition: box-shadow 0.3s ease;
}

[data-testid="stDataFrame"]:hover,
[data-testid="stPlotlyChart"]:hover {
    box-shadow: 0 8px 22px rgba(23, 61, 105, 0.10);
}

/* Smooth appearance of dashboard sections */
[data-testid="stVerticalBlock"] {
    transition: opacity 0.3s ease;
}

/* Respect reduced-motion preferences */
@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(135deg,#f5f8fc,#edf3fb)}
.block-container{padding-top:1.5rem;max-width:1440px}
.hero{background:linear-gradient(115deg,#101d3b,#173d69 65%,#176b78);padding:28px 32px;border-radius:22px;color:white;margin-bottom:20px}
.hero h1{font-family:Manrope;font-size:2.2rem;color:white;margin:0}
.hero p{color:#dbeafe;margin:.4rem 0 0}
.kpi{background:white;border:1px solid #e2eaf4;border-radius:16px;padding:17px 19px;box-shadow:0 4px 18px #172c4d0a}
.kpi-label{color:#64748b;font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em}
.kpi-value{font-family:Manrope;font-size:1.65rem;font-weight:800;color:#14294b;margin-top:5px}
div.stButton>button{border-radius:11px;font-weight:700;background:#173d69;color:white;border:0}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>◈ CrediWise</h1><p>Credit Risk Intelligence · Model comparison · Explainability · Fairness audit</p></div>',unsafe_allow_html=True)
st.warning("Educational prototype only. Not for real lending decisions. Real deployment requires legal review, representative data, rigorous validation, fairness testing and human oversight.")
if "result" not in st.session_state: st.session_state.result=None
with st.sidebar:
    st.header("◈ Workspace")
    source=st.radio("Dataset",["Upload CSV","Sample demo data","UCI German Credit"])
    uploaded=st.file_uploader("Choose CSV",type="csv") if source=="Upload CSV" else None
    target=st.text_input("Target column","class" if source=="UCI German Credit" else "creditworthy")
    positive=st.text_input("Positive class value","1")
    prot=st.selectbox("Protected attribute for fairness audit",["(none)","age","sex","gender","marital_status"])
    train=st.button("Train & evaluate models",use_container_width=True)
try:
    if source=="Sample demo data":
        sample_path=Path(__file__).resolve().parent/"sample_credit_data.csv"
        df=pd.read_csv(sample_path)
    elif source=="Upload CSV": df=pd.read_csv(uploaded) if uploaded else None
    else: df=load_german_credit(); target="class"
except Exception as e: df=None; st.error(f"Could not load dataset: {e}")
if df is not None:
    a,b,c,d=st.columns(4)
    for col,label,val in zip([a,b,c,d],["Records","Columns","Missing cells","Duplicate rows"],[len(df),len(df.columns),int(df.isna().sum().sum()),int(df.duplicated().sum())]):
        col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{val:,}</div></div>',unsafe_allow_html=True)
    with st.expander("Preview dataset"): st.dataframe(df.head(15),use_container_width=True)
if train:
    if df is None: st.error("Select or upload a dataset first.")
    elif target not in df: st.error(f"Target '{target}' not found.")
    else:
        try: st.session_state.result=train_and_evaluate(df,target,positive,prot); st.success("Training complete.")
        except Exception as e: st.error(f"Training failed: {e}")
r=st.session_state.result
if r:
    m=r["metrics"]; best=m.iloc[0]
    st.subheader("Performance snapshot")
    cols=st.columns(4)
    for c,l,v in zip(cols,["Best model","ROC-AUC","F1-score","Accuracy"],[best["Model"],f'{best["ROC-AUC"]:.3f}',f'{best["F1-score"]:.3f}',f'{best["Accuracy"]:.3f}']):
        c.markdown(f'<div class="kpi"><div class="kpi-label">{l}</div><div class="kpi-value">{v}</div></div>',unsafe_allow_html=True)
    t1,t2,t3,t4,t5=st.tabs(["Model comparison","Applicant prediction","Explainability","Fairness audit","Data quality"])
    with t1:
        st.dataframe(m.style.format({x:"{:.3f}" for x in m.columns if x!="Model"}),use_container_width=True)
        fig,ax=plt.subplots(figsize=(9,4)); m.set_index("Model")[["Accuracy","Precision","Recall","F1-score","ROC-AUC"]].plot(kind="bar",ax=ax)
        ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.grid(axis="y",alpha=.2); st.pyplot(fig); plt.close(fig)
    with t2:
        model_name=st.selectbox("Choose model",list(r["models"]),index=list(r["models"]).index(r["best_name"]))
        values={}; cols=st.columns(3)
        for i,name in enumerate(r["feature_columns"]):
            s=df[name].dropna()
            with cols[i%3]:
                if pd.api.types.is_numeric_dtype(s):
                    default=float(s.median()); values[name]=st.number_input(name.replace("_"," ").title(),value=default)
                else: values[name]=st.selectbox(name.replace("_"," ").title(),s.astype(str).value_counts().index.tolist())
        
        if st.button("Assess applicant"):
            pred, prob = predict_one(r["models"][model_name], values)

            st.metric(
                "Estimated positive-class probability",
                f"{prob:.1%}"
            )

            if pred:
                st.success("Model predicts positive class.")
            else:
                st.warning("Model predicts negative class.")

            st.caption(
                "Model output only; not an approval or rejection."
            )

    with t3:
        imp=get_feature_importance(r["best_model"],r["X_test"],r["y_test"])
        st.dataframe(imp.head(20),use_container_width=True)
        fig,ax=plt.subplots(figsize=(8,4)); top=imp.head(15).sort_values("Importance")
        ax.barh(top.Feature,top.Importance); ax.set_xlabel("Permutation importance (ROC-AUC drop)"); st.pyplot(fig); plt.close(fig)
        st.caption("Importance indicates predictive reliance, not causation.")
    with t4:
        fr=fairness_report(r)
        if fr is None: st.info("Choose a protected attribute in the sidebar and retrain.")
        else:
            st.dataframe(fr["groups"],use_container_width=True)
            st.write(f"Demographic parity difference: **{fr['dp_difference']:.3f}**")
            st.write(f"Equal opportunity / TPR difference: **{fr['tpr_difference']:.3f}**")
            st.caption("Group gaps are diagnostic indicators, not a fairness certificate. Small groups and biased labels affect results.")
    with t5:
        st.dataframe(pd.DataFrame({"Missing":df.isna().sum(),"Unique":df.nunique(),"Type":df.dtypes.astype(str)}),use_container_width=True)
        st.bar_chart(df[target].astype(str).value_counts())
else:
    st.info("Choose a dataset in the sidebar and click Train & evaluate models to open the dashboard.")
    c1,c2,c3=st.columns(3)
    c1.markdown("### Model comparison\nCompare three classifiers with standard metrics.")
    c2.markdown("### Applicant prediction\nEnter feature values and view an estimated probability.")
    c3.markdown("### Explainability & fairness\nInspect feature importance and group disparity metrics.")
