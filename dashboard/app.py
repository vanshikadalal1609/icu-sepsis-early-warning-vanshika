from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="ICU Sepsis Research Console",page_icon="🩺",layout="wide")
st.title("ICU Early-Warning Research Console")
st.caption("Retrospective educational prototype — not for clinical use.")
st.warning("Do not use these predictions for diagnosis, treatment, clinical alarms, or real-patient prioritization.")
p=Path("artifacts/test_predictions.csv")
if not p.exists():
    st.info("Run scripts/train_and_score.py first. The generated held-out predictions will appear here.")
    st.stop()
d=pd.read_csv(p)
threshold=st.sidebar.slider("Alert threshold",0.01,0.99,0.5,0.01)
hour=int(st.sidebar.slider("Census hour",1,int(max(d.Hour.max(),1)),24))
z=d[d.Hour<=hour].copy()
z["alert"]=z.risk_probability>=threshold
c1,c2,c3=st.columns(3)
c1.metric("Patients in evaluation sample",f"{z.Patient_ID.nunique():,}")
c2.metric("Currently flagged at selected census",f"{z[z.Hour==hour].alert.sum():,}")
c3.metric("Mean predicted risk",f"{z[z.Hour==hour].risk_probability.mean():.1%}" if (z.Hour==hour).any() else "n/a")
st.subheader("Highest predicted risk at selected ICU hour")
now=z[z.Hour==hour].sort_values("risk_probability",ascending=False).head(50)
st.dataframe(now[["Patient_ID","Hour","risk_probability","target"]],use_container_width=True)
st.subheader("Selected patient trajectory")
ids=sorted(d.Patient_ID.unique())
pid=st.selectbox("Patient ID",ids)
one=d[d.Patient_ID==pid].sort_values("Hour")
fig=px.line(one,x="Hour",y="risk_probability",title=f"Risk trajectory — patient {pid}")
fig.add_hline(y=threshold,line_dash="dash")
st.plotly_chart(fig,use_container_width=True)
st.caption("The target column is shown only for retrospective research evaluation; it would not exist in a live prediction workflow.")
