from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

st.set_page_config(page_title="ICU Sepsis Research Console",page_icon="🩺",layout="wide")
st.title("ICU Early-Warning Research Console")
st.caption("Retrospective educational prototype — not a medical device and not for clinical use.")
st.caption("PhysioNet/Computing in Cardiology Challenge 2019 research dataset.")
st.warning("Research-only: never use these predictions for diagnosis, treatment, clinical alarms or real-patient prioritization.")

ARTIFACTS=Path("artifacts")
pred_path=ARTIFACTS/"test_predictions.csv"
metrics_path=ARTIFACTS/"metrics.json"
drivers_path=ARTIFACTS/"top_drivers.csv"
if not pred_path.exists():
    st.info("Run bash scripts/run_pipeline.sh first. Held-out predictions will appear here.")
    st.stop()

d_full=pd.read_csv(pred_path)
if d_full.empty:
    st.error("The prediction file is empty. Re-run model training.")
    st.stop()
metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
recommended=float(metrics.get("threshold_protocol",{}).get("selected_threshold",
                  metrics.get("test",{}).get("threshold",.30)))
recommended_pct=int(np.clip(round(recommended*20)*5,5,95))
st.sidebar.header("Ward replay controls")
threshold_pct=st.sidebar.slider("Alert threshold (%)",5,95,recommended_pct,5)
threshold=threshold_pct/100
hour=st.sidebar.slider("Census hour",1,72,24,1)
unit_choice=st.sidebar.selectbox("ICU unit",["All","Unit1 flag = 1","Unit2 flag = 1","Other / unknown"])
age_choice=st.sidebar.selectbox("Age band",["All","<40","40–60","60–75",">75","Unknown"])
gender_choice=st.sidebar.selectbox("Gender code",["All","0","1","Unknown"])

# Keep all held-out hours for a full ward census; only pre-onset rows are alert-eligible.
d_full["post_onset"]=d_full.post_onset.astype(bool)
d_full["alert_eligible"]=~d_full.post_onset
d_full["alert"]=((d_full.risk_probability>=threshold)&d_full.alert_eligible)
d_full["age_band"]=pd.cut(pd.to_numeric(d_full.get("Age"),errors="coerce"),
  bins=[-np.inf,40,60,75,np.inf],labels=["<40","40–60","60–75",">75"])
d_full["unit_group"]=np.select([
  pd.to_numeric(d_full.get("Unit1"),errors="coerce").eq(1),
  pd.to_numeric(d_full.get("Unit2"),errors="coerce").eq(1)],
  ["Unit1 flag = 1","Unit2 flag = 1"],default="Other / unknown")
d_full["gender_group"]=pd.to_numeric(d_full.get("Gender"),errors="coerce").astype("Int64").astype(str)
d_full.loc[d_full.gender_group.eq("<NA>"),"gender_group"]="Unknown"
d=d_full[d_full.Hour.eq(hour)].copy()
if unit_choice!="All": d=d[d.unit_group.eq(unit_choice)]
if age_choice!="All":
    d=d[d.age_band.isna()] if age_choice=="Unknown" else d[d.age_band.astype(str).eq(age_choice)]
if gender_choice!="All": d=d[d.gender_group.eq(gender_choice)]

drivers=pd.read_csv(drivers_path) if drivers_path.exists() else pd.DataFrame()
if len(drivers):
    d=d.merge(drivers,on=["Patient_ID","Hour"],how="left",validate="one_to_one")

# Recalculate alert episodes and event metrics for the selected threshold on pre-onset hours.
cohort=d_full.sort_values(["Patient_ID","Hour"]).copy()
grouped=cohort.groupby("Patient_ID",sort=False)
previous_alert=grouped.alert.shift(fill_value=False)
previous_hour=grouped.Hour.shift()
episode_start=cohort.alert & (~previous_alert | (cohort.Hour-previous_hour).ne(1))
cohort["episode_start"]=episode_start
ever_septic=grouped.SepsisLabel.transform("max").eq(1)
monitored_days=len(cohort)/24
episodes=int(episode_start.sum())
never_episodes=int((episode_start & ~ever_septic).sum())
never_patients=early.loc[~ever_septic,"Patient_ID"].nunique()
never_days=len(cohort[~ever_septic])/24
septic_rows=cohort[cohort.onset_hour.notna()]
septic_patients=septic_rows.Patient_ID.nunique()
alerts_by_onset=septic_rows[(septic_rows.alert)&(septic_rows.Hour<septic_rows.onset_hour)&\n  (septic_rows.Hour>=septic_rows.onset_hour-6)]
first_alert=alerts_by_onset.groupby("Patient_ID").Hour.min()
onsets=septic_rows.groupby("Patient_ID").onset_hour.first()
lead=(onsets-first_alert).dropna()
detection=len(lead)/max(septic_patients,1)
high=int(d.alert.sum())
c1,c2,c3,c4,c5,c6=st.columns(6)
c1.metric("Patients in ICU at census hour",f"{d.Patient_ID.nunique():,}")
c2.metric("High-risk eligible beds",f"{high:,}")
c3.metric("Median lead time",f"{lead.median():.1f} h" if len(lead) else "n/a")
c4.metric("Alert episodes / 100 patient-days",f"{100*episodes/max(monitored_days,1e-9):.1f}")
c5.metric("Episodes in never-septic patients",f"{100*never_episodes/max(episodes,1):.1f}%")
c6.metric("Septic patients warned in 6h window",f"{detection:.1%}")
st.caption(f"Threshold {threshold_pct}% · ICU census hour {hour} · {d.Patient_ID.nunique():,} patients in this filtered view. Early-warning detection and median lead time use the six-hour prediction window; post-onset rows are never alert-eligible.")

st.subheader("Ward triage board")
if len(d):
    d["risk_status"]=np.where(d.alert,"ALERT",np.where(d.post_onset,"Post-onset / retrospective","Below threshold"))
    columns=["Patient_ID","unit_group","Age","gender_group","Hour","risk_probability","risk_status",
      "HR","MAP","Resp","O2Sat","Lactate","shock_index","HR_delta_6h","MAP_delta_6h",
      "Resp_delta_6h","driver_1","driver_2","driver_3"]
    columns=[c for c in columns if c in d]
    st.dataframe(d.sort_values("risk_probability",ascending=False)[columns].head(100),
      use_container_width=True,hide_index=True)
else:
    st.info("No patients match this census hour and filter combination.")

st.subheader("Organ-system deterioration at census hour")
organ_specs={"Cardiovascular":"cardiovascular_flag","Respiratory":"respiratory_flag",
 "Renal":"renal_flag","Coagulation":"coagulation_flag","Hepatic":"hepatic_flag",
 "Hypoperfusion":"hypoperfusion_flag"}
organ_rows=[]
for label,col in organ_specs.items():
    if col in d:
        organ_rows.append({"Organ system":label,"Patients flagged":int(d.loc[d[col].fillna(0).astype(bool),"Patient_ID"].nunique())})
if organ_rows:
    st.plotly_chart(px.bar(pd.DataFrame(organ_rows),x="Organ system",y="Patients flagged",
      title="Patients with physiological flags at the selected census hour"),
      use_container_width=True)

st.subheader("Threshold trade-off — validation cohort")
grid=metrics.get("threshold_protocol",{}).get("grid",[])
if grid:
    g=pd.DataFrame(grid)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=g.threshold*100,y=g.validation_sensitivity,
      mode="lines+markers",name="Sensitivity"))
    fig.add_trace(go.Scatter(x=g.threshold*100,y=g.validation_episodes_per_100_patient_days,
      mode="lines+markers",name="Alert episodes / 100 patient-days",yaxis="y2"))
    fig.add_vline(x=threshold_pct,line_dash="dash",annotation_text="Selected display threshold")
    fig.update_layout(title="Validation operating-point trade-off (test set not used for selection)",
      xaxis_title="Alert threshold (%)",yaxis_title="Sensitivity",
      yaxis2={"title":"Alert episodes / 100 patient-days","overlaying":"y","side":"right"})
    st.plotly_chart(fig,use_container_width=True)
else:
    st.info("Run model evaluation to display validation threshold trade-off.")

st.subheader("Patient bedside drill-down")
patient_ids=sorted(d_full.Patient_ID.unique().tolist())
pid=st.selectbox("Select a held-out patient",patient_ids)
one=d_full[d_full.Patient_ID.eq(pid)].sort_values("Hour").copy()
if len(one):
    fig=go.Figure()
    for col in ["HR","MAP","Resp","O2Sat"]:
        if col in one: fig.add_trace(go.Scatter(x=one.Hour,y=one[col],mode="lines+markers",name=col))
    fig.add_trace(go.Scatter(x=one.Hour,y=one.risk_probability,mode="lines",
      name="Risk probability",yaxis="y2"))
    fig.add_hline(y=threshold,line_dash="dash",annotation_text="Alert threshold",yref="y2")
    fig.update_layout(title=f"Patient {pid} — vitals and retrospective risk",
      xaxis_title="ICU hour",yaxis_title="Vital sign (source units)",
      yaxis2={"title":"Risk probability","overlaying":"y","side":"right","range":[0,1]})
    st.plotly_chart(fig,use_container_width=True)
    latest=one.iloc[-1]
    score_cols=["news2_proxy_score","qsofa_proxy_score","sirs_proxy_score",
      "shock_index","SpO2_FiO2_ratio","Lactate"]
    score_cols=[c for c in score_cols if c in one]
    cards=st.columns(len(score_cols)) if score_cols else []
    for col,name in zip(cards,score_cols):
        value=latest[name]
        col.metric(name.replace("_"," ").title(),f"{value:.2f}" if pd.notna(value) else "n/a")
    if drivers_path.exists():
        detail=drivers[drivers.Patient_ID.eq(pid)].sort_values("Hour")
        if len(detail):
            st.markdown("**Top three SHAP drivers by patient-hour**")
            st.dataframe(detail,use_container_width=True,hide_index=True)
st.caption("The target, inferred onset and post-onset marker are retrospective evaluation fields and would not be available prospectively.")

st.subheader("Held-out model evaluation")
test_metrics=metrics.get("test",{})
if test_metrics:
    cols=st.columns(6)
    official=metrics.get("official_test_metrics",{}).get("normalized_utility")
    items=[("PR-AUC","pr_auc"),("ROC-AUC","roc_auc"),("Sensitivity","sensitivity"),
      ("Specificity","specificity"),("Precision","precision"),("Official utility","utility")]
    for col,(label,key) in zip(cols,items):
        value=official if key=="utility" else test_metrics.get(key)
        col.metric(label,f"{value:.3f}" if key=="utility" and value is not None else
          (f"{value:.1%}" if value is not None else "n/a"))
    ci=metrics.get("test_confidence_intervals",{}).get("intervals",{})
    if ci:
        st.caption("Patient-cluster bootstrap 95% CIs — "+ " · ".join(
          [f"{key}: {value.get('lower_95'):.3f}–{value.get('upper_95'):.3f}"
           for key,value in ci.items() if value.get("lower_95") is not None]))
    st.caption("Reported test metrics use the frozen validation-selected threshold. Changing the sidebar threshold only changes the retrospective ward replay, not the model or reported test metrics.")

comparison=[]
for name,report in [("LightGBM",metrics),
  ("Logistic Regression",metrics.get("logistic_regression_baseline") or {}),
  ("Partial NEWS2 proxy",metrics.get("news2_proxy_baseline") or {})]:
    m=report.get("test",{})
    if m: comparison.append({"Model":name,"PR-AUC":m.get("pr_auc"),"AUROC":m.get("roc_auc"),
      "Sensitivity":m.get("sensitivity"),"Specificity":m.get("specificity"),
      "Official utility":report.get("official_test_metrics",{}).get("normalized_utility")})
if comparison:
    st.dataframe(pd.DataFrame(comparison).style.format({
      "PR-AUC":"{:.3f}","AUROC":"{:.3f}","Sensitivity":"{:.1%}",
      "Specificity":"{:.1%}","Official utility":"{:.3f}"}),
      use_container_width=True,hide_index=True)

figures=Path("reports/figures")
available=[("F7 — ROC / precision-recall","F7_roc_precision_recall.png"),
 ("F8 — Calibration","F8_reliability_calibration.png"),
 ("F9 — Threshold trade-off","F9_threshold_tradeoff.png"),
 ("F10 — Lead time","F10_lead_time_distribution.png"),
 ("F11 — Global SHAP","F11_shap_global.png"),
 ("F12 — SHAP case studies","F12_shap_patient_cases.png"),
 ("F13 — Subgroup performance","F13_subgroup_performance.png")]
with st.expander("PRD model evidence figures"):
    for label,filename in available:
        path=figures/filename
        if path.exists(): st.image(str(path),caption=label,use_container_width=True)

st.caption("Permanent safety notice: Research and education prototype. Not a medical device. Not for clinical decision-making.")
