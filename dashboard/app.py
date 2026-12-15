from pathlib import Path
import json
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

st.set_page_config(page_title="ICU Sepsis Research Console",page_icon="🩺",layout="wide")
st.title("ICU Early-Warning Research Console")
st.caption("Retrospective educational prototype — not for clinical use.")
st.caption("Contains information from the PhysioNet/Computing in Cardiology Challenge 2019 dataset, made available under the Open Database License (ODbL).")
st.warning("Research-only: never use these predictions for diagnosis, treatment, clinical alarms, or real-patient prioritization.")

ARTIFACTS=Path("artifacts")
pred_path=ARTIFACTS/"test_predictions.csv"
metrics_path=ARTIFACTS/"metrics.json"
drivers_path=ARTIFACTS/"top_drivers.csv"
if not pred_path.exists():
    st.info("Run scripts/train_and_score.py first. Held-out predictions will appear here.")
    st.stop()

d_full=pd.read_csv(pred_path)
d=d_full[~d_full.post_onset.astype(bool)].copy() if "post_onset" in d_full else d_full.copy()
if d.empty:
    st.error("The prediction file is empty. Re-run model training.")
    st.stop()
metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
default_threshold=float(metrics.get("test",{}).get("threshold",0.5))
default_threshold=min(max(default_threshold,0.01),0.99)
threshold=st.sidebar.slider("Alert threshold",0.01,0.99,default_threshold,0.005)
hours=sorted(d.Hour.dropna().astype(int).unique().tolist())
hour_options=hours
default_hour=hours[-1]
hour=st.sidebar.select_slider("ICU length-of-stay hour",options=hour_options,value=default_hour)
z=d[d.Hour<=hour].copy()
z["alert"]=z.risk_probability>=threshold
now=z[z.Hour==hour].copy()
c1,c2,c3,c4=st.columns(4)
c1.metric("Patients with pre-onset rows",f"{d.Patient_ID.nunique():,}")
c2.metric("Patients at selected LOS hour",f"{now.Patient_ID.nunique():,}")
c3.metric("Flagged at selected LOS hour",f"{int(now.alert.sum()):,}")
c4.metric("Mean predicted risk",f"{now.risk_probability.mean():.1%}" if len(now) else "n/a")

st.subheader("Model performance — held-out pre-onset patient-hours")
test_metrics=metrics.get("test",{})
if test_metrics:
    cols=st.columns(6)
    official_utility=metrics.get("official_test_metrics",{}).get("normalized_utility")
    metric_items=[("PR-AUC","pr_auc"),("ROC-AUC","roc_auc"),("Sensitivity","sensitivity"),
        ("Specificity","specificity"),("Precision","precision"),("Official utility","official_utility")]
    for col,(label,key) in zip(cols,metric_items):
        value=official_utility if key=="official_utility" else test_metrics.get(key)
        display=f"{value:.3f}" if key=="official_utility" and value is not None else (f"{value:.1%}" if value is not None else "n/a")
        col.metric(label,display)
    st.caption("Metrics are retrospective and use the validation-selected threshold. The sidebar threshold changes only the displayed flags; it does not recompute or retune reported test metrics.")
    utility_ci=metrics.get("official_test_utility_confidence_intervals",{})
    if utility_ci.get("lower_95") is not None:
        st.caption(f"Official normalized utility — patient-bootstrap 95% CI: {utility_ci['lower_95']:.3f}–{utility_ci['upper_95']:.3f} ({utility_ci['replicates']} resamples)")
    ci=metrics.get("test_confidence_intervals",{}).get("intervals",{})
    if ci:
        def interval_text(name):
            item=ci.get(name,{})
            lo,hi=item.get("lower_95"),item.get("upper_95")
            return f"{lo:.3f}–{hi:.3f}" if lo is not None and hi is not None else "n/a"
        st.caption("Patient-cluster bootstrap 95% CIs — " + " · ".join(
            [f"PR-AUC {interval_text('pr_auc')}",f"ROC-AUC {interval_text('roc_auc')}",
             f"Sensitivity {interval_text('sensitivity')}",f"Specificity {interval_text('specificity')}"]))
else:
    st.info("Run model evaluation to populate held-out metrics.")

specificity_metrics=metrics.get("test_sensitivity_at_specificity",{})
if specificity_metrics:
    st.markdown("**Sensitivity at fixed specificity — thresholds selected on validation**")
    spec_rows=[]
    for label,key in [("90% specificity","90_percent_specificity"),("95% specificity","95_percent_specificity")]:
        item=specificity_metrics.get(key,{})
        values=item.get("test",{})
        spec_rows.append({"Operating point":label,"Validation threshold":item.get("validation_threshold"),
          "Test sensitivity":values.get("sensitivity"),"Test specificity":values.get("specificity"),
          "Test precision":values.get("precision")})
    st.dataframe(pd.DataFrame(spec_rows).style.format({
      "Validation threshold":"{:.3f}","Test sensitivity":"{:.1%}",
      "Test specificity":"{:.1%}","Test precision":"{:.1%}"}),
      use_container_width=True,hide_index=True)

logistic=metrics.get("logistic_regression_baseline")
news2=metrics.get("news2_proxy_baseline")
if (logistic and logistic.get("test")) or (news2 and news2.get("test")):
    st.markdown("**Model benchmark — held-out test set**")
    rows=[{"Model":"LightGBM","PR-AUC":test_metrics.get("pr_auc"),"ROC-AUC":test_metrics.get("roc_auc"),
       "Sensitivity":test_metrics.get("sensitivity"),"Specificity":test_metrics.get("specificity"),
       "Precision":test_metrics.get("precision"),"Official utility":metrics.get("official_test_metrics",{}).get("normalized_utility")}]
    if logistic and logistic.get("test"):
        rows.append({"Model":"Logistic Regression","PR-AUC":logistic["test"].get("pr_auc"),
          "ROC-AUC":logistic["test"].get("roc_auc"),"Sensitivity":logistic["test"].get("sensitivity"),
          "Specificity":logistic["test"].get("specificity"),"Precision":logistic["test"].get("precision"),"Official utility":logistic.get("official_test_metrics",{}).get("normalized_utility")})
    if news2 and news2.get("test"):
        rows.append({"Model":"Partial NEWS2 proxy","PR-AUC":news2["test"].get("pr_auc"),
          "ROC-AUC":news2["test"].get("roc_auc"),"Sensitivity":news2["test"].get("sensitivity"),
          "Specificity":news2["test"].get("specificity"),"Precision":news2["test"].get("precision"),"Official utility":news2.get("official_test_metrics",{}).get("normalized_utility")})
    comparison=pd.DataFrame(rows)
    st.dataframe(comparison.style.format({**{c:"{:.1%}" for c in comparison.columns if c not in ["Model","Official utility"]},"Official utility":"{:.3f}"}),
                 use_container_width=True,hide_index=True)
    utility_intervals=[]
    for model_name,model_report in [("LightGBM",metrics),
        ("Logistic Regression",logistic or {}),("Partial NEWS2 proxy",news2 or {})]:
        ci=model_report.get("official_test_utility_confidence_intervals",{})
        if ci.get("lower_95") is not None:
            utility_intervals.append(f"{model_name}: {ci['lower_95']:.3f}–{ci['upper_95']:.3f}")
    if utility_intervals:
        st.caption("Official utility patient-bootstrap 95% CIs — " + " · ".join(utility_intervals))
    if news2 and news2.get("test"):
        st.caption(f"Partial NEWS2 proxy coverage: {news2.get('test_coverage',0):.1%} of held-out pre-onset patient-hours. GCS/consciousness is unavailable; this is not the validated NEWS2 score. Its normalized utility uses the scaled ordinal score as a ranking signal, not a calibrated probability.")

if d.target.nunique()==2:
    st.subheader("Calibration and precision-recall diagnostics")
    left,right=st.columns(2)
    observed,mean_predicted=calibration_curve(d.target,d.risk_probability,n_bins=10,strategy="quantile")
    calibration=pd.DataFrame({"Mean predicted risk":mean_predicted,"Observed event rate":observed})
    fig_cal=px.line(calibration,x="Mean predicted risk",y="Observed event rate",
                    markers=True,title="Reliability diagram — held-out rows")
    fig_cal.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line={"dash":"dash"})
    left.plotly_chart(fig_cal,use_container_width=True)
    precision,recall,_=precision_recall_curve(d.target,d.risk_probability)
    pr=pd.DataFrame({"Recall":recall,"Precision":precision})
    fig_pr=px.line(pr,x="Recall",y="Precision",title="Precision-recall curve — held-out rows")
    right.plotly_chart(fig_pr,use_container_width=True)
    st.caption("These are retrospective diagnostics on the held-out cohort. Do not tune thresholds or features using test curves.")

st.subheader("Highest predicted risk at selected ICU length-of-stay hour")
ranked=now.sort_values("risk_probability",ascending=False).head(50)
st.dataframe(ranked[["Patient_ID","Hour","risk_probability","alert","target"]],
             use_container_width=True,hide_index=True)

st.subheader("Retrospective patient trajectory drill-down")
ids=sorted(d.Patient_ID.unique().tolist())
pid=st.selectbox("Select a held-out patient",ids)
one=d[d.Patient_ID==pid].sort_values("Hour")
fig=px.line(one,x="Hour",y="risk_probability",title=f"Retrospective risk trajectory — patient {pid}")
fig.add_hline(y=threshold,line_dash="dash",annotation_text="Selected alert threshold")
st.plotly_chart(fig,use_container_width=True)
st.caption("The target column is retrospective ground truth; it would not be available in a prospective scoring workflow.")

if drivers_path.exists():
    drivers=pd.read_csv(drivers_path)
    selected=drivers[drivers.Patient_ID==pid].sort_values("Hour")
    if not selected.empty:
        st.markdown("**Top three model drivers for the selected patient's scored hours**")
        st.dataframe(selected[["Hour","driver_1","contribution_1","driver_2","contribution_2",
                               "driver_3","contribution_3"]],use_container_width=True,hide_index=True)
else:
    st.info("Patient-level driver explanations are optional. Generate them with scripts/explain_model.py after training.")

burden=metrics.get("test_alert_burden",{})
if burden:
    st.subheader("Alert burden")
    b1,b2,b3=st.columns(3)
    b1.metric("Alert episode starts",f"{burden.get('alert_episode_starts',0):,}")
    b2.metric("Episodes / 100 monitored patient-days",
              f"{burden.get('episodes_per_100_patient_days',0):.1f}")
    b3.metric("Episodes in never-septic patients",
              f"{burden.get('pct_episodes_in_never_septic_patients',0):.1f}%")

event=metrics.get("test_clinical_event_metrics",{})
if event:
    st.subheader("Patient-level event detection and false-alert profile")
    e1,e2,e3,e4=st.columns(4)
    e1.metric("Septic-patient detection rate",f"{event.get('patient_level_detection_rate',0):.1%}")
    lead=event.get("median_lead_time_hours")
    iqr=event.get("lead_time_iqr_hours")
    e2.metric("Median lead time",f"{lead:.1f} h" if lead is not None else "n/a", delta=(f"IQR {iqr[0]:.1f}–{iqr[1]:.1f} h" if iqr else None))
    e3.metric("False-alert share",f"{event.get('false_alert_share_of_all_alert_hours',0):.1%}")
    e4.metric("False alert hours / 100 never-septic patient-days",
              f"{event.get('false_alert_hours_per_100_never_septic_patient_days',0):.1f}")
    st.caption("Detection is an alert at or before inferred onset. Lead time is onset minus first alert. Ordinary ML metrics use pre-onset rows; official normalized utility uses complete patient timelines.")
