"""Build PRD figures F7-F10 from held-out predictions and validation-only selection."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve,precision_recall_curve,roc_auc_score,
    average_precision_score,brier_score_loss)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--artifacts",default="artifacts")
    ap.add_argument("--figures",default="reports/figures")
    args=ap.parse_args()
    art=Path(args.artifacts); out=Path(args.figures); out.mkdir(parents=True,exist_ok=True)
    metrics=json.loads((art/"metrics.json").read_text())
    pred=pd.read_csv(art/"test_predictions.csv")
    early=pred[~pred.post_onset.astype(bool)].copy() if "post_onset" in pred else pred.copy()
    baseline_path=art/"baseline_predictions.csv"
    baseline=pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    if len(baseline):
        early=early.merge(baseline,on=["Patient_ID","Hour","target"],how="left",validate="one_to_one")
    # F7 — held-out ROC and precision-recall curves.
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    models=[("LightGBM",early.risk_probability)]
    for col,label in [("logistic_probability","Logistic Regression"),("news2_proxy_probability","Partial NEWS2 proxy")]:
        if col in early: models.append((label,early[col]))
    for name,prob in models:
        mask=prob.notna()
        y=early.loc[mask,"target"].astype(int); p=prob.loc[mask].astype(float)
        if y.nunique()<2: continue
        fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
        axes[0].plot(fpr,tpr,label=f"{name} (AUROC {roc_auc_score(y,p):.3f})")
        axes[1].plot(recall,precision,label=f"{name} (PR-AUC {average_precision_score(y,p):.3f})")
    prevalence=float(early.target.mean())
    axes[0].plot([0,1],[0,1],linestyle=":",label="Chance")
    axes[0].set(xlabel="False-positive rate",ylabel="Sensitivity",title="ROC — held-out patients")
    axes[1].axhline(prevalence,linestyle=":",label=f"Prevalence {prevalence:.3%}")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall — held-out patients")
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle("F7 — NEWS2 proxy vs Logistic Regression vs LightGBM")
    fig.tight_layout(); fig.savefig(out/"F7_roc_precision_recall.png",dpi=200,bbox_inches="tight"); plt.close(fig)

    # F8 — ten quantile-bin reliability curve and Brier score.
    y=early.target.astype(int); p=early.risk_probability.astype(float)
    cal=pd.DataFrame({"y":y,"p":p})
    cal["bin"]=pd.qcut(cal.p,10,labels=False,duplicates="drop")
    grouped=cal.groupby("bin",observed=True).agg(predicted=("p","mean"),observed=("y","mean"),n=("y","size"))
    brier=brier_score_loss(y,p)
    fig,ax=plt.subplots(figsize=(7,6))
    ax.plot([0,1],[0,1],linestyle=":",label="Perfect calibration")
    ax.plot(grouped.predicted,grouped.observed,marker="o",label=f"LightGBM (Brier {brier:.4f})")
    ax.axhline(prevalence,linestyle="--",label=f"Prevalence baseline {prevalence:.3%}")
    ax.set(xlabel="Mean predicted risk",ylabel="Observed event rate",
      title="F8 — Reliability plot (10 quantile bins)",xlim=(0,1),ylim=(0,1))
    ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(out/"F8_reliability_calibration.png",dpi=200,bbox_inches="tight"); plt.close(fig)

    # F9 — validation-only threshold trade-off and frozen recommended threshold.
    grid=metrics.get("threshold_protocol",{}).get("grid",[])
    if grid:
      g=pd.DataFrame(grid).sort_values("threshold")
      selected=float(metrics["threshold_protocol"]["selected_threshold"])
      fig,ax=plt.subplots(figsize=(9,5))
      ax.plot(g.threshold,g.validation_sensitivity,marker="o",label="Sensitivity")
      ax.set_xlabel("Alert threshold"); ax.set_ylabel("Sensitivity")
      ax2=ax.twinx()
      ax2.plot(g.threshold,g.validation_episodes_per_100_patient_days,
        marker="s",linestyle="--",label="Alert episodes / 100 patient-days")
      ax2.set_ylabel("Alert episodes / 100 patient-days")
      ax.axvline(selected,linestyle=":",label=f"Recommended threshold {selected:.2f}")
      lines,labels=ax.get_legend_handles_labels(); lines2,labels2=ax2.get_legend_handles_labels()
      ax.legend(lines+lines2,labels+labels2,loc="best",fontsize=8)
      ax.set_title("F9 — Validation threshold trade-off (test set not used for selection)")
      ax.grid(alpha=.2)
      fig.tight_layout(); fig.savefig(out/"F9_threshold_tradeoff.png",dpi=200,bbox_inches="tight"); plt.close(fig)

    # F10 — patient-level lead-time distribution at frozen threshold.
    threshold=float(metrics.get("threshold_protocol",{}).get("selected_threshold",.5))
    septic=pred[pred.onset_hour.notna()].copy()
    alerted=septic[(septic.risk_probability>=threshold) &
                   (septic.Hour<septic.onset_hour) &
                   (septic.Hour>=septic.onset_hour-6)]
    first=alerted.groupby("Patient_ID").Hour.min()
    onset=septic.groupby("Patient_ID").onset_hour.first()
    lead=(onset-first).dropna()
    if len(lead):
      fig,axes=plt.subplots(1,2,figsize=(11,4))
      axes[0].hist(lead,bins=np.arange(0,max(lead.max()+2,3),1),edgecolor="black")
      axes[0].set(xlabel="Hours before inferred onset",ylabel="Septic patients",
        title="Lead-time distribution")
      axes[1].boxplot(lead,vert=True,showmeans=True)
      axes[1].set_ylabel("Hours before inferred onset"); axes[1].set_title("Patient-level lead time")
      median=float(lead.median()); q1=float(lead.quantile(.25)); q3=float(lead.quantile(.75))
      fig.suptitle(f"F10 — Lead time within the six-hour target window at threshold {threshold:.2f}: median {median:.1f} h, IQR {q1:.1f}–{q3:.1f} h, n={len(lead)}")
      fig.tight_layout(); fig.savefig(out/"F10_lead_time_distribution.png",dpi=200,bbox_inches="tight"); plt.close(fig)
      metrics["test_clinical_event_metrics"]["lead_time_distribution_patients"]=int(len(lead))
      metrics["test_clinical_event_metrics"]["lead_time_median_iqr_hours"]=[q1,median,q3]
      (art/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("Generated PRD figures F7-F10 in",out)
if __name__=="__main__": main()
