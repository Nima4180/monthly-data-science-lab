"""Generate one compact, publication-ready dashboard from measured outputs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import precision_recall_curve

def draw(out,parts,scores,comp,policy,drift,cal,selected):
    bg="#f4f7fb"; navy="#172d45"; teal="#087e8b"; orange="#c56d36"; gray="#76849a"; blue="#5576b7"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
    fig,ax=plt.subplots(2,3,figsize=(15,8),facecolor=bg,layout=None)
    fig.subplots_adjust(left=.075,right=.975,top=.82,bottom=.12,wspace=.48,hspace=.52)
    fig.text(.075,.955,"INSURANCE RISK INTELLIGENCE",fontsize=12,weight="bold",color=teal)
    fig.text(.075,.902,"Review prioritization under changing conditions",fontsize=23,weight="bold",color=navy)
    fig.text(.075,.86,"Synthetic claims experiment  |  Fixed temporal holdout • no real insurance decisions",fontsize=11,color=gray)
    names={"rules":"Rules","isolation_forest":"Isolation forest","logistic":"Logistic","gradient_boosting":"Gradient boost"}
    colors={"rules":gray,"isolation_forest":blue,"logistic":teal,"gradient_boosting":orange}
    hold=comp[comp.split=="holdout"]
    # Model comparison
    a=ax[0,0]
    a.barh([names[i] for i in hold.model], hold.average_precision, color=[colors[i] for i in hold.model])
    for i,v in enumerate(hold.average_precision): a.text(v+.01,i,f"{v:.2f}",va="center",color=navy)
    a.axvline(hold.prevalence.iloc[0],ls="--",color=gray,lw=1,label="Prevalence")
    a.set_xlim(0,min(1,hold.average_precision.max()+.15));a.legend(frameon=False,fontsize=8)
    a.set_title("01  Holdout average precision",loc="left",weight="bold",color=navy)
    # Precision-recall curves
    a=ax[0,1]
    for m,s in scores["holdout"].items():
        p,r,_=precision_recall_curve(parts["holdout"].simulated_irregularity,s)
        a.plot(r,p,label=names[m],color=colors[m],lw=1.5)
    a.axhline(hold.prevalence.iloc[0],ls="--",color=gray,lw=1)
    a.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    a.legend(frameon=False,fontsize=7,loc="upper right");a.set_title("02  Precision–recall trade-off",loc="left",weight="bold",color=navy)
    # Review capacity metrics
    a=ax[0,2]; xx=np.arange(len(policy))
    a.bar(xx-.18,policy.workload,width=.34,color=blue,label="Reviewed")
    a.bar(xx+.18,policy.recall,width=.34,color=teal,label="Irregularities found")
    a.axhline(.10,color=gray,lw=1,ls="--")
    a.set_xticks(xx,["Validation","Holdout","Stress"]);a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,fontsize=8);a.set_title("03  Frozen review threshold",loc="left",weight="bold",color=navy)
    # Baseline & classifier under stress
    a=ax[1,0]
    for m in names:
        sub=comp[(comp.model==m)&(comp.split.isin(["validation","holdout","stress"]))]
        a.plot(xx,sub.average_precision,"o-",label=names[m],color=colors[m],lw=1.5)
    a.set_xticks(xx,["Validation","Holdout","Stress"]);a.set_ylabel("Average precision");a.legend(frameon=False,fontsize=7)
    a.set_title("04  Ranking performance over time",loc="left",weight="bold",color=navy)
    # Drift
    a=ax[1,1]; s=drift[drift.split=="stress"].sort_values("psi",ascending=True)
    a.barh(s.feature.replace({"prior_claims_30d":"prior claim count","prior_corrections":"prior corrections","submission_lag":"submission lag","log_amount":"log amount","service_units":"service units","document_gaps":"document gaps","model_score":"model score"}),s.psi,color=teal)
    a.set_xlabel("PSI vs. training (descriptive)");a.set_title("05  Simulated distribution shift",loc="left",weight="bold",color=navy)
    # Calibration
    a=ax[1,2]
    for k,col in [("holdout",teal),("stress",orange)]:
        v=cal[cal.split==k]
        a.plot(v.mean_probability,v.observed_rate,"o-",color=col,label=k.capitalize(),ms=4)
    a.plot([0,1],[0,1],ls="--",color=gray);a.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed rate")
    a.legend(frameon=False,fontsize=8);a.set_title("06  Reliability of probabilities",loc="left",weight="bold",color=navy)
    for a in ax.flat:
        a.set_facecolor("white");a.grid(axis="y",alpha=.18);a.set_axisbelow(True)
    fig.text(.075,.045,"Data: deterministic synthetic generator • 2025 simulated dates • " + names[selected] + " selected on validation AP. No production or fraud-determination claims.",fontsize=9,color=gray)
    fig.savefig(Path(out)/"dashboard.png",dpi=120,bbox_inches="tight",facecolor=bg)
    plt.close(fig)
