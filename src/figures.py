"""Figures scientifiques du rapport. Les données tracées sont exportées en CSV."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

BLUE, TEAL, RED = "#244779", "#007f75", "#ba5035"
COLORS = {"MAP":BLUE,"Bayes":TEAL}
UNITS = ["nombre","mg/dL","mmHg","mm","µU/mL","kg/m²","indice","ans"]


def make_figures(out, xt, yt, trace):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","axes.titlecolor":"#17364b",
                         "axes.labelcolor":"#223e50","savefig.facecolor":"white"})
    def read(name):
        return pd.read_csv(out/"metrics"/f"{name}.csv")
    def save(fig,name):
        fig.savefig(out/"figures"/f"{name}.png",dpi=230,bbox_inches="tight",pad_inches=.17)
        plt.close(fig)
    fig,axes = plt.subplots(2,4,figsize=(11,5.6),layout="constrained")
    for ax,col,unit in zip(axes.flat,xt.columns,UNITS):
        ax.hist(xt[col].dropna(),bins=18,color=TEAL)
        ax.set(title=col,xlabel=unit,ylabel="Effectif")
    fig.suptitle("Distribution des mesures observées dans l’entraînement")
    save(fig,"distributions")
    fig,ax=plt.subplots(figsize=(6,4.7),layout="constrained")
    corr=xt.corr()
    im=ax.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=35,ha="right")
    ax.set_yticks(range(len(corr)),corr.columns)
    ax.set_title("Corrélations sur les paires observées")
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7,
                    color="white" if abs(corr.iloc[i,j])>.65 else "#112332")
    fig.colorbar(im,ax=ax,label="r de Pearson")
    save(fig,"correlations")
    fig,ax=plt.subplots(figsize=(5.4,3.2),layout="constrained")
    target=read("partitions").groupby("y").size()
    bars=ax.bar(["Négatif","Positif"],target,color=[BLUE,TEAL],width=.55)
    ax.bar_label(bars,padding=3)
    ax.set(title="Statut du diabète dans la cohorte",xlabel="Classe observée",ylabel="Nombre de participantes",ylim=(0,560))
    save(fig,"cible")
    pred=read("predictions")
    fig,axes=plt.subplots(1,2,figsize=(7,3.4),layout="constrained")
    for ax,(model,col) in zip(axes,[("MAP","map"),("Bayes","mean")]):
        cm=confusion_matrix(pred.y,pred[col]>=.5)
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=len(pred)*.6)
        for i,j in np.ndindex(2,2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=16,
                    color="white" if cm[i,j]>55 else "#123041")
        ax.set(title=model,xticks=[0,1],yticks=[0,1],xlabel="Classe prédite",ylabel="Classe observée")
    fig.suptitle("Décisions au seuil de 0,50 sur le test")
    save(fig,"confusion")
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.6),layout="constrained")
    for model,col in [("MAP","map"),("Bayes","mean")]:
        p=pred[col]
        fpr,tpr,_=roc_curve(pred.y,p)
        pr,rec,_=precision_recall_curve(pred.y,p)
        for ax,x,z in [(axes[0],fpr,tpr),(axes[1],rec,pr)]:
            ax.plot(x,z,label=model,color=COLORS[model],ls="--" if model=="Bayes" else "-",lw=1.6)
    axes[0].plot([0,1],[0,1],":",color="grey",label="Hasard")
    axes[1].axhline(pred.y.mean(),ls=":",color="grey",label="Prévalence")
    axes[0].set(title="Courbe ROC",xlabel="Taux de faux positifs",ylabel="Taux de vrais positifs")
    axes[1].set(title="Courbe précision–rappel",xlabel="Rappel",ylabel="Précision")
    for ax in axes: ax.legend(fontsize=8)
    save(fig,"discrimination")
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.8),sharey=True,layout="constrained")
    rel=read("reliability")
    for ax,(name,g) in zip(axes,rel.groupby("model",sort=False)):
        ax.plot([0,1],[0,1],":",color="gray",label="Fiabilité idéale")
        for (state,h),color in zip(g.groupby("state",sort=False),[BLUE,RED]):
            ax.plot(h.predicted,h.observed,label=state,color=color,alpha=.8)
            ax.scatter(h.predicted,h.observed,s=h.n*1.6+7,color=color)
        ax.set(xlim=(0,1),ylim=(-.04,1.04),title=name,xlabel="Probabilité moyenne annoncée")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Fréquence de positifs")
    fig.suptitle("Calibration sur le test • taille des points selon l’effectif")
    save(fig,"calibration")
    samples=np.concatenate([trace.posterior.intercept.values[:,:,None],trace.posterior.beta.values],axis=2)
    names=["Constante",*xt.columns]
    fig,axes=plt.subplots(3,3,figsize=(10,6.6),layout="constrained")
    for j,(ax,name) in enumerate(zip(axes.flat,names)):
        for chain,series in enumerate(samples[:,:,j]):
            ax.plot(series,lw=.42,alpha=.77,label=f"Ch. {chain+1}")
        ax.set(title=name,xlabel="Tirage conservé",ylabel="Coefficient")
    axes.flat[0].legend(ncol=2,fontsize=6)
    fig.suptitle("Traces NUTS après adaptation")
    save(fig,"traces")
    fig,axes=plt.subplots(3,3,figsize=(10,6.4),layout="constrained")
    for j,(ax,name) in enumerate(zip(axes.flat,names)):
        series=samples[:,:,j].ravel()
        ax.hist(series,bins=32,density=True,color=TEAL)
        ax.axvline(0,color="grey",ls=":",lw=1)
        ax.set(title=name,xlabel="Coefficient (log-odds)",ylabel="Densité")
    fig.suptitle("Lois a posteriori des paramètres")
    save(fig,"coefficients")
    case=read("examples")
    fig,ax=plt.subplots(figsize=(7.3,3.3),layout="constrained")
    for k,row in case.iterrows():
        for mu,lo,hi,offset,color,label in [(row["mean"],row.low,row.high,.12,TEAL,"Bayes, crédibilité"),
                (row["map"],row.boot_low,row.boot_high,-.12,BLUE,"MAP, bootstrap")]:
            ax.hlines(k+offset,lo,hi,color=color,lw=2.3)
            ax.plot(mu,k+offset,"o",color=color,ms=5,label=label if k==0 else None)
    ax.axvline(.5,ls=":",color="grey",label="Seuil 0,50")
    ax.set(yticks=range(len(case)),yticklabels=case.profil,xlim=(-.02,1.02),
           title="Deux intervalles à 95 % pour cinq profils",xlabel="Probabilité de la classe positive")
    ax.invert_yaxis()
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=3,fontsize=8)
    save(fig,"intervalles")
    ppc=read("ppc")
    fig,ax=plt.subplots(figsize=(5.9,3.2),layout="constrained")
    ax.vlines(ppc.quartile,ppc.low,ppc.high,color=TEAL,lw=4,label="Réplications, 95 %")
    ax.scatter(ppc.quartile,ppc["mean"],color=TEAL,label="Moyenne répliquée")
    ax.scatter(ppc.quartile,ppc.observed,color=RED,marker="x",s=65,label="Observé")
    ax.set(title="Vérification prédictive sur l’entraînement",xlabel="Quartile de glucose imputé",
           ylabel="Proportion positive",xticks=ppc.quartile,ylim=(0,1))
    ax.legend(fontsize=8, loc="upper left")
    save(fig,"ppc")
    shift=read("shift")
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.7),layout="constrained")
    for ax,metric,title in zip(axes,["brier","width","predictive"],["Score de Brier","Largeur à 95 %","Variance prédictive de Y"]):
        for model,g in shift.groupby("model",sort=False):
            ax.plot(g.scenario,g[metric],marker="o",color=COLORS[model],label=model,ls="--" if model=="Bayes" else "-")
        ax.set(title=title,ylabel=title,xlabel="Scénario de mesure")
        ax.tick_params(axis="x",labelrotation=32)
        ax.legend(fontsize=8)
    save(fig,"shift")
    cf=read("conformal")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8),layout="constrained")
    for (level,g),color in zip(cf.groupby("level"),[BLUE,TEAL]):
        for ax,metric in zip(axes,["coverage","size"]):
            ax.plot(g.scenario,g[metric],marker="o",color=color,label=f"Cible {level:.0%}")
        axes[0].axhline(level,color=color,ls=":",lw=1)
    for ax,title in zip(axes,["Couverture empirique","Taille moyenne de l’ensemble"]):
        ax.set(title=title,ylabel=title,xlabel="Scénario de mesure")
        ax.tick_params(axis="x",labelrotation=32)
        ax.legend(fontsize=8)
    save(fig,"conforme")
    rc,group=read("risk_coverage"),read("groups").set_index("group")
    fig,ax=plt.subplots(figsize=(6.3,3.2),layout="constrained")
    ax.plot(rc.coverage,rc.risk,color=TEAL,label="Tri par largeur croissante")
    ax.axhline(pred.error.mean(),color=BLUE,ls=":",label="Risque sans abstention")
    ax.scatter(group.loc["Retenues","coverage"],group.loc["Retenues","risk"],color=RED,
               zorder=3,label="Seuil choisi en calibration")
    ax.set(title="Abstention selon la largeur de l’intervalle",xlabel="Fraction de cas retenus",
           ylabel="Taux d’erreur parmi les cas retenus",xlim=(0,1.01))
    ax.legend(fontsize=8)
    save(fig,"abstention")
