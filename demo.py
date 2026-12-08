"""Démonstration locale des résultats archivés sur la partition de test."""
from pathlib import Path

import pandas as pd
import streamlit as st

METRICS = Path(__file__).resolve().parent / "outputs" / "metrics"


def percent(value):
    return f"{100 * value:.1f} %".replace(".", ",")


st.set_page_config(page_title="Incertitude sur le risque de diabète", layout="centered")
st.title("Incertitude sur le risque de diabète")
st.caption("Étude Pima · 154 observations de test · expérimentation académique")
individual, robustness = st.tabs(["Risques individuels", "Robustesse"])

with individual:
    cases = pd.read_csv(METRICS / "examples.csv").set_index("profil")
    profile = st.selectbox("Profil du jeu de test", list(cases.index), index=3)
    case = cases.loc[profile]
    st.subheader(f"Profil {int(case.id)}")
    a, b = st.columns(2)
    a.metric("Probabilité moyenne bayésienne", percent(case["mean"]))
    b.metric("Intervalle de crédibilité à 95 %", f"{percent(case.low)} – {percent(case.high)}")
    st.write(f"La classe observée est **{int(case.y)}**. La largeur de crédibilité est de "
             f"**{percent(case.width)}** sur l’échelle de probabilité.")
    st.write(f"Le MAP estime le risque à **{percent(case['map'])}**. Son intervalle "
             f"bootstrap à 95 % s’étend de **{percent(case.boot_low)}** à **{percent(case.boot_high)}**.")
    level = st.radio("Couverture conforme visée", [90,95], format_func=lambda z:f"{z} %", horizontal=True)
    sets = pd.read_csv(METRICS / "sets.csv")
    chosen = sets[(sets.scenario=="Référence") & (sets.id==case.id) & (sets.level==level/100)].iloc[0]
    members = [str(c) for c in (0,1) if chosen[f"include_{c}"]]
    st.write("**Ensemble de classes prédit**  {" + ", ".join(members) + "}")
    st.caption("L’intervalle décrit la probabilité individuelle. L’ensemble conforme concerne l’étiquette future.")

with robustness:
    shift = pd.read_csv(METRICS / "shift.csv")
    scenario = st.selectbox("Scénario de mesure", shift.scenario.unique())
    st.write("Chaque scénario garde les participantes et les étiquettes. Le glucose est "
             "décalé en mg/dL ou l’IMC en kg/m² avant d’appliquer le prétraitement d’entraînement.")
    result = shift.loc[shift.scenario==scenario, ["model","accuracy","brier","ece","width"]]
    result.columns = ["Modèle","Exactitude","Brier","ECE","Largeur à 95 %"]
    st.dataframe(result.set_index("Modèle").style.format("{:.3f}"), use_container_width=True)
    st.caption("La largeur concerne l’intervalle bootstrap pour le MAP et de crédibilité pour Bayes.")
