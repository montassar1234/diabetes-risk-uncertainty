# Provenance des données
Pima Indians Diabetes Database, NIDDK, collecte historique près de Phoenix (Arizona), transmise par Vincent Sigillito à UCI. L'expérience utilise le fichier ARFF d'OpenML, jeu 37, version 1. La classe tested_positive vaut 1. La variable correspond au statut documenté par l'étude. Le fichier seul ne permet pas de reconstruire les dates de mesure, de diagnostic ou un horizon individuel.

- [Fiche et métadonnées OpenML](https://www.openml.org/api/v1/json/data/37)
- [Fichier ARFF versionné](https://openml.org/data/v1/download/37/diabetes.arff)
- SHA-256 : `4eddd5b2b64679e8888348e306520a393d6a28e1ddc9643cfb76fc5d912d6d40`. MD5 publié : `3cbaa3e54586aa88cf6aacb4033e4470`.
- 768 femmes d'au moins 21 ans d'ascendance Pima. Grossesses, glycémie à 2 h (mg/dL), pression diastolique (mmHg), pli tricipital (mm), insulinémie à 2 h (µU/mL), IMC (kg/m²), fonction d'antécédents familiaux et âge (ans). Identifiant de travail = position de ligne à partir de zéro, sans identifiant personnel.
- La fiche historique annonce zéro valeur manquante explicite. L’ancienne notice de mlbench documente cinq mesures où zéro code une mesure inutilisable. Le script les convertit en NaN avant imputation. [Notice historique](https://packages.oit.ncsu.edu/cran/web/packages/mlbench/refman/mlbench.html).
- La documentation récente de mlbench explique le retrait de sa copie historique en raison d'incertitudes sur le consentement au partage et décrit un jeu synthétique distinct. Tenir compte de cette histoire pour toute diffusion ou réutilisation au-delà de l'exercice local. [Manuel mlbench, SynthDiabetes](https://cran.r-project.org/web/packages/mlbench/mlbench.pdf).
