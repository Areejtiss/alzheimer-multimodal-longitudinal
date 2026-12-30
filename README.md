# Prédiction multimodale et longitudinale de la progression vers la maladie d'Alzheimer

[![CI](https://github.com/Areejtiss/alzheimer-multimodal-longitudinal/actions/workflows/ci.yml/badge.svg)](https://github.com/Areejtiss/alzheimer-multimodal-longitudinal/actions/workflows/ci.yml)

Un réseau de neurones lit, pour chaque patient MCI, **IRM, PET, cognition, clinique et
biomarqueurs LCR**, sur **plusieurs visites** (mois 0, 6 et 12). Il prédit la probabilité de
**conversion vers la maladie d'Alzheimer dans les 36 mois** (pMCI contre sMCI). Les données
manquantes, qu'il s'agisse d'une modalité ou d'une visite, sont gérées par des masques et non
par imputation.

## Questions de recherche

| | Question | Protocole |
|---|---|---|
| RQ1 | Le multimodal fait-il mieux que l'unimodal ? | Même réseau, entrées {1 modalité} contre {toutes} ; bootstrap apparié de ΔAUC |
| RQ2 | Le longitudinal fait-il mieux que le statique ? | Même réseau, historique complet contre visite d'ancrage seule ; même instant de prédiction |
| RQ3 | Le modèle est-il robuste aux données manquantes ? | Modalités et visites retirées au moment du test ; entraînement avec et sans *modality dropout* |

## Résultats (jeu synthétique au schéma ADNI, 675 MCI, 5 plis × 3 graines)

| | Résultat | |
|---|---|---|
| **RQ1** | Multimodal **0,887** d'AUC contre 0,767 pour la meilleure modalité seule (cognition) | ΔAUC = +0,118 [0,081 ; 0,153], significatif |
| **RQ2** | Longitudinal 0,887 contre statique 0,892 | pas de gain avec 12 mois d'historique (n.s.) |
| **RQ3** | 0,887 → 0,848 avec 40 % des blocs masqués ; sans cognition : 0,838 | le *modality dropout* aide à p = 0,5 : +0,015 [0,003 ; 0,026] |
| Baselines | LogReg 0,910, HGB 0,894 | le modèle linéaire reste compétitif sur des données tabulaires de cette taille |

Détails, figures et limites : [`docs/resultats.md`](docs/resultats.md). Ces chiffres valident
la méthode ; ce **ne sont pas** des résultats cliniques (il faut ADNI pour conclure).

![RQ1](docs/figures/rq1_auc.png)

## Architecture (vue rapide)

```
visite t :  IRM ─MLP─┐
            PET ─MLP─┤
            COG ─MLP─┼─► self-attention inter-modalités (masque = modalités absentes) ─► h_t
            CLI ─MLP─┤
            LCR ─MLP─┘
séquence :  [h_1, …, h_T] + encodage(Δt)  ─► GRU (séquences de longueur variable)  ─► MLP ─► P(pMCI)
```

## Interface de démonstration

```bash
pip install -e ".[demo]"
alzprog demo                       # ouvre http://localhost:8501
```

L'interface montre les patients de test d'un pli, jamais vus à l'entraînement. On peut
retirer un examen et voir la prédiction changer. Le modèle est entraîné au premier
lancement (environ 30 secondes), puis gardé dans `outputs/demo/`.

![Interface](docs/figures/demo.png)

## Structure du dépôt

```
configs/default.yaml          hyperparamètres et protocole (surchargeables : --set clé=valeur)
src/alzprog/
  data/       synthetic.py    générateur au schéma ADNIMERGE (cascade des biomarqueurs)
              adni.py         chargement et nettoyage d'ADNIMERGE.csv
              oasis.py        chargement d'OASIS-2 longitudinal
              cohort.py       cohorte pMCI/sMCI et étiquettes sans fuite
              dataset.py      tenseurs, masques, normalisation ajustée par pli
              masking.py      perturbations de test (RQ3)
  pipeline/   etl.py          orchestration de l'ETL (pandas ou Spark)
              spark_etl.py    ETL distribué Apache Spark
  models/     encoders.py     un MLP par modalité
              fusion.py       fusion par attention masquée (ou moyenne)
              temporal.py     GRU, Transformer, moyenne ou dernière visite, avec encodage de Δt
              model.py        réseau complet + modality dropout
              cnn3d.py        encodeur 3D-CNN optionnel pour les volumes IRM
  training/   trainer.py      boucle d'entraînement, early stopping
              cv.py           validation croisée 5 plis × graines, par sujet
              metrics.py      AUC, balanced accuracy, …, bootstrap apparié
  demo/                       interface Streamlit (logique dans core.py, affichage dans app.py)
  baselines.py                régression logistique et HistGradientBoosting
  experiments/                protocoles RQ1, RQ2, RQ3 et génération des rapports
tests/                        60 tests pytest (fuite, masques, modèle, ETL Spark = pandas)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"            # ajouter [spark] pour l'ETL Spark (Java 17 ou 21 requis)
pytest                             # tests
```

## Utilisation

```bash
alzprog show-config                                   # configuration résolue
alzprog generate-synthetic                            # data/raw/synthetic_adnimerge.csv
alzprog etl                                           # cohorte, étiquettes, rapport d'attrition
alzprog etl --set data.engine=spark                   # même ETL avec Apache Spark
alzprog train                                         # validation croisée du modèle par défaut
alzprog baselines                                     # régression logistique et HGB
alzprog experiment all                                # RQ1, RQ2, RQ3 -> outputs/<source>/
alzprog demo                                          # interface interactive (extra [demo])
alzprog experiment rq1 --set eval.seeds=[0]           # version rapide
```

### Données réelles

Les accords d'utilisation ADNI et OASIS **interdisent la redistribution** : aucune donnée réelle
n'est dans le dépôt.

- **ADNI** : demander l'accès sur <https://ida.loni.usc.edu>, télécharger `ADNIMERGE.csv` (Study Data → Data & Database), le placer dans `data/raw/`, puis lancer
  `alzprog experiment all --set data.source=adni --set data.raw_path=data/raw/ADNIMERGE.csv`
- **OASIS-2** : `oasis_longitudinal.csv` (<https://sites.wustl.edu/oasisbrains>), puis
  `--set data.source=oasis2 --set data.raw_path=data/raw/oasis_longitudinal.csv --set cohort.history_window=24`

Sans données réelles, le pipeline tourne sur un **jeu synthétique au schéma ADNIMERGE**. Il reproduit
la cascade des biomarqueurs, les valeurs manquantes et les visites irrégulières. Les chiffres
obtenus sur ce jeu valident la méthode ; ils **ne sont pas** des résultats cliniques.

## Workflow Git

Une branche et une PR par fonctionnalité (`docs/…`, `feat/…`), commits au format *Conventional
Commits*, intégration continue (ruff et pytest) sur chaque PR. L'historique est visible dans
l'onglet *Pull requests*.
