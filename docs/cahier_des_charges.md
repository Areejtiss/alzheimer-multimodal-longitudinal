# Cahier des charges — Prédiction multimodale et longitudinale de la progression vers la maladie d'Alzheimer

| Élément | Valeur |
|---|---|
| Projet | Projet 4 — Alzheimer multimodal longitudinal |
| Type | Projet de Deep Learning (recherche appliquée) |
| Version du document | 1.0 |
| Jeux de données | ADNI (principal), OASIS-3, OASIS-1/2 (démarrage), données synthétiques au schéma ADNI (développement et tests) |
| Livrables | Code (dépôt Git), rapport d'expériences, présentation technique de 2 à 3 minutes |

---

## 1. Contexte

La maladie d'Alzheimer (MA) est précédée d'une phase prodromale, le **trouble cognitif léger (MCI)**.
Une partie seulement des patients MCI évolue vers une démence de type Alzheimer en 3 ans
(*MCI progressifs*, pMCI). Les autres restent stables (*MCI stables*, sMCI). Repérer tôt les pMCI
permet d'orienter les essais thérapeutiques et la prise en charge.

Les signes de la maladie apparaissent dans un ordre connu (modèle de la cascade des biomarqueurs,
Jack et al.) : d'abord l'amyloïde (PET AV45, Aβ42 dans le LCR), puis la protéine tau (LCR), puis
l'hypométabolisme (PET FDG), puis l'atrophie (IRM), et enfin le déclin cognitif. Aucune modalité ne
suffit seule. **Ces modalités se complètent**, et c'est leur **évolution dans le temps** qui
renseigne le mieux sur la progression.

Les cohortes ADNI et OASIS-3 sont les références du domaine. Elles posent deux difficultés que le
projet doit traiter de front :

1. **Hétérogénéité** : données d'imagerie, scores cognitifs, données cliniques et biomarqueurs biologiques n'ont ni la même échelle ni la même nature.
2. **Données incomplètes** : le PET et le LCR manquent chez une grande partie des sujets, et les visites sont irrégulières, manquées ou interrompues (abandon).

## 2. Objectifs

### 2.1 Objectif général

Concevoir, entraîner et évaluer un modèle de deep learning qui exploite conjointement
**IRM, PET, cognition, clinique et biomarqueurs** sur **plusieurs visites** pour prédire la
**conversion MCI → MA dans les 36 mois**.

### 2.2 Questions de recherche

| Id | Question | Hypothèse testée | Expérience |
|---|---|---|---|
| **RQ1** | La fusion multimodale améliore-t-elle la prédiction par rapport à une seule modalité ? | AUC(multimodal) > AUC(meilleure modalité seule) | Même architecture, entraînée avec 1 modalité puis avec les 5 |
| **RQ2** | Plusieurs visites améliorent-elles la prédiction par rapport à une visite unique ? | AUC(longitudinal) > AUC(statique) | Même architecture, historique complet contre dernière visite seule |
| **RQ3** | Le modèle reste-t-il robuste quand une modalité ou une visite manque ? | La perte d'AUC reste faible, et la *modality dropout* la réduit | Suppression contrôlée de modalités et de visites au moment du test |

### 2.3 Objectifs secondaires

- Comparer le modèle profond à des **baselines classiques solides** (régression logistique, gradient boosting).
- Fournir un **pipeline Big Data** (Apache Spark) pour la préparation des données, capable de passer à l'échelle (Dritsas et al., 2025).
- Rendre le travail **reproductible** : configuration versionnée, graines fixées, tests automatisés, intégration continue.

## 3. Périmètre

### 3.1 Dans le périmètre

- Données tabulaires longitudinales de type **ADNIMERGE** : volumes IRM FreeSurfer, SUVR PET, scores cognitifs, données démographiques et cliniques, biomarqueurs LCR.
- Tâche de **classification binaire** pMCI / sMCI à horizon fixe (36 mois).
- Modèle profond multimodal et longitudinal, gestion native des données manquantes.
- Baselines, protocole d'évaluation statistique et expériences RQ1, RQ2 et RQ3.
- Pipeline ETL Spark, avec un moteur pandas équivalent pour les machines sans Spark.
- Un encodeur **3D-CNN** optionnel pour les volumes IRM bruts (NIfTI), qui prolonge l'architecture de Rahim et al. (2022).

### 3.2 Hors périmètre

- Prétraitement complet des images brutes (recalage, segmentation FreeSurfer) : on utilise les mesures déjà calculées et publiées par ADNI.
- Diagnostic différentiel entre démences (fronto-temporale, à corps de Lewy, etc.).
- Toute utilisation clinique : le modèle est un **outil de recherche**, pas un dispositif médical.

## 4. Données

### 4.1 Sources

| Source | Accès | Rôle dans le projet |
|---|---|---|
| **ADNI** (ADNIMERGE.csv) | Sur demande (LONI IDA, *Data Use Agreement*) | Jeu principal : 5 modalités, environ 2 400 sujets, visites tous les 6 à 12 mois |
| **OASIS-3** | Sur demande (NITRC / XNAT) | Validation externe (généralisation à un autre site) |
| **OASIS-2** (longitudinal) | Ouvert après inscription | Démarrage du pipeline : IRM et cognition seulement, 150 sujets |
| **Synthétique au schéma ADNI** | Généré par le projet | Développement, tests et intégration continue sans données réelles |

> **Contrainte légale** : les accords d'utilisation ADNI et OASIS **interdisent la redistribution**.
> Aucune donnée réelle n'est versionnée (`data/` est ignoré par Git). Le générateur synthétique
> permet d'exécuter le pipeline de bout en bout dès le clonage du dépôt.

### 4.2 Modalités et variables (schéma ADNIMERGE)

| Modalité | Variables | Taux de présence typique dans ADNI |
|---|---|---|
| **IRM** (morphométrie FreeSurfer) | Hippocampus, Entorhinal, Fusiform, MidTemp, Ventricles, WholeBrain, normalisés par ICV | environ 85 % |
| **PET** | FDG (métabolisme), AV45 (amyloïde) | environ 50 % |
| **Cognition** | MMSE, CDRSB, ADAS11, ADAS13, RAVLT_immediate, FAQ, MOCA | environ 95 % |
| **Clinique et démographie** | AGE, PTGENDER, PTEDUCAT, APOE4 | environ 100 % |
| **Biomarqueurs LCR** | ABETA, TAU, PTAU | environ 40 % |

### 4.3 Définition de la tâche (aucune fuite d'information)

- **Population** : sujets diagnostiqués **MCI** à la visite d'ancrage.
- **Fenêtre d'historique** : visites aux mois 0, 6 et 12 (paramétrable). Le modèle ne voit que ces visites. La dernière visite observée de la fenêtre est la **visite d'ancrage** *t₀*.
- **Étiquette** :
  - **pMCI (1)** : diagnostic « Dementia » à au moins une visite de l'intervalle *]t₀, t₀ + 36 mois]* ;
  - **sMCI (0)** : aucune conversion, et un suivi qui atteint au moins *t₀ + 36 mois* ;
  - **exclu** : sujet sans conversion dont le suivi s'arrête avant 36 mois (donnée censurée, étiquette inconnue), ou sujet déjà dément à *t₀*.
- **Découpage** : **par sujet**, avec stratification sur l'étiquette. Un sujet n'apparaît jamais à la fois dans l'entraînement et dans le test.
- **Normalisation et imputation** : ajustées **uniquement sur le pli d'entraînement**.

## 5. Exigences fonctionnelles

| Id | Exigence | Priorité |
|---|---|---|
| EF-01 | Charger ADNIMERGE, OASIS-2 et le jeu synthétique dans un **format long commun** (sujet, mois, diagnostic, variables) | Must |
| EF-02 | Nettoyer les données : valeurs censurées (`>1700`, `<200`), codes de visite (`bl`, `m06`, etc.) convertis en mois, doublons supprimés | Must |
| EF-03 | Construire la cohorte et les étiquettes selon §4.3, avec un rapport d'attrition (nombre de sujets à chaque filtre) | Must |
| EF-04 | ETL distribué Spark (fenêtres par sujet) avec un moteur pandas équivalent, vérifié par un test | Must |
| EF-05 | Fournir à chaque visite les valeurs, un **masque par variable** et un **masque par modalité** ; gérer les séquences de longueur variable | Must |
| EF-06 | Modèle : encodeurs par modalité, fusion par attention masquée, encodeur temporel tenant compte des écarts de temps, tête de classification | Must |
| EF-07 | *Modality dropout* à l'entraînement pour la robustesse (RQ3) | Must |
| EF-08 | Baselines : régression logistique et HistGradientBoosting, en version statique et en version longitudinale (pente) | Must |
| EF-09 | Validation croisée stratifiée en 5 plis, répétée sur plusieurs graines, early stopping sur un jeu de validation interne | Must |
| EF-10 | Scripts reproductibles RQ1, RQ2 et RQ3 qui produisent des tableaux CSV/Markdown et des figures | Must |
| EF-11 | Comparaisons appariées : intervalle de confiance bootstrap sur l'écart d'AUC | Should |
| EF-12 | Encodeur 3D-CNN optionnel pour les volumes IRM | Could |
| EF-13 | Validation externe sur OASIS-3 | Could (dépend de l'accès aux données) |

## 6. Exigences non fonctionnelles

| Id | Exigence |
|---|---|
| ENF-01 | **Reproductibilité** : configuration YAML versionnée, graines fixées (numpy, torch, python), versions des dépendances déclarées |
| ENF-02 | **Exécution sur CPU** : une expérience complète sur le jeu synthétique en moins de 15 minutes sur un portable |
| ENF-03 | **Qualité** : tests unitaires (pytest), lint (ruff), intégration continue GitHub Actions sur chaque PR |
| ENF-04 | **Traçabilité** : une branche et une PR par fonctionnalité, commits au format *Conventional Commits* |
| ENF-05 | **Confidentialité** : aucune donnée de patient dans le dépôt, identifiants pseudonymisés (RID) |
| ENF-06 | **Lisibilité** : code typé, modules courts, docstrings, README avec la marche à suivre |

## 7. Architecture technique

### 7.1 Vue d'ensemble

```
 ADNIMERGE.csv / OASIS / synthétique
              │
              ▼
 ┌──────────────────────────┐   Spark (ou pandas) : nettoyage, mois,
 │  ETL : format long commun │   cohorte, étiquettes (fonctions de fenêtre)
 └────────────┬─────────────┘
              ▼   parquet : 1 ligne = 1 visite
 ┌──────────────────────────┐   tenseurs [B, T, F] + masques variables,
 │  Dataset longitudinal    │   modalités et visites ; Δt par rapport à t₀
 └────────────┬─────────────┘
              ▼
 ┌────────────────────────────────────────────────────────────┐
 │ Pour chaque visite t :                                     │
 │   IRM ─► MLP ─┐                                            │
 │   PET ─► MLP ─┤  jetons de modalité (+ embedding de type)  │
 │   COG ─► MLP ─┼─► Transformer inter-modal (masque des      │
 │   CLI ─► MLP ─┤      modalités absentes) ─► pooling masqué │
 │   LCR ─► MLP ─┘                    = représentation h_t     │
 │                                                            │
 │ Séquence [h_1 … h_T] + encodage de Δt ─► GRU masqué        │
 │       ─► état à t₀ ─► MLP ─► P(conversion à 36 mois)       │
 └────────────────────────────────────────────────────────────┘
```

### 7.2 Choix justifiés

| Choix | Justification | Alternative écartée |
|---|---|---|
| Mesures IRM issues de FreeSurfer plutôt qu'un CNN 3D sur l'image entière | Environ 800 sujets MCI : un CNN 3D (des millions de paramètres) surapprend. Les volumes hippocampiques et entorhinaux sont des marqueurs validés. Le calcul reste faisable sur CPU. | Un CNN 3D de bout en bout (fourni en module optionnel, EF-12) |
| Un encodeur par modalité | Chaque modalité a son échelle et sa sémantique ; l'architecture reste modulaire, et l'ablation RQ1 se fait simplement | Concaténation précoce (*early fusion*), qui gère mal l'absence de blocs entiers |
| Fusion par **self-attention masquée** entre modalités | Modélise les **interactions entre modalités** (Wang et al., 2024). Une modalité absente est retirée de l'attention, sans imputation artificielle. | Moyenne ou concaténation (pas d'interaction ; il faudrait imputer) |
| Masque par variable en entrée de chaque encodeur | Distingue « valeur nulle » de « valeur manquante » ; le fait qu'un examen manque peut lui-même renseigner | Imputation par la moyenne seule |
| **GRU** avec encodage de Δt | Séquences courtes (≤ 3 visites) et petit échantillon : le GRU a peu de paramètres et reste stable. Δt prend en compte l'irrégularité des visites (Xu et al., 2022). | Transformer temporel (proposé en ablation), LSTM bidirectionnel |
| **Modality dropout** | Simule l'absence de modalités à l'entraînement et rend le modèle robuste aux combinaisons jamais vues (RQ3) | Entraîner un modèle par combinaison de modalités (2⁵ modèles) |
| BCE pondérée par la classe minoritaire | Environ 35 % de pMCI : les classes sont déséquilibrées | Sur-échantillonnage, qui augmente le surapprentissage |
| AUC-ROC comme métrique principale | Ne dépend pas du seuil de décision ; c'est la métrique standard de la littérature pMCI/sMCI | L'accuracy, trompeuse quand les classes sont déséquilibrées |
| Spark pour l'ETL | Fonctions de fenêtre par sujet, qui passent à l'échelle de façon quasi linéaire (Dritsas et al., 2025) | pandas seul (gardé comme moteur de secours) |

## 8. Protocole expérimental

### 8.1 Évaluation commune

- Validation croisée **stratifiée en 5 plis par sujet** × **3 graines**. À l'intérieur de chaque pli d'entraînement, 15 % des sujets servent à la validation (early stopping et choix du seuil).
- Métriques : **AUC-ROC** (principale), AUPRC, balanced accuracy, sensibilité, spécificité, F1, score de Brier.
- Résultats rapportés en moyenne ± écart-type sur les plis et les graines.
- Comparaisons appariées sur les prédictions hors pli (*out-of-fold*) : **IC à 95 % par bootstrap** (1 000 tirages) de ΔAUC. La différence est jugée significative si l'IC ne contient pas 0.

### 8.2 RQ1 — Multimodal contre unimodal

Configurations : {IRM}, {PET}, {COG}, {CLI}, {LCR}, {IRM + PET} (imagerie seule), {toutes les modalités}.
L'architecture et les hyperparamètres sont identiques ; seules les modalités en entrée changent.
Les baselines classiques tournent sur les mêmes plis.

### 8.3 RQ2 — Longitudinal contre statique

- **Statique** : seule la visite d'ancrage *t₀* est fournie au modèle.
- **Longitudinal** : toutes les visites de la fenêtre [0, 12] mois.
- Le même instant de prédiction *t₀* est utilisé dans les deux cas, ce qui rend la comparaison équitable : l'information de la visite d'ancrage est identique, et seul l'historique est ajouté.
- Ablation de l'encodeur temporel : GRU, Transformer ou moyenne.

### 8.4 RQ3 — Robustesse aux données manquantes

Au moment du test seulement, sur un modèle déjà entraîné :
1. **Modalité retirée** : on supprime une modalité à la fois chez tous les sujets.
2. **Retrait aléatoire** : on masque une proportion *p* ∈ {0, 0,1, …, 0,7} des blocs (sujet, visite, modalité).
3. **Visites retirées** : on ne garde que la ou les *k* dernières visites ; on retire au hasard des visites antérieures.

Chaque test est mené sur deux modèles : entraîné **avec** et **sans** *modality dropout*. On trace la courbe AUC = f(*p*).

## 9. Risques et mesures

| Risque | Impact | Mesure |
|---|---|---|
| Accès à ADNI retardé | Bloquant | Générateur synthétique au même schéma, plus OASIS-2 pour démarrer |
| Fuite d'information (diagnostic futur, normalisation globale) | Résultats faux | Découpage par sujet, normalisation ajustée par pli, visites postérieures à *t₀* interdites (tests dédiés) |
| Petit échantillon et surapprentissage | Variance élevée | Petit modèle, dropout, weight decay, early stopping, validation croisée répétée |
| La cognition domine les autres modalités | Gain multimodal faible | Le rapporter honnêtement, et analyser aussi {imagerie + biomarqueurs} sans la cognition |
| Spark difficile à installer sous Windows | Pipeline cassé | Moteur pandas équivalent, testé pour donner la même sortie |
| Résultats sur données synthétiques mal interprétés | Conclusion erronée | Les rapports signalent la source des données ; les conclusions scientifiques exigent ADNI |

## 10. Livrables et critères d'acceptation

| Livrable | Critère d'acceptation |
|---|---|
| Dépôt Git structuré | Une PR par fonctionnalité, intégration continue au vert sur `main` |
| Pipeline de données | `alzprog etl` produit la cohorte et le rapport d'attrition ; les tests anti-fuite passent |
| Modèle | Accepte des modalités et des visites manquantes sans planter ; test de propagation avant/arrière |
| Expériences | `alzprog experiment all` génère les tableaux RQ1, RQ2 et RQ3 et les figures dans `outputs/` |
| Documentation | README (installation, utilisation, résultats), ce cahier des charges, support de présentation |
| Présentation | 2 à 3 minutes, centrée sur les choix techniques ; préparation aux questions |

## 11. Planification (une PR par lot)

| Lot | Branche | Contenu |
|---|---|---|
| L0 | `docs/cahier-des-charges` | Ce document |
| L1 | `feat/project-setup` | Packaging, configuration, CLI, intégration continue, lint |
| L2 | `feat/synthetic-data` | Générateur synthétique au schéma ADNIMERGE (cascade des biomarqueurs) |
| L3 | `feat/data-loading-cohort` | Chargeurs ADNI et OASIS, nettoyage, cohorte et étiquettes, tests anti-fuite |
| L4 | `feat/spark-etl` | ETL Spark et moteur pandas, test d'équivalence |
| L5 | `feat/longitudinal-dataset` | Tenseurs, masques, normalisation par pli, collate |
| L6 | `feat/model` | Encodeurs, fusion, encodeur temporel, CNN 3D optionnel |
| L7 | `feat/training-evaluation` | Entraînement, early stopping, métriques, bootstrap |
| L8 | `feat/baselines` | Régression logistique et HistGradientBoosting |
| L9 | `feat/experiments` | Protocoles RQ1, RQ2 et RQ3, tableaux, figures |
| L10 | `docs/results-presentation` | Résultats, README final, support de présentation |

## 12. Références

1. Wang, Y. et al. (2024). *Predicting long-term progression of Alzheimer's disease using a multimodal deep learning model incorporating interaction effects.* Journal of Translational Medicine.
2. Xu, L. et al. (2022). *Multi-modal sequence learning for Alzheimer's disease progression prediction with incomplete variable-length longitudinal data.* Medical Image Analysis.
3. Belhaj Ali, S. et al. (2025). *Multimodal Self-Supervised Learning for Early Alzheimer's: Cross-Modal MRI–PET, Longitudinal Signals, and Site Invariance.* Diagnostics.
4. Rahim, N. et al. (2022). *Prediction of Alzheimer's progression based on multimodal Deep-Learning-based fusion and visual Explainability of time-series data.* Information Fusion.
5. Dritsas, E. et al. (2025). *Applying Machine Learning on Big Data With Apache Spark.* IEEE Access.
6. Jack, C. R. et al. (2013). *Tracking pathophysiological processes in Alzheimer's disease: an updated hypothetical model of dynamic biomarkers.* The Lancet Neurology.
