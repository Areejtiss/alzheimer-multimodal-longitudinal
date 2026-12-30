# Présentation technique (2 à 3 minutes) et préparation aux questions

Format de la validation : 10 minutes au total, dont 2 à 3 minutes de présentation, puis des questions
techniques sur le travail et les choix. À l'oral, on montre le dépôt GitHub : README, puis
`docs/resultats.md` pour les figures, et si on le demande, le code et les PRs.

---

## Script (environ 2 min 45 s, environ 380 mots)

**1. Le problème (20 s)**
« On veut prédire, chez un patient MCI, s'il va évoluer vers la maladie d'Alzheimer dans les 36 mois.
On utilise cinq modalités : IRM, PET, cognition, clinique et LCR, sur trois visites : mois 0, 6 et 12.
Le problème est double : les modalités sont hétérogènes, et beaucoup de données manquent. Dans ADNI,
le PET manque chez environ la moitié des sujets, le LCR chez plus de la moitié. »

**2. Données et pipeline (35 s)**
« ADNI ne peut pas être redistribué. J'ai donc écrit un générateur au schéma exact d'ADNIMERGE, qui
reproduit la cascade des biomarqueurs, les valeurs manquantes et les abandons. Brancher ADNI ne
demande qu'un paramètre. L'ETL existe en pandas et en Spark, et un test vérifie que les deux donnent
la même sortie. Le point clé est l'étiquetage **sans fuite** : on fixe un instant de prédiction t₀,
seules les visites avant t₀ sont des entrées, et les sujets stables suivis moins de 36 mois sont
exclus, parce que leur étiquette est inconnue. »

**3. Architecture et choix (50 s)**
« Chaque modalité a son propre petit MLP. Il reçoit les valeurs **et** leur masque, pour distinguer
"zéro" de "absent". Les modalités d'une visite sont fusionnées par une self-attention **masquée** :
une modalité absente est simplement retirée de l'attention, sans imputation, et l'attention modélise
les interactions entre modalités. Les visites passent ensuite dans un GRU qui reçoit l'écart de temps,
parce que les visites sont irrégulières. Enfin, le *modality dropout* cache des modalités pendant
l'entraînement, pour la robustesse. Le modèle a 31 000 paramètres : c'est volontaire, avec 675 sujets.
C'est aussi pour cela que je n'ai pas entraîné de CNN 3D sur l'IRM brute ; le module existe, mais
il surapprendrait. »

**4. Résultats (50 s)**
« L'évaluation utilise 5 plis par sujet et 3 graines, avec des plis identiques pour toutes les
méthodes et un bootstrap apparié.
- **RQ1** : le multimodal atteint 0,887 d'AUC, contre 0,767 pour la meilleure modalité seule, et le gain est significatif.
- **RQ2** : l'historique de 12 mois n'apporte rien : sur un an, le changement est du même ordre que le bruit de mesure. Je le rapporte tel quel.
- **RQ3** : la performance baisse progressivement, à 0,85 avec 40 % des données masquées, et le *modality dropout* apporte un gain significatif quand les données manquent beaucoup.

Une régression logistique fait légèrement mieux, à 0,91. C'est un résultat honnête : sur des données
tabulaires de cette taille, un modèle linéaire est très fort. »

**5. Limites (10 s)**
« Les données sont synthétiques : la méthode est validée, et la conclusion clinique passe par ADNI.
La prochaine étape est un historique de 24 mois et une validation externe sur OASIS-3. »

---

## Questions probables et réponses

**Pourquoi l'AUC et pas l'accuracy ?**
Les classes sont déséquilibrées (43 % de pMCI) et l'AUC ne dépend pas du seuil. On donne aussi la
balanced accuracy, avec un seuil de Youden choisi sur la validation, jamais sur le test.

**Comment évites-tu les fuites de données ?**
J'applique quatre règles : (1) découpage par sujet ; (2) seules les visites de mois ≤ t₀ sont des
entrées, et le diagnostic n'en fait jamais partie ; (3) le scaler est ajusté sur les sujets
d'entraînement de chaque pli ; (4) le seuil et l'early stopping utilisent un split de validation
interne. Un test corrompt toutes les visites futures et vérifie que les entrées ne changent pas.

**Pourquoi exclure les sujets censurés ?**
Un sujet stable suivi 18 mois peut convertir au mois 30. Le compter comme sMCI créerait de faux
négatifs dans les étiquettes. Ces sujets sont comptés dans le rapport d'attrition (461 exclus).

**Pourquoi l'attention plutôt qu'une concaténation des modalités ?**
La concaténation oblige à imputer des blocs entiers (le PET manque chez 45 % des sujets), alors que
l'attention avec *key padding mask* les ignore proprement. Elle modélise aussi les interactions : par
exemple, une atrophie n'a pas le même sens selon le statut amyloïde. La fusion par moyenne est
disponible en ablation.

**Pourquoi un GRU et pas un Transformer ou un LSTM ?**
Trois visites au maximum et 675 sujets : le GRU a moins de paramètres qu'un LSTM, et un Transformer
n'apporte rien sur des séquences aussi courtes. C'est mesuré : GRU 0,887, Transformer 0,890, moyenne
0,886, sans différence significative.

**Comment le modèle gère-t-il un patient sans PET ?**
Le masque de modalité vaut 0 : le jeton PET est exclu de l'attention, et la fusion se fait sur les
modalités présentes. C'est le cas normal, pas une exception. Le *modality dropout* a appris au réseau
à fonctionner ainsi.

**Pourquoi le modèle profond ne bat-il pas la régression logistique ?**
Il y a 675 sujets, des variables déjà résumées (des volumes, pas des images) et des relations surtout
monotones : c'est le terrain idéal d'un modèle linéaire régularisé. J'ai vérifié que l'écart ne vient
pas d'un mauvais early stopping (ablation : +0,005, non significatif). L'intérêt du réseau est
ailleurs : il gère nativement les données manquantes et les visites de longueur variable, et il peut
intégrer des modalités brutes (le CNN 3D) là où un modèle linéaire ne peut pas. Le dire est plus
crédible que de surajuster le réseau sur le test.

**Pourquoi RQ2 est-elle négative ?**
Douze mois, c'est court : environ 3 % d'atrophie par an chez un pMCI, à peu près le bruit de mesure
d'une visite. Et l'état à t₀ contient déjà l'essentiel. La preuve : si on retire au test les visites
antérieures, l'AUC du GRU ne bouge pas. Pour vraiment tester l'hypothèse, il faut un historique de
24 mois ou plus sur ADNI, ce qui se fait avec un paramètre.

**Les données synthétiques, ce n'est pas tricher ?**
Non, à condition de le dire, et c'est écrit partout. Elles valident la chaîne complète et le
protocole statistique. Le générateur n'a pas été réglé pour favoriser une hypothèse : RQ2 est
d'ailleurs négative. ADNI se branche avec `--set data.source=adni`.

**Pourquoi Spark si les données tiennent en mémoire ?**
C'est l'exigence « pipeline Big Data » du sujet (Dritsas et al., 2025). Le traitement est partitionné
par sujet, avec des fonctions de fenêtre et des agrégations, donc il passe à l'échelle de façon
quasi linéaire si on ajoute des cohortes (UK Biobank, multi-sites). Le test d'équivalence Spark =
pandas garantit qu'on ne change pas les résultats en changeant de moteur.

**Pourquoi le bootstrap apparié et pas un t-test sur les plis ?**
Les plis se recouvrent entre graines, et leurs scores ne sont pas indépendants. Le bootstrap apparié
compare les deux modèles sur exactement les mêmes sujets : la variance due aux sujets s'annule.

**Comment as-tu choisi les hyperparamètres ?**
Ce sont des valeurs standard pour un petit modèle (d = 32, dropout de 0,2, AdamW à 1e-3), fixées
avant les expériences et identiques pour toutes les configurations. Je n'ai pas fait de recherche
d'hyperparamètres sur le test : une recherche propre demanderait une validation croisée imbriquée
(*nested CV*).

**Et l'explicabilité ?**
`modality_attention()` renvoie les poids d'attention par modalité pour chaque patient, à la visite
t₀. Les baselines linéaires donnent aussi des coefficients interprétables. On pourrait ajouter SHAP.

**Que ferais-tu avec plus de temps ?**
1. ADNI réel, avec un historique de 24 mois. 2. Une validation externe sur OASIS-3. 3. Le CNN 3D
pré-entraîné en auto-supervisé IRM-PET (Belhaj Ali et al., 2025). 4. Une perte de survie
(*time-to-conversion*) plutôt qu'une classification binaire, pour exploiter les sujets censurés au
lieu de les exclure.

---

## À montrer pendant la démonstration (si on la demande)

```bash
alzprog show-config                       # configuration
alzprog etl                               # attrition et cohorte
pytest -q                                 # 51 tests (fuite, masques, modèle, Spark = pandas)
alzprog experiment rq3 --set eval.seeds=[0]
```
Et l'onglet **Pull requests** du dépôt : une PR par fonctionnalité, avec la CI.
