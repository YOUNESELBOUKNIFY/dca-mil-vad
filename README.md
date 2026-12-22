# Détection d'anomalies vidéo faiblement supervisée : MIL ranking et optimisation DC

Détection d'anomalies dans des vidéos de surveillance (UCF-Crime) quand seule une étiquette par
vidéo est disponible. Le projet compare une méthode de référence (réseau de neurones + perte
MIL ranking [1]) à une **optimisation de la même perte par DCA** (programmation par différence de
fonctions convexes) pour un modèle linéaire.

![Architecture du projet](images/architecture_v2.png)

## Le problème

On sait seulement si une vidéo contient une anomalie, pas à quel moment. Chaque vidéo est un
« sac » de 32 segments. Le modèle apprend à donner un score plus élevé au segment le plus suspect
d'une vidéo anormale qu'à celui d'une vidéo normale.

## Contribution : une perte DC optimisée par DCA

Pour un score linéaire `<w, x>`, le score maximal d'une vidéo anormale `A(w)` et celui d'une vidéo
normale `B(w)` sont convexes en `w`. La perte s'écrit :

    max(0, 1 - A + B) = max(A, 1 + B) - A        (convexe - convexe)

Elle n'est pas convexe, mais elle est DC. À chaque itération, DCA :

1. fixe le segment le plus suspect de chaque vidéo anormale (linéarisation de `A`) ;
2. résout le problème convexe obtenu, par plans sécants, avec une erreur contrôlée par dualité.

La fonction objectif diminue à chaque itération et aucun taux d'apprentissage n'est à régler.
Les détails sont en tête de `vad/dca.py`.

## Lancer

    pip install -r requirements.txt
    python -m pytest -q tests              # vérifie les formules
    python experiences.py --synthetique    # essai sur données artificielles
    python telecharger.py                  # caractéristiques UCF-Crime (437 Mo)
    python experiences.py --data data/ucf  # expériences réelles

Sur Google Colab : `notebook_colab.ipynb`.

## Résultats sur UCF-Crime

Caractéristiques I3D (RGB + flux optique), 1 610 vidéos d'entraînement, 290 vidéos de test.
AUC ROC globale au niveau des frames.

| Méthode | AUC frames (%) | F finale | Temps (s) |
|---|---|---|---|
| MLP (méthode de référence) | 83,69 ± 0,02 | - | 9,7 |
| Linéaire + Adagrad (meilleur des 4 taux) | 83,33 | 0,3322 | 15,4 |
| **Linéaire + DCA** | **83,37** | 0,3329 | 5,6 |

MLP : moyenne ± écart-type sur 3 graines. Modèles linéaires : `mu = 0,003`, choisi sur une
validation. Adagrad utilise un budget fixe de 300 passages ; DCA s'arrête seul.

![Convergence de DCA et d'Adagrad](images/convergence.png)

- **DCA contre Adagrad.** Même AUC. DCA descend à chaque itération et s'arrête après environ
  80 passages, sans taux d'apprentissage. Adagrad avec son meilleur taux atteint un F un peu plus
  bas (0,3322 contre 0,3329), mais il a fallu essayer 4 taux pour le trouver ; avec le taux 10,
  il reste bloqué à 0,387.
- **Modèle linéaire.** Il perd seulement 0,3 point face au MLP : les caractéristiques I3D sont
  presque séparables linéairement.

![Scores d'anomalie du modèle DCA](images/scores.png)

Sur RoadAccidents001, les scores restent élevés après l'accident. Une hypothèse : la scène reste
visiblement anormale, alors que seule la collision est annotée.

## Protocole

- AUC globale au niveau des frames, sur toutes les frames de test réunies.
- `mu` est choisi sur 20 % de l'entraînement, jamais sur le test.
- Caractéristiques issues d'un
  [miroir Hugging Face](https://huggingface.co/datasets/nmcnamee24/ucf-crime-rgb-flow-features)
  qui ne documente pas exactement leur extraction. Les données ne sont pas incluses dans ce dépôt.

## Limites

- DCA converge vers un point critique, pas forcément le minimum global. Depuis `w = 0`, il reste
  bloqué : le point de départ est la différence des moyennes des segments anormaux et normaux.
- Un Adagrad bien réglé atteint un F proche, parfois plus bas. L'intérêt de DCA est la descente
  garantie sans réglage.
- `mu = 0,003` était la plus petite valeur testée ; la grille va désormais jusqu'à 0,0003.
- Le modèle DCA est linéaire. L'étendre à un réseau de neurones est la suite naturelle.

## Suites possibles

Perte tronquée (aussi DC) contre les étiquettes erronées ; adaptation à une nouvelle caméra avec
peu de données ; DCA stochastique pour les grands jeux de données.

## Références

[1] W. Sultani, C. Chen, M. Shah. Real-world Anomaly Detection in Surveillance Videos. CVPR 2018.
(Méthode de référence et jeu de données UCF-Crime.)

[2] H. A. Le Thi, T. Pham Dinh. DC Programming and DCA: Thirty Years of Developments.
Mathematical Programming, 2018.

[3] A. Astorino et al. SVM-Based Multiple Instance Classification via DC Optimization.
Algorithms, 2019.