# Comparaison des configurations

Fichier produit par `python -m evaluation.run`. Seuil de score choisi sur le split dev (254 images), précision et rappel à IoU >= 0,5 mesurés sur le split test (509 images). Fausses détections : boîtes cup ou cell phone prédites sur les images sans aucune des deux classes. Latence : appel complet (décodage, prétraitement, inférence, post-traitement), mesurée sur les 763 images.

## Split test

| Configuration | Seuil | Précision cup | Rappel cup | Précision cell phone | Rappel cell phone | Fausses détections (boîtes) | Images sans cible avec fausse détection | Latence médiane, 763 images (ms) | Latence au 95e centile, 763 images (ms) |
|---|---|---|---|---|---|---|---|---|---|
| dfine_small | 0,50 | 0,693 | 0,584 | 0,709 | 0,571 | 12 | 10 sur 133 | 126,0 | 189,6 |
| dfine_nano | 0,45 | 0,621 | 0,522 | 0,622 | 0,451 | 14 | 11 sur 133 | 57,8 | 67,9 |

Intervalles de confiance à 95 % sur le split test (bootstrap : 1000 tirages des images avec remise, graine 0) :

| Configuration | Précision cup | Rappel cup | Précision cell phone | Rappel cell phone |
|---|---|---|---|---|
| dfine_small | 0,646 à 0,743 | 0,528 à 0,643 | 0,641 à 0,776 | 0,497 à 0,648 |
| dfine_nano | 0,568 à 0,670 | 0,457 à 0,591 | 0,545 à 0,705 | 0,375 à 0,536 |

## Différence entre configurations (split test, bootstrap apparié)

Les deux configurations sont évaluées sur les mêmes images : chaque tirage (1000 tirages, graine 0) reprend les mêmes images pour les deux, et l'intervalle porte sur la différence. Un intervalle qui ne contient pas 0 indique une différence au niveau de confiance de 95 %.

| Comparaison | Classe | Mesure | Différence | Intervalle de confiance à 95 % |
|---|---|---|---|---|
| dfine_small moins dfine_nano | cup | précision | 0,072 | 0,029 à 0,119 |
| dfine_small moins dfine_nano | cup | rappel | 0,062 | 0,011 à 0,105 |
| dfine_small moins dfine_nano | cell phone | précision | 0,087 | 0,021 à 0,153 |
| dfine_small moins dfine_nano | cell phone | rappel | 0,120 | 0,046 à 0,191 |

## Les 763 images (dev et test, pour information)

| Configuration | Seuil | Précision cup | Rappel cup | Précision cell phone | Rappel cell phone | Fausses détections (boîtes) | Images sans cible avec fausse détection |
|---|---|---|---|---|---|---|---|
| dfine_small | 0,50 | 0,687 | 0,614 | 0,695 | 0,565 | 28 | 20 sur 200 |
| dfine_nano | 0,45 | 0,627 | 0,549 | 0,642 | 0,492 | 23 | 16 sur 200 |

## AP50 (pycocotools)

AP50 : précision moyenne à IoU 0,5 sur toute la courbe précision-rappel, détections de score >= 0,05. Dernière colonne : nombres de vrais et de faux positifs au seuil choisi identiques entre evaluation/matching.py et pycocotools, sur les 763 images.

| Configuration | AP50 cup (test) | AP50 cell phone (test) | AP50 cup (763) | AP50 cell phone (763) | Décomptes identiques à pycocotools |
|---|---|---|---|---|---|
| dfine_small | 0,654 | 0,603 | 0,676 | 0,609 | oui |
| dfine_nano | 0,569 | 0,507 | 0,588 | 0,538 | oui |

## Latence par image

Médiane et 95e centile sur les 763 images, une mesure par image. Échauffement : avant la boucle, les 10 premières images de la sélection passent une fois sans chronométrage ; la boucle chronomètre ensuite les 763 images, y compris ces 10. Les configurations sont mesurées l'une après l'autre, dans un seul processus. Appel complet : décodage, prétraitement, inférence ONNX Runtime et post-traitement (lecture du fichier exclue). Inférence seule : InferenceSession.run. Produit matriciel : débit d'un produit de deux matrices 1024 x 1024 en float32 (NumPy), mesuré avant et après chaque configuration ; une baisse signale un ralentissement du processeur.

| Configuration | Threads | Appel complet, médiane (ms) | Appel complet, 95e centile (ms) | Inférence seule, médiane (ms) | Inférence seule, 95e centile (ms) | Produit matriciel avant (GFLOP/s) | Produit matriciel après (GFLOP/s) |
|---|---|---|---|---|---|---|---|
| dfine_small | 8 | 126,0 | 189,6 | 114,4 | 171,8 | 330 | 347 |
| dfine_nano | 8 | 57,8 | 67,9 | 47,4 | 56,2 | 395 | 280 |

Machine : Intel(R) Core(TM) i7-14650HX, 16 cœurs physiques, 24 processeurs logiques, 31,7 Gio de mémoire, Windows 11 (build 26300), Python 3.11.9, ONNX Runtime 1.30.0. Mesure du 2026-11-29T21:05:21+01:00.
