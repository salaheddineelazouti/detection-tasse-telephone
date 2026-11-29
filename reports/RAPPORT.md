# Rapport technique : détection de tasses et de téléphones

Le service détecte deux classes COCO, cup (tasse) et cell phone (téléphone portable), avec un détecteur préentraîné exécuté sur CPU. Les chiffres des sections 2 à 4 sont produits par `python -m evaluation.run` (section 5.2) et copiés des fichiers de `results/`. Les exceptions, dont les mesures exploratoires des sections 1.2 et 3.3, sont listées en section 5.2.

Abréviations : VP (vrai positif, boîte prédite appariée à une boîte de référence), FP (faux positif, boîte prédite sans référence), FN (faux négatif, référence sans prédiction). Précision = VP / (VP + FP), rappel = VP / (VP + FN), F1 = moyenne harmonique des deux. IoU (intersection sur union) : aire de l'intersection de deux boîtes divisée par l'aire de leur union.

## 1. Modèle

### 1.1 Modèle retenu

D-FINE small (Peng et al., 2024, arXiv:2410.13842) est un détecteur de la famille DETR (detection transformer). Ses 300 requêtes d'objet (object queries : vecteurs appris du décodeur) produisent chacune une boîte et un score par classe. Il n'utilise pas de suppression des non-maxima (NMS, élimination des boîtes redondantes qui se chevauchent) en post-traitement.

| Élément | Valeur |
|---|---|
| Poids | `ustc-community/dfine-small-coco` (Hugging Face) |
| Révision figée | `f79e65b5fbb33ceb9d3ebba042955d7410c608f8` |
| Licence des poids | Apache-2.0 |
| Données d'entraînement | COCO train2017, sans préentraînement sur Objects365 |
| Format servi | ONNX (format d'échange de réseaux de neurones) |
| Version du jeu d'opérateurs ONNX (opset) | 17 |
| Entrée | 1 × 3 × 640 × 640, taille fixe |
| Conversion | `scripts/export_onnx.py`, poids inchangés |
| Moteur d'exécution | ONNX Runtime, CPU |
| Contrôle au chargement | Empreinte SHA-256 comparée à `models/models.json` |

La licence et les données d'entraînement viennent de la fiche du modèle sur Hugging Face. La seconde configuration comparée, D-FINE nano (`ustc-community/dfine-nano-coco`, révision `066438d3d8f0da137a37b38fdf3368fd4afceced`), a la même licence, les mêmes données d'entraînement et le même format.

Les fichiers ONNX sont redistribués dans `models/` avec `NOTICE.txt` (origine, révisions, modification) et le texte de la licence Apache-2.0. Les 763 images évaluées viennent de val2017 et n'ont pas servi à l'entraînement. La fiche indique que les auteurs ont validé le modèle sur val2017 : si ce jeu a servi au choix du point de contrôle (checkpoint : état des poids publié), les mesures peuvent être optimistes.

### 1.2 Alternatives écartées

Mesures exploratoires : PyTorch, une seule image (COCO 1268), 20 à 30 passages après échauffement, prétraitement et post-traitement inclus. L'état du processeur n'était pas contrôlé, et un ralentissement du processeur a été constaté ensuite sur cette machine (section 2.7). Seul le facteur de latence par rapport à D-FINE small, mesuré avec le même nombre de threads, est donc retenu.

| Modèle | Latence relative à D-FINE small | Threads | Raison | Statut |
|---|---|---|---|---|
| D-FINE nano | × 0,34 | 16 | Rappel plus faible sur les petits objets (150 images) | Seconde configuration comparée |
| RT-DETRv2 R18 | × 1,13 | 16 | Plus lent ; rappel cup plus faible (150 images, seuils 0,3 à 0,5) | Écarté |
| RT-DETR R18 | × 1,22 | 16 | Plus lent ; précision non mesurée | Écarté |
| RT-DETR R50 | × 2,29 | 16 | Plus lent ; précision non mesurée | Écarté |
| Faster R-CNN MobileNetV3 | × 2,31 | 8 | Plus lent ; précision non mesurée | Écarté |
| Faster R-CNN R50 v2 | × 17,4 | 8 | Médiane de plusieurs secondes, hors budget | Écarté |
| YOLOv8 / YOLO11 (Ultralytics) | Non mesuré | Non mesuré | Licence AGPL-3.0 : obligation d'offrir le code source aux utilisateurs d'un service réseau (article 13), sauf licence commerciale Ultralytics | Écarté |

Les rappels cités viennent d'un sous-ensemble de 150 images tirées des 763 (graine 0), évalué en PyTorch aux seuils 0,3, 0,4 et 0,5.

### 1.3 Correspondance des classes

Le modèle produit 80 classes d'indices contigus 0 à 79 (`id2label` de la configuration Hugging Face, copié dans `models/models.json`). COCO utilise des identifiants de catégorie non contigus de 1 à 90.

| Classe | Indice du modèle | Identifiant de catégorie COCO |
|---|---|---|
| cup | 41 | 47 |
| cell phone | 67 | 77 |

Le service cherche les indices par nom dans `id2label` (liste `TARGET_LABELS` de `app/config.py`). L'évaluation lit les catégories COCO par nom. Un test vérifie que le modèle a 80 classes, comme COCO, et que les indices de cup (41) et de cell phone (67) sont leur rang dans les catégories COCO triées par identifiant. Six noms de la configuration Hugging Face diffèrent de COCO (motorbike, aeroplane, sofa, pottedplant, diningtable, tvmonitor) ; les deux classes cibles ont le même nom des deux côtés.

### 1.4 Prétraitement et post-traitement

Le code (`app/imaging.py`, `app/detector.py`) reproduit le processeur d'images Hugging Face du modèle (`RTDetrImageProcessor`), en NumPy et Pillow, sans PyTorch.

1. Décodage par Pillow, format détecté d'après le contenu ; conversion en RGB 8 bits (canal alpha ignoré, PNG 16 bits divisé par 257, niveaux de gris et CMJN convertis). L'orientation EXIF n'est pas appliquée : les boîtes sont dans la grille de pixels stockée, qui est aussi le repère des annotations COCO.
2. Redimensionnement à 640 × 640 px, interpolation bilinéaire, sans conserver le rapport largeur/hauteur.
3. Multiplication des valeurs par 1/255, sans normalisation par moyenne et écart-type ; tenseur float32 au format NCHW (lot, canaux, hauteur, largeur).
4. Sigmoïde sur les logits (scores avant sigmoïde), puis sélection des 300 meilleurs couples (requête d'objet, classe) parmi 300 × 80.
5. Conservation des seules classes cup et cell phone de score supérieur ou égal au seuil.
6. Conversion (centre x, centre y, largeur, hauteur) normalisée vers (x_min, y_min, x_max, y_max) en pixels de l'image reçue, puis rognage des boîtes aux bords de l'image.
7. Tri par score décroissant.

Trois écarts séparent ce code de Hugging Face. Deux sont voulus : le seuil inclusif (Hugging Face garde score > seuil) et le rognage des boîtes. Le troisième vient du redimensionnement, fait par Pillow au lieu de torchvision : sur 20 images COCO, les valeurs des pixels diffèrent d'au plus un niveau sur 255, et aucune détection ne change au seuil 0,3 (`models/export_check_<nom>.json`, écrit par `scripts/export_onnx.py`). Un test compare le post-traitement à `post_process_object_detection` de Hugging Face.

## 2. Protocole d'évaluation

### 2.1 Données et split dev/test

Les 763 images de `selection_coco_val2017.txt` et `instances_val2017.json` sont téléchargées depuis images.cocodataset.org par `scripts/download_coco.py`. Le script vérifie le décodage et les dimensions de chaque image et les effectifs (563 images avec une classe cible, 200 sans). Il enregistre les empreintes SHA-256 dans `data/coco/manifest.json`, et `--verify-only` les compare ensuite à ce manifeste.

Le split est stratifié sur quatre groupes d'images (graine du générateur aléatoire 2026, un tiers de chaque groupe en dev) et versionné dans `evaluation/splits/`. Effectifs affichés par `python -m evaluation.splits`, qui réécrit aussi les fichiers du split (contenu identique : `--check` confirme la reproduction) :

| Groupe | Dev | Test |
|---|---|---|
| cup seule | 116 | 233 |
| cell phone seul | 59 | 118 |
| les deux classes | 12 | 25 |
| aucune des deux | 67 | 133 |
| Total | 254 | 509 |

Le split dev sert uniquement au choix du seuil. Les résultats rapportés sont ceux du split test.

### 2.2 Appariement des boîtes

`evaluation/matching.py` applique la règle de COCOeval (classe d'évaluation de la bibliothèque pycocotools), par image et par classe. L'appariement est glouton et un à un : les prédictions sont parcourues par score décroissant, et chacune est appariée à la référence non encore appariée de plus forte IoU si cette IoU est au moins 0,5. Une prédiction non appariée est un FP, une référence non appariée est un FN. Les boîtes « crowd » (groupes d'objets) sont ignorées ; il n'y en a aucune pour cup et cell phone dans les 763 images.

### 2.3 Seuil de score

Le seuil est choisi sur le split dev, sur la grille 0,10 à 0,90 par pas de 0,05. Critère : maximum de la moyenne des F1 de cup et de cell phone ; en cas d'égalité, le seuil le plus haut. Le même seuil s'applique aux deux classes. Les seuils choisis sont dans `results/metrics_<config>.json` (champ `threshold.chosen`) et dans `models/models.json`, où le service les lit.

### 2.4 Images sans objet

Les images sans aucune annotation cup ni cell phone (133 en test, 200 au total) donnent deux chiffres : le nombre de boîtes prédites et le nombre d'images avec au moins une fausse détection.

### 2.5 Intervalles de confiance

Bootstrap : rééchantillonnage des 509 images de test avec remise, 1000 tirages, graine 0. À chaque tirage, précision et rappel sont recalculés à partir des sommes de VP, FP et FN. L'intervalle de confiance à 95 % va du 2,5e au 97,5e centile des valeurs obtenues (méthode des centiles). Pour comparer les deux configurations, le bootstrap est apparié : chaque tirage reprend les mêmes images pour les deux configurations, et l'intervalle porte sur la différence.

### 2.6 Contrôle croisé avec pycocotools

Sur les détections mises en cache (score ≥ 0,05), pycocotools calcule l'AP50 par classe (précision moyenne sur la courbe précision-rappel à IoU 0,5). Les nombres de VP et de FP au seuil choisi sont comparés à ceux de `evaluation/matching.py` : ils sont identiques pour les deux configurations (dernière colonne du tableau AP50 de `results/comparison.md`).

### 2.7 Conditions de mesure de la latence

- Machine : Intel Core i7-14650HX, 8 cœurs performants (P-cores) et 8 cœurs basse consommation (E-cores), 24 processeurs logiques ; Windows 11 ; versions dans la dernière ligne de `results/comparison.md`.
- ONNX Runtime : 8 threads pour une inférence (`intra_op_num_threads`), 1 thread entre opérateurs, mode séquentiel.
- Un seul processus ; les deux configurations sont mesurées l'une après l'autre.
- Échauffement : avant la boucle, les 10 premières images de la sélection passent une fois sans chronométrage ; la boucle chronomètre ensuite une fois chacune des 763 images, y compris ces 10.
- Appel complet : décodage, prétraitement, inférence et post-traitement. La lecture du fichier, HTTP et la sérialisation JSON sont exclus.
- Inférence seule : appel `InferenceSession.run`.
- Médiane et 95e centile (valeur sous laquelle tombent 95 % des mesures, interpolation linéaire de NumPy).

Sur cet ordinateur portable, le processeur ralentit sous charge prolongée (bridage thermique ou mode d'économie d'énergie, cause non identifiée). Lors des mesures exploratoires (non conservées dans `results/`), le débit d'un produit matriciel a varié d'un facteur allant jusqu'à 8 au cours d'une même évaluation, alors que psutil lisait toujours 2200 MHz. `evaluation/machine.py` mesure donc ce débit (produit de deux matrices 1024 × 1024 en float32, en GFLOP/s) avant et après chaque configuration. Une baisse entre les deux mesures indique que le processeur a ralenti pendant la mesure de latence.

## 3. Résultats

### 3.1 Comparaison des deux configurations

Les deux configurations ont la même famille de modèle, le même prétraitement, le même moteur et 8 threads ; elles diffèrent par la taille du modèle et par le seuil, choisi sur dev pour chacune. Split test (copie de `results/comparison.md`) :

| Configuration | Seuil | Précision cup | Rappel cup | Précision cell phone | Rappel cell phone | Fausses détections (boîtes) | Images sans cible avec fausse détection | Latence médiane, 763 images (ms) | Latence au 95e centile, 763 images (ms) |
|---|---|---|---|---|---|---|---|---|---|
| dfine_small | 0,50 | 0,693 | 0,584 | 0,709 | 0,571 | 12 | 10 sur 133 | 126,0 | 189,6 |
| dfine_nano | 0,45 | 0,621 | 0,522 | 0,622 | 0,451 | 14 | 11 sur 133 | 57,8 | 67,9 |

Latence de l'inférence seule et débit du produit matriciel (même fichier) :

| Configuration | Inférence seule, médiane (ms) | Inférence seule, 95e centile (ms) | Produit matriciel avant (GFLOP/s) | Produit matriciel après (GFLOP/s) |
|---|---|---|---|---|
| dfine_small | 114,4 | 171,8 | 330 | 347 |
| dfine_nano | 47,4 | 56,2 | 395 | 280 |

Le débit reste stable pendant la mesure de dfine_small (330 puis 347 GFLOP/s). Il baisse de 395 à 280 GFLOP/s pendant celle de dfine_nano : le processeur a ralenti pendant cette mesure, et la latence de dfine_nano est surestimée d'une quantité non mesurée.

### 3.2 Différences appariées et rappel par taille

Bootstrap apparié, split test (`results/paired_bootstrap.json`) :

| Comparaison | Classe | Mesure | Différence | Intervalle de confiance à 95 % |
|---|---|---|---|---|
| dfine_small moins dfine_nano | cup | précision | 0,072 | 0,029 à 0,119 |
| dfine_small moins dfine_nano | cup | rappel | 0,062 | 0,011 à 0,105 |
| dfine_small moins dfine_nano | cell phone | précision | 0,087 | 0,021 à 0,153 |
| dfine_small moins dfine_nano | cell phone | rappel | 0,120 | 0,046 à 0,191 |

Chaque configuration est évaluée à son propre seuil. Les quatre intervalles excluent 0 : dfine_small est meilleur sur les deux classes, en précision et en rappel. Les intervalles calculés séparément pour chaque configuration se chevauchent (`results/comparison.md`) ; ils ne mesurent pas la différence, car ils ignorent que les deux configurations voient les mêmes images.

Rappel par taille sur le split test (`results/metrics_<config>.json`, champ `recall_by_size`). Tailles COCO d'après le champ `area` de l'annotation (aire du masque de segmentation, pas de la boîte) : petit si aire < 32² px², moyen si aire < 96² px², grand au-delà.

| Classe | Taille | Références | Rappel dfine_small | Rappel dfine_nano |
|---|---|---|---|---|
| cup | petit | 280 | 0,404 | 0,257 |
| cup | moyen | 238 | 0,718 | 0,752 |
| cup | grand | 66 | 0,864 | 0,818 |
| cell phone | petit | 107 | 0,458 | 0,271 |
| cell phone | moyen | 50 | 0,700 | 0,740 |
| cell phone | grand | 18 | 0,889 | 0,722 |

L'écart de rappel entre les deux modèles vient surtout des petits objets.

### 3.3 Recommandation et budget de latence

Configuration recommandée : dfine_small, ONNX Runtime, 8 threads, seuil 0,50. Sa latence médiane (section 3.1) est sous le budget de 500 ms par image, et l'intervalle de confiance à 95 % de chacune des quatre différences avec dfine_nano exclut 0 (section 3.2). dfine_nano reste une option si le budget devient plus strict ou si le service doit traiter plusieurs images en parallèle sur la même machine.

Leviers examinés pour tenir le budget :

| Levier | Mesure | Effet observé | Statut |
|---|---|---|---|
| Taille du modèle | dfine_nano contre dfine_small, 763 images | Section 3.1 | small retenu, nano comparé |
| Moteur d'exécution | ONNX Runtime contre PyTorch, même processus, ordre alterné | ONNX Runtime environ 2 fois plus rapide | ONNX Runtime retenu |
| Nombre de threads | 8 contre la valeur par défaut d'ONNX Runtime (16 ici) | 8 threads 1,7 à 1,9 fois plus rapides | 8 threads retenus |
| Résolution d'entrée | Non modifiée (640 × 640) | Non mesuré | 640 conservée |

Les mesures du moteur et du nombre de threads sont exploratoires, comme celles de la section 1.2 : seuls les facteurs entre configurations mesurées en alternance sont retenus. La valeur par défaut d'ONNX Runtime est ici un thread par cœur physique, E-cores compris ; hypothèse : le travail réparti à parts égales attend les cœurs les plus lents. Avec ONNX Runtime, ni le service ni l'image Docker ne dépendent de PyTorch.

La résolution de 640 px est celle de l'entraînement, et le budget est tenu sans la réduire. Les petits objets sont la première cause de FN (section 4.1) : une entrée plus petite réduirait encore leur taille en pixels.

## 4. Analyse d'erreurs

### 4.1 Vue d'ensemble (dfine_small, split test)

Sources : `results/metrics_dfine_small.json` (champ `errors_summary.test`) et `results/errors_dfine_small.csv`. Les FP sont classés selon des catégories adaptées de TIDE (décomposition des erreurs de détection, Bolya et al., 2020), avec ses seuils d'IoU 0,1 et 0,5. Les catégories sont testées dans cet ordre :

| Catégorie | Nom dans le CSV | Règle |
|---|---|---|
| Doublon | `duplicate` | IoU ≥ 0,5 avec une référence de la même classe déjà appariée |
| Localisation | `localization` | IoU entre 0,1 et 0,5 avec une référence de la même classe |
| Confusion | `confusion` | IoU ≥ 0,5 avec une référence d'une autre classe COCO |
| Fond | `background` | Aucun des cas précédents |

L'erreur combinée classe + localisation de TIDE n'est pas séparée : elle compte dans « fond ».

| Classe | FN | FN petits | FN moyens | FN grands | FN avec une prédiction sous le seuil |
|---|---|---|---|---|---|
| cup | 243 | 167 | 67 | 9 | 175 |
| cell phone | 75 | 58 | 15 | 2 | 44 |

| Classe | FP | Fond | Confusion | Localisation | Doublon |
|---|---|---|---|---|---|
| cup | 151 | 89 | 30 | 25 | 7 |
| cell phone | 41 | 22 | 5 | 11 | 3 |

« FN avec une prédiction sous le seuil » : une prédiction de la même classe d'IoU ≥ 0,5 existe dans le cache, avec un score entre 0,05 et le seuil. Pour la majorité des FN, le modèle a localisé l'objet avec un score trop faible. Les FP de fond incluent des objets réels non annotés dans COCO (images 108253 et 528399) ; leur part n'est pas mesurée.

Légende des figures (`evaluation/draw.py`, palette Okabe-Ito, lisible par les personnes daltoniennes) : traits pleins pour les références (vert bleuté si appariée, orange si manquée), tiretés pour les prédictions (bleu si VP, pourpre si FP). Une étiquette qui en chevaucherait une autre n'est pas écrite ; la boîte reste tracée.

### 4.2 COCO 329219 : tasses petites non détectées

![COCO 329219](figures/dfine_small_329219.png)

Constat : 13 tasses annotées, toutes petites (aires de 75 à 261 px², soit environ 9 à 16 px de côté), rangées près d'une fenêtre et sur le plan de travail d'une cuisine ; les 13 sont des FN. Pour 12 d'entre elles, aucune prédiction cup d'IoU ≥ 0,5 n'existe, même au score 0,05. La treizième a une prédiction au score 0,485, sous le seuil. Un FP cup (score 0,516) est placé à côté de celle-ci, avec une IoU de 0,075.

Hypothèse : l'image (640 × 427 px) est peu modifiée par le passage en 640 × 640, mais chaque tasse y couvre trop peu de pixels pour que son anse ou son ouverture soient visibles, et les tasses voisines se touchent.

Piste : inférence sur tuiles qui se chevauchent (méthode SAHI, Slicing Aided Hyper Inference), puis fusion des boîtes ; mesurer sur le split dev le gain de rappel des petits objets et le coût en latence (une inférence par tuile).

### 4.3 COCO 108253 : récipients pris pour des tasses, verre de bière manqué

![COCO 108253](figures/dfine_small_108253.png)

Constat : trois FP cup. Deux récipients à couvercle blanc, sans annotation COCO, ont les scores 0,931 et 0,720 (catégorie fond). Un bocal annoté bottle a le score 0,638 (confusion, IoU 0,956 avec la référence bottle). Le verre de bière tenu en main, annoté cup et coupé par le bord de l'image, est un FN ; sa meilleure prédiction a le score 0,272.

Hypothèse : forme cylindrique et taille proches d'une tasse ; COCO n'a pas de classe pour ces récipients, et la frontière entre cup et bottle dépend de l'annotateur. Le verre touche les bords haut et gauche de l'image, et la main en couvre une partie.

Piste : revoir à la main un échantillon des 89 FP de fond du split test pour séparer les annotations manquantes des vraies erreurs, avant de modifier le modèle ou le seuil.

### 4.4 COCO 26465 : télécommande prise pour un téléphone

![COCO 26465](figures/dfine_small_26465.png)

Constat : le téléphone posé à droite de l'ordinateur est un VP (score 0,937, IoU 0,908). Un boîtier noir rectangulaire à bouton rouge, annoté remote, est un FP cell phone au score 0,776 (confusion, IoU 0,953 avec la référence remote).

Hypothèse : objet noir, rectangulaire, de la taille d'un téléphone, posé sur une table : l'apparence seule ne départage pas les deux classes.

Piste : le modèle produit un score pour les 80 classes de chaque requête d'objet. Écarter une détection cell phone quand la même requête d'objet a un score remote plus élevé, puis mesurer l'effet sur le split dev.

### 4.5 COCO 528399 : bol et objets voisins pris pour des tasses

![COCO 528399](figures/dfine_small_528399.png)

Constat : les 4 références cup sont trouvées (IoU de 0,843 à 0,937). Trois FP cup : un bol de soupe à deux anses au score 0,931 (confusion, IoU 0,913 avec la référence bowl), un bocal en verre derrière les gâteaux au score 0,644 et la zone de la théière métallique au score 0,549 (tous deux classés fond).

Hypothèse : le bol à anses ressemble à une tasse ; la théière et le bocal sont des objets de vaisselle proches de la classe cup, sans classe COCO propre.

Piste : même règle qu'en 4.4 avec la classe bowl ; compter sur le split dev les FP cup de confusion avec bowl qu'elle supprime et les VP qu'elle perd.

### 4.6 COCO 302882 : téléphone tenu face à un miroir

![COCO 302882](figures/dfine_small_302882.png)

Constat : image en niveaux de gris, autoportrait dans un miroir avec un téléphone à clapet vu de dos, en partie caché par la main. Le téléphone (grand, aire 16 386 px²) est un FN ; une prédiction cell phone d'IoU ≥ 0,5 existe au score 0,4645, juste sous le seuil de 0,50.

Hypothèse : point de vue rare (dos d'un téléphone à clapet), occultation par les doigts et absence de couleur abaissent le score.

Piste : un seuil propre à cell phone apporterait peu. Sur le split dev, le meilleur F1 de cell phone est 0,619, au seuil 0,40, contre 0,604 au seuil retenu de 0,50 (`threshold.dev_curve`). Essayer plutôt une augmentation à l'inférence (test-time augmentation : image retournée horizontalement, boîtes des deux passages fusionnées, par exemple par weighted boxes fusion), qui double environ le temps d'inférence.

## 5. Limites et commande unique

### 5.1 Limites du modèle et des mesures

- Petits objets : rappel de 0,404 pour les tasses petites contre 0,864 pour les grandes (split test). Une image de plus de 640 px de côté, envoyée au service, est ramenée à 640 × 640, ce qui diminue encore la taille de ses petits objets ; les images COCO évaluées font au plus 640 px de côté.
- Confusions avec des classes proches : bowl et bottle pour cup, remote pour cell phone (section 4).
- Le redimensionnement ne conserve pas le rapport largeur/hauteur ; l'effet sur des images très allongées n'est pas mesuré.
- L'orientation EXIF n'est pas appliquée : une photo prise au téléphone et tournée par son champ EXIF est analysée telle qu'elle est stockée.
- Le seuil est choisi sur 254 images et s'applique aux deux classes.
- Des objets de vaisselle réels ne sont pas annotés (images 108253 et 528399) : une partie des FP de fond n'en sont pas, et la précision est sous-estimée d'une quantité non mesurée.
- Les images sont des photos COCO ; d'autres domaines (images industrielles, caméras de surveillance) ne sont pas testés.
- La latence est mesurée sur une seule machine, un ordinateur portable dont le processeur ralentit sous charge. Le réglage de 8 threads est propre à ce processeur.
- Systèmes testés : Windows 11 (Python 3.11.9) et le conteneur Docker (python:3.11-slim). Linux sans Docker, macOS et GPU ne sont pas testés.

### 5.2 Commande unique

Après installation (`pip install -r requirements-dev.txt`) et téléchargement des données (`python scripts/download_coco.py`), à la racine du dépôt :

```bash
python -m evaluation.run
```

La commande produit les chiffres des sections 2 à 4 et les cinq figures : `results/comparison.md`, `results/metrics_<config>.json`, `results/paired_bootstrap.json`, `results/errors_<config>.csv`, `reports/figures/*.png`. Les étapes, dans l'ordre d'exécution, sont décrites dans la docstring de `evaluation/run.py`. La précision, le rappel et les intervalles sont déterministes ; la latence varie d'une exécution à l'autre.

Chiffres du rapport qui ne viennent pas de cette commande :

| Chiffres | Source |
|---|---|
| Section 1.2 et tableau des leviers de la section 3.3 | Mesures exploratoires, scripts hors dépôt |
| Effectifs du split (section 2.1) | `python -m evaluation.splits` |
| Écarts de prétraitement (section 1.4) | `scripts/export_onnx.py`, fichiers `models/export_check_<nom>.json` |
| Section 6 (taille de l'image Docker, envois de 1500 et de 200 Mio) | Vérifications manuelles |

## 6. Décisions, vérifications et usage de l'IA

### 6.1 Principales décisions

| Question | Options envisagées | Choix | Raison |
|---|---|---|---|
| Détecteur | D-FINE, RT-DETR, RT-DETRv2, Faster R-CNN, YOLO | D-FINE small | Rappel cup le plus élevé des trois modèles évalués sur 150 images (section 1.2) |
| Moteur | PyTorch, ONNX Runtime | ONNX Runtime | Plus rapide, service sans PyTorch |
| Threads | Valeur par défaut (16), 8 | 8 | Plus rapide sur ce processeur hybride |
| Seconde configuration | Autre moteur, autre taille de modèle | D-FINE nano | PyTorch et ONNX Runtime gardent les mêmes détections (20 images) : comparer les moteurs n'aurait mesuré que la latence |
| Seuil | Valeur fixée a priori, choix sur dev | Choix sur dev | Le split test reste réservé à la mesure |
| Appariement | pycocotools seul, code écrit pour le projet | Code écrit pour le projet (`evaluation/matching.py`), contrôlé par pycocotools | pycocotools ne donne ni précision et rappel à un seuil, ni les fausses détections sur images sans objet |
| Comparaison | Intervalles séparés, bootstrap apparié | Bootstrap apparié | Mesure la différence sur les mêmes images |
| Orientation EXIF | Appliquée, non appliquée | Non appliquée | Repère des annotations COCO ; boîtes dans la grille de pixels reçue |
| Fichiers ONNX | Export à l'installation, fichiers versionnés | Versionnés | Installation du service sans PyTorch ni export |
| Framework HTTP | Flask, FastAPI | FastAPI | Schéma de réponse validé et publié en OpenAPI |

### 6.2 Vérifications faites par exécution

Ces vérifications ont été exécutées sur la machine de test pendant le développement.

- Nombres de VP et de FP identiques entre `evaluation/matching.py` et pycocotools, pour les deux configurations.
- Post-traitement du service égal à celui de Hugging Face (test, nécessite PyTorch).
- Détections gardées identiques entre PyTorch et ONNX Runtime sur 20 images au seuil 0,3, pour D-FINE nano et D-FINE small (`scripts/export_onnx.py`, fichiers `models/export_check_<nom>.json`).
- Contrôle de l'export sur des images COCO et non sur du bruit aléatoire : sur du bruit, les écarts de sortie entre PyTorch et ONNX Runtime sont grands sans erreur d'export (mesure exploratoire).
- Export reproductible : la réexportation donne les mêmes empreintes SHA-256.
- Indices 41 et 67 conformes à l'ordre des catégories COCO (test).
- Split reproduit par `python -m evaluation.splits --check`.
- Tests de mutation sur une copie : huit modifications introduites une à une (vérification de Content-Length retirée, comptage des octets retiré, division par 257 remplacée, orientation EXIF appliquée, largeur et hauteur inversées, contrôle des parties multiples retiré, limite de pixels de Pillow rétablie, indices de classe décalés) ; chacune fait échouer au moins un test.
- Image Docker construite (python:3.11-slim, 545 Mo selon `docker images`) ; le conteneur répond à `/health` et à `/detect` (JPEG : 200, fichier texte : 400 `invalid_image`, mauvais champ : 400 `invalid_request`, GIF : 415 `unsupported_format`).
- Licences lues dans les sources : champ `license` des fiches des modèles (relu par `scripts/export_onnx.py`), champ `license` de chaque image dans `instances_val2017.json`. L'image 571598, envisagée pour une figure, est sous licence CC BY-NC-ND, qui interdit les œuvres dérivées : elle est remplacée par 26465 (même confusion entre télécommande et téléphone).
- Chiffres de la section 4 (scores, IoU, aires) comparés aux lignes de `results/errors_dfine_small.csv`.

### 6.3 Usage de Claude Code

J'ai utilisé Claude Code comme assistant de développement pour écrire le code et la documentation, et pour mesurer plusieurs approches avant de choisir (sept détecteurs mesurés, section 1.2). Les choix techniques sont restés les miens : modèle, moteur d'inférence, protocole d'évaluation, seuil et contenu publié.

J'ai découpé le travail en étapes distinctes : récupération et vérification des données, choix du modèle par mesures, service HTTP, évaluation, tests, documentation. Ce découpage m'a permis de donner à Claude Code des consignes précises pour chaque étape et de travailler par itérations. Ses propositions ont été examinées, adaptées aux contraintes du projet (budget de latence, CPU seul, licences des poids et des images), puis vérifiées par les tests automatisés et par les contrôles de la section 6.2.

Les opérations vérifiables sont faites par du code déterministe : appariement des boîtes, métriques, intervalles de confiance, latence et figures. Elles sont recoupées avec pycocotools. Aucun chiffre du rapport ne vient du modèle de langage.

Propositions faites pendant les relectures du code, et décision prise :

| Proposition | Décision | Raison ou vérification |
|---|---|---|
| Comparer les configurations par bootstrap apparié au lieu d'intervalles séparés | Retenue | Intervalles séparés chevauchants, différences appariées excluant 0 |
| Borner la taille du corps de requête sans en-tête Content-Length (envoi par blocs) | Retenue | Un envoi de 1500 Mio était lu ; après ajout de `LimitRequestSize`, un envoi de 200 Mio reçoit 413 en 0,3 s |
| Comparer à pycocotools les nombres de FP en plus des VP | Retenue | Décomptes identiques |
| Versionner les fichiers ONNX | Retenue | Sans export, l'installation n'a pas besoin de PyTorch, dont les versions « +cpu » épinglées n'existent pas pour macOS |
| Refuser deux parties `image` dans la même requête | Retenue | La dernière partie était utilisée sans avertissement ; réponse 400 |
| Écrire automatiquement dans le registre le seuil choisi à chaque évaluation | Rejetée | Le registre est la configuration du service ; `evaluation.run` signale un écart, `--update-registry` l'écrit |
| Message d'erreur spécifique au corps multipart sans délimiteur final | Rejetée | python-multipart ne signale pas la troncature ; statut 400 correct, limite documentée |
| Appliquer l'orientation EXIF | Rejetée | Repère des annotations COCO ; comportement testé |
| Fusionner les types `Prediction` (évaluation) et `Detection` (service) | Rejetée | Les métriques dépendraient du type du service |
| Supprimer le recomptage COCOeval écrit dans `test_matching.py` | Rejetée | Le test a besoin d'une référence indépendante de `coco_eval.py` |

## 7. Passage en production

Non implémenté.

- Requêtes simultanées : le service charge un modèle par processus et sérialise l'inférence par un verrou ; les requêtes simultanées attendent donc leur tour. Plusieurs processus avec moins de threads chacun (par exemple 2 × 4) augmenteraient le débit, au prix d'une copie du modèle en mémoire par processus : à mesurer par un test de charge (médiane et 95e centile sous N requêtes simultanées). Ajouter une file bornée qui répond 503 quand elle est pleine et un délai maximal par requête.
- GPU : ONNX Runtime avec CUDAExecutionProvider ou TensorRT, export avec une taille de lot variable pour regrouper les requêtes, puis nouvelle mesure de la précision (calcul en float16) et de la latence. Le décodage et le prétraitement sur CPU deviendraient la part principale du temps.
- Suivi : latence par étape (décodage, prétraitement, inférence), taux d'erreurs par code (4xx, 5xx), longueur de la file ; dérive des données par la distribution des scores, du nombre de détections par image et des tailles d'images ; version du modèle et seuil dans chaque entrée du journal. Un échantillon d'images annotées à la main, si les conditions d'usage le permettent, mesurerait la précision réelle.
- Exploitation : authentification, limitation du débit par client, journalisation sans conserver les images.

## 8. Crédits des images

Images : COCO val2017 (Lin et al., 2014, « Microsoft COCO: Common Objects in Context », ECCV). Annotations : COCO Consortium, licence Creative Commons Attribution 4.0 (conditions d'utilisation de cocodataset.org). Les cinq photos viennent de Flickr, sous licence CC BY-NC-SA 2.0 (champ `license` = 1 dans `instances_val2017.json`, qui ne donne pas le nom des auteurs). Les figures annotées sont des œuvres dérivées, diffusées sous la même licence et sans usage commercial.

| Identifiant COCO | Licence | Adresse Flickr |
|---|---|---|
| 329219 | CC BY-NC-SA 2.0 | http://farm9.staticflickr.com/8104/8505307842_465524a6a6_z.jpg |
| 108253 | CC BY-NC-SA 2.0 | http://farm2.staticflickr.com/1297/4698654120_3fe5e870af_z.jpg |
| 26465 | CC BY-NC-SA 2.0 | http://farm3.staticflickr.com/2625/4156717388_774a66bae1_z.jpg |
| 528399 | CC BY-NC-SA 2.0 | http://farm5.staticflickr.com/4029/4258573396_d22dc3cdec_z.jpg |
| 302882 | CC BY-NC-SA 2.0 | http://farm4.staticflickr.com/3095/3203616729_41483f204f_z.jpg |
