# Service de détection cup / cell phone

Service HTTP qui détecte les tasses (`cup`) et les téléphones portables (`cell phone`) dans une image JPEG ou PNG. Le détecteur est D-FINE (poids préentraînés sur COCO, publiés sur Hugging Face sous licence Apache-2.0), converti au format ONNX (format d'échange de réseaux de neurones) et exécuté sur CPU par ONNX Runtime. Le service est écrit avec FastAPI.

Le choix du modèle, le protocole d'évaluation, les résultats, la latence et l'analyse d'erreurs sont dans le rapport : [reports/RAPPORT.md](reports/RAPPORT.md).

## Installation

Prérequis : Python 3.11 et Git. Les fichiers ONNX des deux modèles sont versionnés dans `models/` : aucun export n'est nécessaire pour lancer le service.

```bash
python -m venv .venv
source .venv/bin/activate              # Linux et macOS ; Windows : voir ci-dessous
pip install -r requirements.txt        # service seul
pip install -r requirements-dev.txt    # service + tests et évaluation
```

Sous Windows, l'environnement s'active par `source .venv/Scripts/activate` dans Git Bash, ou par `.venv\Scripts\Activate.ps1` dans PowerShell. Le réglage par défaut de Windows interdit ce script PowerShell : lancer d'abord `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (réglage limité à la fenêtre ouverte). Sans activation, chaque commande s'écrit aussi `.venv\Scripts\python -m <module>`, par exemple `.venv\Scripts\python -m pip install -r requirements.txt`.

| Fichier | Contenu |
|---|---|
| `requirements.txt` | Dépendances du service (FastAPI, uvicorn, ONNX Runtime, NumPy, Pillow), versions fixées. |
| `requirements-dev.txt` | Ajoute pytest, httpx2 (client HTTP du `TestClient` des tests), pycocotools, matplotlib et psutil. |
| `requirements-export.txt` | Ajoute PyTorch, transformers et onnx, pour `scripts/export_onnx.py` seulement. |
| `constraints.txt` | Versions fixées des dépendances indirectes, appliquées par `requirements.txt`. |

Versions principales : Python 3.11.9, fastapi 0.140.13, uvicorn 0.51.0, onnxruntime 1.30.0, numpy 2.4.6, pillow 12.3.0.

| Système | Ce qui a été exécuté | Statut |
|---|---|---|
| Windows 11, Python 3.11.9 | Service, tests, évaluation, export ONNX | Testé |
| Conteneur Docker Linux (`python:3.11-slim`) | Construction de l'image, `GET /health`, `POST /detect` | Testé |
| Ubuntu (GitHub Actions, `.github/workflows/ci.yml`) | Tests | Non exécuté |
| Linux hors Docker, macOS | Aucun | Non testé |
| GPU | Aucun | Non utilisé (CPU seulement) |

## Lancement

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Lancer un seul processus uvicorn (comportement par défaut) : chaque processus supplémentaire charge sa propre copie du modèle et ses propres threads ONNX Runtime, qui se partagent les mêmes cœurs (voir le rapport, section 7).

Avec Docker (image du service seul, sans PyTorch ni données) :

```bash
docker build -t detection-service .
docker run --rm -p 8000:8000 detection-service
docker run --rm -p 8000:8000 -e MODEL_NAME=dfine_nano detection-service
docker run --rm -p 8000:8000 --cpus=4 -e NUM_THREADS=4 detection-service
```

Avec `--cpus=N`, fixer aussi `NUM_THREADS=N` : sous Python 3.11, `os.cpu_count()` renvoie le nombre de processeurs de l'hôte, sans tenir compte de la limite Docker.

## Données

Les 763 images de `selection_coco_val2017.txt` et les annotations `instances_val2017.json` se téléchargent depuis images.cocodataset.org (dépendances : `requirements.txt`) :

```bash
python scripts/download_coco.py                 # archive des annotations (241 Mio) et 763 images (112 Mio)
python scripts/download_coco.py --verify-only   # vérification sans téléchargement
```

Le script écrit dans `data/coco/` (non versionné) :

| Fichier | Contenu |
|---|---|
| `annotations_trainval2017.zip` | Archive des annotations, conservée : `--verify-only` la relit. |
| `annotations/instances_val2017.json` | Annotations extraites de l'archive. |
| `val2017/` | Les 763 images. |
| `manifest.json` | Empreintes SHA-256 de l'archive, des annotations et des images. |
| `stats.json` | Nombres d'images et de boîtes par classe. |

Le script vérifie le décodage de chaque image, ses dimensions et les effectifs de l'énoncé (563 images avec une classe cible, 200 sans). `--verify-only` compare aussi les empreintes SHA-256 à celles de `manifest.json`.

## Exemple de requête

Réponses réelles du service (`dfine_small`, seuil 0,5). L'image vient de `scripts/download_coco.py`, ou se télécharge seule : `curl -o 000000311303.jpg http://images.cocodataset.org/val2017/000000311303.jpg`.

```bash
curl -X POST -F "image=@data/coco/val2017/000000311303.jpg" http://127.0.0.1:8000/detect
```
```json
{"detections":[{"label":"cup","score":0.9675,"box":[354.08,54.81,618.65,407.66]}]}
```

```bash
curl -X POST -F "image=@requirements.txt" http://127.0.0.1:8000/detect      # code HTTP 400
```
```json
{"error":{"code":"invalid_image","message":"Le fichier n'est pas une image lisible."}}
```

`GET /health` renvoie le modèle, le seuil et le nombre de threads effectifs (`num_threads` vaut par défaut min(8, processeurs logiques), soit 8 sur la machine de test) :

```bash
curl http://127.0.0.1:8000/health
```
```json
{"status":"ok","model":"dfine_small","score_threshold":0.5,"num_threads":8}
```

Sous Windows PowerShell 5.1, `curl` désigne `Invoke-WebRequest` : écrire `curl.exe`. Documentation interactive : `/docs` ; schéma OpenAPI : `/openapi.json`.

## Contrat de l'API

### Entrée

`POST /detect`, corps `multipart/form-data`, un seul fichier dans le champ `image`.

- Formats acceptés : JPEG et PNG. Pillow détermine le format à partir du contenu, jamais du nom de fichier ni de l'en-tête `Content-Type`. Un MPO (JPEG multi-images de certains appareils photo) et un APNG (PNG animé) sont lus comme leur première image.
- Toute image est convertie en RGB 8 bits. Le canal alpha est ignoré. Un PNG en niveaux de gris 16 bits est ramené sur 8 bits (division par 257).
- L'orientation EXIF n'est pas appliquée : l'image est analysée dans la grille de pixels stockée dans le fichier, qui est aussi le repère des annotations COCO. Une photo prise au téléphone dont l'EXIF indique « orientation 6 » (rotation de 90°) est donc analysée couchée, et ses boîtes sont dans ce repère.

### Sortie (code 200)

```json
{"detections": [{"label": "cup", "score": 0.9675, "box": [354.08, 54.81, 618.65, 407.66]}]}
```

| Champ | Contenu |
|---|---|
| `label` | `cup` ou `cell phone`. Les autres classes COCO ne sont jamais renvoyées. |
| `score` | Confiance dans [0, 1], arrondie à 4 décimales. |
| `box` | `[x_min, y_min, x_max, y_max]` en pixels de l'image reçue, arrondis à 2 décimales, rognés aux bords de l'image. |

Les détections sont triées par score décroissant. Une détection est gardée si son score est supérieur ou égal au seuil. La liste est vide quand aucune détection n'atteint le seuil.

### Erreurs

Toute erreur a le corps `{"error": {"code": "<code>", "message": "<message en français>"}}`.

| Code HTTP | Code d'erreur | Cause |
|---|---|---|
| 400 | `invalid_request` | Champ `image` absent ou mal nommé. |
| 400 | `invalid_request` | Champ `image` envoyé comme texte, pas comme fichier. |
| 400 | `invalid_request` | Plusieurs fichiers dans le champ `image`. |
| 400 | `invalid_request` | Corps multipart illisible (par exemple sans délimiteur). |
| 400 | `empty_file` | Fichier de 0 octet. |
| 400 | `invalid_image` | Contenu non reconnu comme image. |
| 400 | `invalid_image` | En-tête lisible, données de pixels tronquées ou corrompues. |
| 400 | `image_too_small` | Un côté inférieur à `MIN_IMAGE_SIDE`. |
| 404 | `not_found` | Chemin inconnu. |
| 405 | `method_not_allowed` | Méthode non acceptée (par exemple `GET /detect`). |
| 413 | `file_too_large` | Fichier ou corps de requête au-delà de la limite. |
| 413 | `image_too_large` | Largeur × hauteur au-delà de `MAX_IMAGE_PIXELS`. |
| 415 | `unsupported_format` | Image décodable d'un autre format (GIF, WebP, BMP, TIFF...). |
| 500 | `internal_error` | Exception imprévue, journalisée avec sa pile d'appels. |

Limite connue : un corps multipart sans son délimiteur final reçoit le message « champ image absent » (code 400), car python-multipart ne signale pas la troncature.

### Limites et configuration

Variables d'environnement lues au démarrage par `Settings.from_env` (`app/config.py`) :

| Variable | Défaut | Effet |
|---|---|---|
| `MODEL_NAME` | `dfine_small` | Clé du modèle dans `models/models.json` (`dfine_small` ou `dfine_nano`). |
| `MODELS_DIR` | `models/` | Dossier du registre `models.json` et des fichiers `.onnx`. |
| `MODEL_PATH` | vide | Fichier `.onnx` qui remplace celui du registre, sans contrôle SHA-256 ; classes et prétraitement restent ceux de `MODEL_NAME`. |
| `SCORE_THRESHOLD` | seuil du registre | Score minimal d'une détection renvoyée. |
| `NUM_THREADS` | min(8, processeurs logiques) | Threads ONNX Runtime pour une inférence. |
| `MAX_UPLOAD_BYTES` | 10485760 (10 Mio) | Taille maximale du fichier. |
| `MAX_IMAGE_PIXELS` | 40000000 | Nombre maximal de pixels (largeur × hauteur). |
| `MIN_IMAGE_SIDE` | 16 | Côté minimal, en pixels. |

- Corps de requête : limité à `MAX_UPLOAD_BYTES` + 64 Kio (marge pour l'enveloppe multipart). Le middleware `LimitRequestSize` refuse la requête sur l'en-tête `Content-Length` avant lecture ; sans cet en-tête (envoi par blocs, `Transfer-Encoding: chunked`), il arrête la lecture dès que la limite est dépassée.
- Nombre de pixels : contrôlé sur l'en-tête de l'image, avant décodage.
- Valeur mal formée (par exemple `SCORE_THRESHOLD=0,3`) : le démarrage s'arrête avec un message qui nomme la variable.

## Architecture

| Module | Rôle |
|---|---|
| `app/config.py` | Variables d'environnement (`Settings`), lecture du registre `models/models.json` (`ModelSpec`), liste des classes renvoyées (`TARGET_LABELS`). |
| `app/imaging.py` | Contrôle et décodage de l'image reçue (`decode_image`) ; erreurs `ImageRejected`. |
| `app/detector.py` | Prétraitement, session ONNX Runtime (`Detector`), post-traitement des sorties en boîtes. |
| `app/main.py` | Application FastAPI : routes `/detect` et `/health`, limite de taille, schéma d'erreur unique. |
| `evaluation/run.py` | Commande unique d'évaluation ; étapes décrites dans sa docstring, dans l'ordre d'exécution. |
| `evaluation/data.py` | Chemins de l'évaluation, lecture des annotations COCO, classes de taille COCO. |
| `evaluation/splits.py` | Split dev/test stratifié et vérification de sa reproduction (`--check`). |
| `evaluation/inference.py` | Chaîne du service appliquée aux 763 images, chronométrage par image, cache `results/raw/`. |
| `evaluation/matching.py` | IoU (intersection sur union) et appariement des prédictions aux boîtes de référence (règle de COCOeval). |
| `evaluation/metrics.py` | Précision, rappel, F1, rappel par taille, choix du seuil, intervalles de confiance par bootstrap (rééchantillonnage des images avec remise). |
| `evaluation/coco_eval.py` | Contrôle croisé avec pycocotools : AP50, nombres de vrais et de faux positifs. |
| `evaluation/errors.py` | Liste des erreurs (`results/errors_<config>.csv`). |
| `evaluation/draw.py` | Images annotées des erreurs. |
| `evaluation/machine.py` | Description de la machine ; débit d'un produit matriciel avant et après chaque mesure de latence. |
| `evaluation/configs.json` | Configurations comparées (modèle, threads). |
| `evaluation/figures.json` | Identifiants COCO des images annotées. |
| `scripts/download_coco.py` | Téléchargement et vérification des données COCO. |
| `scripts/export_onnx.py` | Export des modèles Hugging Face vers ONNX, écriture du registre et comparaison ONNX Runtime / PyTorch. |
| `models/` | Fichiers ONNX, registre `models.json`, résultats de la comparaison à l'export (`export_check_<nom>.json`), `NOTICE.txt` et texte de la licence Apache-2.0. |

D-FINE appartient à la famille DETR (détecteur à base de transformer) : chacune de ses 300 requêtes d'objet (vecteurs appris du décodeur) produit une boîte et un score par classe, sans suppression des non-maxima (NMS) en post-traitement.

Chaîne d'une requête HTTP : `decode_image` vérifie et convertit l'image ; `preprocess` la redimensionne en 640 × 640 (interpolation bilinéaire, sans conserver le rapport largeur/hauteur) et divise les valeurs par 255 ; ONNX Runtime renvoie 300 boîtes et 300 × 80 scores de classe ; `postprocess` applique la sigmoïde, garde les classes cibles de score supérieur ou égal au seuil et ramène les boîtes en pixels de l'image reçue.

Le modèle est chargé une fois par processus, au démarrage, dans le gestionnaire `lifespan` de `create_app` (`app/main.py`), puis partagé par toutes les requêtes HTTP (`app.state.detector`). `Detector.from_settings` compare l'empreinte SHA-256 du fichier à celle du registre, puis vérifie la forme d'entrée et les sorties du modèle ; tout écart arrête le démarrage. `POST /detect` s'exécute dans le pool de threads de FastAPI : les décodages se font en parallèle, les inférences sont sérialisées par un verrou.

Changer de configuration :
- modèle, seuil et threads : variables `MODEL_NAME`, `SCORE_THRESHOLD` et `NUM_THREADS` (tableau ci-dessus) ;
- seuil par défaut d'un modèle : champ `score_threshold` de `models/models.json`, écrit par `python -m evaluation.run --update-registry` (seuil choisi sur le split dev, partie des images réservée au réglage) ;
- classes renvoyées : `TARGET_LABELS` dans `app/config.py`. Changer cette liste ne modifie ni le split dev/test (`evaluation/splits.py`) ni les effectifs vérifiés par `scripts/download_coco.py`, calculés pour cup et cell phone.

Ajouter un modèle :
1. ajouter son dépôt Hugging Face et son hash de commit à `CATALOG` dans `scripts/export_onnx.py` ;
2. `pip install -r requirements-export.txt` puis `python scripts/export_onnx.py --models <nom>` : le script écrit `models/<nom>.onnx` et l'entrée du registre (classes, prétraitement, SHA-256), puis compare la sortie ONNX à celle de PyTorch si `data/coco` est présent ;
3. ajouter la configuration dans `evaluation/configs.json`, puis lancer `python -m evaluation.run --update-registry` ;
4. démarrer le service avec `MODEL_NAME=<nom>`.

Le service ne reproduit qu'un prétraitement « redimensionnement + division par 255 », sans normalisation ni remplissage : l'export refuse un modèle dont le processeur d'images Hugging Face (`RTDetrImageProcessor` pour D-FINE) demande autre chose. Les sorties doivent s'appeler `logits` et `pred_boxes`.

## Tests

```bash
python -m pytest                        # 85 tests
python -m pytest -m "not integration"   # sans les tests qui chargent le vrai modèle
```

| Fichier | Ce qui est vérifié |
|---|---|
| `test_api.py` | Schéma de réponse, filtrage des classes, boîtes dans le repère de l'image reçue, modes de pixels, EXIF non appliqué, chaque code d'erreur, limites de taille (avec et sans `Content-Length`). Faux détecteur, sans modèle. |
| `test_postprocess.py` | Boîtes calculées à la main, seuil inclusif, tri, rognage, prétraitement ; égalité avec le post-traitement Hugging Face ; écart au prétraitement Hugging Face borné. |
| `test_matching.py` | IoU, appariement des boîtes, décompte identique à pycocotools, métriques, choix du seuil, bootstrap. |
| `test_config.py` | Correspondance des classes du registre, variables d'environnement, valeurs mal formées. |
| `test_splits.py` | Partition et reproduction du split dev/test. |
| `test_integration.py` | Vrai modèle ONNX : tasse trouvée sur l'image COCO 311303, liste vide sur une image grise, `/health`. |

pytest affiche la raison de chaque test ignoré (option `-ra`, fixée dans `pyproject.toml`) : 2 tests demandent PyTorch (`requirements-export.txt`), 4 demandent `data/coco`. Avec `requirements-dev.txt` seul et sans données, configuration prévue pour l'intégration continue (`ci.yml`, non exécutée), 79 tests passent et 6 sont ignorés.

Non couvert par les tests : serveur uvicorn réel (les tests utilisent le `TestClient` de Starlette), requêtes simultanées et verrou d'inférence, latence, image Docker, scripts `download_coco.py` et `export_onnx.py`, exécution complète de `evaluation/run.py`, corps multipart sans délimiteur final, entrées MPO et APNG, images valides proches de 40 millions de pixels (mémoire).

## Évaluation

```bash
python -m evaluation.run
```

Dépendances : `requirements-dev.txt` et les données de `scripts/download_coco.py`. La commande évalue les configurations de `evaluation/configs.json` sur les 763 images avec le code du service. Elle mesure la précision et le rappel par classe à IoU ≥ 0,5, les fausses détections sur les images sans cible et la latence (médiane et 95e centile). Les intervalles de confiance à 95 % sont obtenus par bootstrap. Les étapes sont décrites dans la docstring de `evaluation/run.py`.

L'évaluation lit toujours `models/` à la racine du dépôt et ignore `MODELS_DIR`, `MODEL_PATH`, `SCORE_THRESHOLD` et `NUM_THREADS` : elle choisit son seuil sur le split dev et prend le nombre de threads de chaque configuration dans `evaluation/configs.json`.

| Sortie | Contenu |
|---|---|
| `results/comparison.md` | Tableau de comparaison des configurations. |
| `results/metrics_<config>.json` | Toutes les mesures d'une configuration. |
| `results/paired_bootstrap.json` | Différences entre configurations, bootstrap apparié. |
| `results/errors_<config>.csv` | Liste des fausses détections et des objets manqués. |
| `results/raw/<config>.jsonl` | Détections brutes en cache (non versionné). |
| `reports/figures/` | Images annotées des erreurs listées dans `evaluation/figures.json`. |

La commande réécrit ces fichiers, versionnés sauf `results/raw/`, en quelques minutes. Précision, rappel et intervalles sont reproduits à l'identique ; la latence dépend de la machine et de son état.

Options :
- `--configs dfine_small` : évalue une partie des configurations ; `results/comparison.md` et `results/paired_bootstrap.json` ne sont alors pas réécrits et peuvent ne plus correspondre aux fichiers `metrics_<config>.json`.
- `--reuse-raw` : relit `results/raw/<config>.jsonl` s'il existe et correspond au fichier ONNX, sans nouvelle mesure de latence. Ce cache n'est pas versionné : après un clonage, l'option lance une inférence complète et une nouvelle mesure.
- `--warmup N`, `--bootstrap N` : nombre d'images d'échauffement (10 par défaut) et de tirages bootstrap (1000 par défaut).
- `--update-registry` : écrit les seuils choisis dans `models/models.json`.

`python -m evaluation.splits --check` vérifie que le split dev/test versionné est reproduit.
