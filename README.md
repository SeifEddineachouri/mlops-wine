# TP complet MLOps sur Wine

Le projet classe des vins en trois catégories à partir des treize mesures du dataset Wine distribué par scikit-learn. Le pipeline conserve le prétraitement avec le modèle. La validation choisit le candidat et une commande distincte mesure le score sur le test. [Description du jeu Wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)

## Installer et explorer

Ouvrez `mlops-wine-complet` dans VS Code et lancez les commandes PowerShell depuis sa racine.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest -q
```

Le lock correspond à l’exécution Windows. Sous Linux, installez `requirements.txt`. Si l’activation PowerShell est bloquée, appelez directement `.\.venv\Scripts\python.exe`. Pour `dvc repro`, ajoutez `.venv\Scripts` au `PATH` du terminal afin que les étapes utilisent le bon Python.

Le projet livré inclut les preuves de l’exécution dans `reports/verification`, le rapport dans `COMPTE_RENDU.md`, le candidat dans `models/candidate` et les versions archivées dans `releases`. Pour lancer le workflow à neuf, utilisez un clone du bundle ou une copie propre du code. L’acquisition et la promotion protègent les données et les versions déjà présentes. Le guide d’exécution est dans `GUIDE_TP.md`.

## Consulter les résultats

Pour lire l’historique MLflow après extraction, actualisez les chemins locaux des artefacts avant de démarrer l’interface.

```powershell
python examples/restore_mlflow_paths.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Dans un autre terminal, servez la version activée et faites la requête d’exemple.

```powershell
python -m uvicorn wine_mlops.api:app --host 127.0.0.1 --port 8000
# Depuis un autre terminal dans le projet et le même environnement
python examples/call_api.py
```

## Reconstituer le dépôt versionné

L’archive contient `historique-wine.bundle` et le stockage DVC `wine-dvc-store` à côté du dossier `mlops-wine-complet`. Depuis leur dossier parent, recréez le dépôt comme suit.

```powershell
git clone --config core.autocrlf=false .\historique-wine.bundle .\wine-reproduction
Set-Location .\wine-reproduction
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
dvc remote add --local -d localstore ../wine-dvc-store
dvc pull
dvc repro
python -m pytest -q
```

Le bundle contient les branches `main`, `experience-reglage` et `exercice-sans-standardisation`. Les archives de modèles et la base MLflow sont disponibles dans le dossier livré à côté du clone. Le workflow `.github/workflows/ci.yml` s’active dans votre dépôt GitHub après publication.
