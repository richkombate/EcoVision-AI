# Guide pas à pas — publier EcoVision AI sur GitHub depuis votre PC

Ce guide suppose que le dossier `ecovision-ai/` est décompressé sur votre PC (Windows, Linux ou macOS).
Les commandes s'exécutent dans un terminal (PowerShell ou Git Bash sous Windows) **à la racine du projet**.

---

## Étape 0 — Prérequis (une seule fois)

1. **Installer Git** : https://git-scm.com/downloads (sous Windows, gardez les options par défaut ; « Git Bash » est installé).
2. **Vérifier l'installation** :
   ```bash
   git --version
   ```
3. **Configurer votre identité** (elle apparaît dans l'historique des commits) :
   ```bash
   git config --global user.name "Gountande KOMBATE"
   git config --global user.email "votre-email@exemple.com"   # l'email de votre compte GitHub
   git config --global init.defaultBranch main
   ```
4. **Avoir un compte GitHub** : https://github.com/signup

---

## Étape 1 — Vérifier le projet avant publication

```bash
cd chemin/vers/ecovision-ai
python scripts/smoke_test.py     # le pipeline fonctionne
pytest -q                        # tous les tests passent
```

Le fichier `.gitignore` exclut déjà ce qui ne doit **pas** être publié : environnement virtuel (`.venv/`), données
téléchargées (`data/raw/`, `data/processed/`), poids (`models/*.pt`), logs d'entraînement (`outputs/runs/`) et artefacts
de test (`outputs/smoke/`). Les métriques et figures de `outputs/metrics/` et `outputs/figures/` sont conservées : elles
illustrent vos résultats sur la page GitHub.

> ⚠️ GitHub refuse les fichiers > 100 Mo. Ne retirez pas `*.pt` du `.gitignore` : publiez plutôt les poids dans une
> *Release* (Étape 7).

---

## Étape 2 — Créer le dépôt vide sur GitHub

1. Connectez-vous sur https://github.com → bouton **New** (ou https://github.com/new).
2. **Repository name** : `ecovision-ai`
3. **Description** : `Détection et segmentation de déchets par Computer Vision (YOLO, PyTorch, OpenCV) — méthodologie TDSP`
4. Visibilité : **Public** (pour le portfolio).
5. **Ne cochez rien** (ni README, ni .gitignore, ni licence) : le projet les contient déjà.
6. Cliquez sur **Create repository** et gardez la page ouverte (elle affiche l'URL du dépôt).

---

## Étape 3 — Initialiser le dépôt local et faire le premier commit

```bash
git init
git status                      # vérifiez la liste : pas de .venv, data/raw, *.pt…
git add .
git commit -m "Initial commit : EcoVision AI (TDSP, YOLO, U-Net, OpenCV, Streamlit)"
```

Si `git status` montre un fichier indésirable, ajoutez-le au `.gitignore`, puis `git rm --cached <fichier>` avant le commit.

---

## Étape 4 — Relier au dépôt GitHub et pousser

```bash
git branch -M main
git remote add origin https://github.com/<votre-compte>/ecovision-ai.git
git push -u origin main
```

### Authentification
GitHub n'accepte plus le mot de passe du compte en ligne de commande. Deux options :

- **Option A — Gestionnaire d'identifiants (Windows, le plus simple)** : au premier `git push`, une fenêtre de connexion
  GitHub s'ouvre (Git Credential Manager fourni avec Git pour Windows). Connectez-vous dans le navigateur, c'est terminé.
- **Option B — Jeton d'accès personnel (PAT)** :
  1. GitHub → *Settings* → *Developer settings* → *Personal access tokens* → *Fine-grained tokens* → **Generate new token** ;
  2. *Repository access* : `ecovision-ai` ; *Permissions* → *Contents* : **Read and write** ;
  3. copiez le jeton et collez-le comme **mot de passe** lors du `git push`.
- **Option C — GitHub CLI** : `gh auth login` puis `git push -u origin main`.

Rafraîchissez la page GitHub : le README s'affiche avec l'arborescence du projet.

---

## Étape 5 — Publier vos résultats après l'entraînement GPU

```bash
python -m src.train --mode full          # sur le PC équipé du GPU NVIDIA
python -m src.evaluate --mode full       # ou exécution complète du notebook
```

1. Copiez le tableau de `outputs/acceptance_report.md` dans la section **Résultats** du `README.md`.
2. Ajoutez une capture de l'application : lancez `streamlit run app.py`, faites une capture, enregistrez-la dans
   `assets/screenshot_app.png`, puis ajoutez dans le README : `![Démonstrateur](assets/screenshot_app.png)`.
3. Publiez :
   ```bash
   git add README.md outputs/metrics outputs/figures assets/screenshot_app.png notebooks/ecovision_ai.ipynb
   git commit -m "Résultats de l'entraînement complet et figures"
   git push
   ```

> 💡 Pour un notebook lisible sur GitHub, vous pouvez committer la version exécutée (avec les graphiques). Si le fichier
> devient trop lourd (> 25 Mo), effacez les sorties avant le commit : `jupyter nbconvert --clear-output --inplace notebooks/ecovision_ai.ipynb`.

---

## Étape 6 — Soigner la page du dépôt (portfolio)

- Sur la page du dépôt, roue dentée **About** : ajoutez la description et les *topics* :
  `computer-vision`, `object-detection`, `instance-segmentation`, `yolo`, `pytorch`, `opencv`, `streamlit`, `waste-detection`, `tdsp`.
- Onglet **Actions** : le workflow `tests` (pytest + test à blanc) s'exécute à chaque push ; un badge vert rassure les recruteurs.
  Badge à ajouter en haut du README :
  `![tests](https://github.com/<votre-compte>/ecovision-ai/actions/workflows/tests.yml/badge.svg)`
- Profil GitHub → **Customize your pins** → épinglez `ecovision-ai`.

---

## Étape 7 — (Optionnel) Partager les poids entraînés via une Release

1. Page du dépôt → **Releases** → **Draft a new release** → *Tag* : `v1.0.0`.
2. Glissez-déposez `models/yolo_det.pt`, `models/yolo_seg.pt`, `models/seg_torch.pt`, `models/baseline_opencv.json`.
3. **Publish release**. Indiquez dans le README : « Téléchargez les poids depuis la Release v1.0.0 et placez-les dans `models/` ».

---

## Mises à jour quotidiennes (cycle de travail)

```bash
git status
git add <fichiers modifiés>
git commit -m "Message clair : ce qui change et pourquoi"
git push
```

Travailler sur une fonctionnalité sans casser `main` :

```bash
git switch -c feature/sahi-petits-objets
# ... modifications + commits ...
git push -u origin feature/sahi-petits-objets   # puis « Compare & pull request » sur GitHub
```

---

## Erreurs fréquentes

| Message | Cause | Solution |
|---|---|---|
| `remote origin already exists` | remote déjà défini | `git remote set-url origin https://github.com/<compte>/ecovision-ai.git` |
| `rejected … (fetch first)` | le dépôt GitHub contient des fichiers absents en local (README créé en ligne) | `git pull --rebase origin main` puis `git push` |
| `Authentication failed` | mot de passe du compte utilisé | utiliser le gestionnaire d'identifiants, un PAT ou `gh auth login` |
| `File … exceeds GitHub's file size limit of 100 MB` | poids / données commités | `git rm --cached <fichier>`, l'ajouter au `.gitignore`, `git commit --amend`, puis `git push` |
| `LF will be replaced by CRLF` (Windows) | fins de ligne | avertissement sans gravité ; optionnel : `git config --global core.autocrlf true` |
