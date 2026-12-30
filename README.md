#  Virtual Makeup Assistant

Maquillage virtuel sur photo, vidéo ou caméra, stabilisé par le suivi de 478 points du visage.

**Binôme :** Mohamed Aziz Mansour & Rimel Zouari · **Enseignante :** Dr.Ing Rihab Laajili
Projet semestriel n°4 · Sujet 5 : Landmark Tracking · 2026/2027

## Fonctionnalités

- 6 looks : Super-héros, Camouflage, Sportif, Tunisie, Cyber, Soirée
- Dessins accrochés à un visage 3D : ils suivent les joues quand la tête tourne
- Photo avec comparaison avant / après
- CNN qui protège les cheveux, le voile et la monture des lunettes
- Vidéo maquillée, avec les mesures du suivi et l'affichage des 478 points
- Caméra en direct
- Conseil de teinte selon la clarté de la peau

## Lancer le projet

**Sur Kaggle (recommandé) :** importer `Virtual_Makeup_Assistant.ipynb`, puis dans *Settings* activer *Internet* et choisir *Accelerator → GPU T4*. Cliquer sur *Run All* : la dernière cellule de code affiche le lien public. Utiliser *Run All* dans l'éditeur : avec *Save Version*, le lien se ferme dès la fin de l'exécution.

**Dans Colab :** ouvrir le même notebook, puis *Exécution → Tout exécuter*.

**Sous Windows, en local :** double-cliquer sur `Lancer_application.bat`. Le premier lancement installe les bibliothèques (Python 3.11 ou 3.12 nécessaire), les suivants ouvrent directement l'interface dans le navigateur.

**À la main** (Python 3.11 ou 3.12) :

```bash
pip install -r requirements.txt
cd src
python app.py          # lance l'interface
python evaluation.py   # refait les mesures
```

Les modèles sont téléchargés au premier lancement. La caméra en direct est traitée dans le navigateur, sur le GPU du visiteur : les images ne quittent pas l'ordinateur.

## Organisation

| Fichier | Rôle |
|---|---|
| `Virtual_Makeup_Assistant.ipynb` | projet complet, expliqué étape par étape |
| `Lancer_application.bat` | lance l'interface sous Windows |
| `src/telechargement.py` | téléchargement des modèles |
| `src/detection.py` | détection des points (MediaPipe) |
| `src/maquillage.py` | zones, masques, couleurs et looks |
| `src/suivi.py` | filtre One Euro et traitement des vidéos |
| `src/segmentation.py` | CNN de segmentation (BiSeNet) |
| `src/evaluation.py` | mesures |
| `src/annoter.py` | tracé des lèvres à la main, pour l'évaluation |
| `src/app.py` | interface Gradio |
| `images/visage_3d.obj` | visage 3D moyen de MediaPipe |

## Résultats sur la vidéo de test synthétique

Valeurs en % de la distance entre les yeux. Plus petit = mieux.

| Méthode | Tremblement à l'arrêt | Erreur en mouvement |
|---|---|---|
| Image par image | 0,374 | 0,41 |
| Mode vidéo MediaPipe | 0,030 | 0,77 |
| Mode vidéo + moyenne simple | 0,015 | 3,71 |
| **Mode vidéo + One Euro** | **0,014** | **0,91** |

La vidéo est créée par `creer_video_test` avec un mouvement connu et une graine fixe.

## Résultats sur nos vidéos

| Mesure | Rimel (voile, bonne lumière) | Aziz (lunettes, faible lumière) |
|---|---|---|
| Images | 200 | 86 |
| Visage suivi | 100 % | 100 % |
| Saccades, image par image | 1,37 | 1,67 |
| Saccades, mode vidéo | 0,89 | 1,32 |
| **Saccades, One Euro** | **0,82** | **1,23** |
| IoU des lèvres avec le CNN, de face | 0,85 | 0,89 |
| IoU des lèvres avec le CNN, tête tournée | 0,72 | 0,80 |

Les saccades sont en % de la taille du visage (plus petit = plus fluide). L'IoU mesure ici un accord entre deux modèles.

**Confidentialité :** ces vidéos ont été filmées avec l'accord des deux personnes et ne sont pas publiées. Pour refaire ces mesures, placer deux vidéos `rimel.mp4` et `aziz.mp4` dans un dossier `donnees/`. Sans elles, le notebook utilise seulement la vidéo de test.

**Annoter à la main :** `python src/annoter.py`, puis relancer `evaluation.py`.

## Modèles et données

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) (Google)
- [Visage 3D canonique](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj) (MediaPipe, licence Apache 2.0)
- [BiSeNet ResNet18](https://github.com/yakhyo/face-parsing) (dépôt sous licence MIT)
- Image de test : [portrait généré par StyleGAN](https://commons.wikimedia.org/wiki/File:Woman_1.jpg), domaine public. Cette personne n'existe pas.

## Contributions du binôme

Chaque partie du projet a été réalisée par l'un des deux membres. Les deux membres maîtrisent cependant l'ensemble du projet.

| Tâche | Réalisée par |
|---|---|
| Étude des solutions existantes et choix des modèles | Rimel Zouari |
| Détection des 478 points du visage (`detection.py`) | Mohamed Aziz Mansour |
| Stabilisation temporelle, filtre One Euro (`suivi.py`) | Mohamed Aziz Mansour |
| Masques, couleurs et personnages (`maquillage.py`) | Rimel Zouari |
| Segmentation par CNN et protection des zones (`segmentation.py`) | Rimel Zouari |
| Interface et caméra en direct (`app.py`) | Mohamed Aziz Mansour |
| Tournage des vidéos et annotation des lèvres (`annoter.py`) | Rimel Zouari |
| Évaluation quantitative et analyse des erreurs (`evaluation.py`) | Rimel Zouari |
| Notebook, README et dépôt GitHub | Mohamed Aziz Mansour |
| Documentation technique et présentation | Rimel Zouari |
| Vidéo de démonstration et préparation de la soutenance | Mohamed Aziz Mansour |
