#  Virtual Makeup Assistant

Maquillage virtuel sur photo, vidéo ou caméra, stabilisé par le suivi de 478 points du visage.

**Binôme :** Mohamed Aziz Mansour et Rimel Zouari · **Enseignante :** Dr.Ing Rihab Laajili
Projet semestriel n°4 · Sujet 5 : Landmark Tracking · 2026/2027

## Fonctionnalités

- 6 looks : Super-héros, Camouflage, Sportif, Tunisie, Cyber, Soirée
- Photo avec comparaison avant / après et protection des cheveux par un CNN
- Vidéo maquillée, avec les mesures du suivi
- Caméra en direct
- Conseil de teinte selon la clarté de la peau

## Lancer le projet

**Sur Kaggle (recommandé) :** importer `Virtual_Makeup_Assistant.ipynb`, puis dans *Settings* activer *Internet* et choisir *Accelerator → GPU T4*. Cliquer sur *Run All* : la dernière cellule affiche le lien public.

**Dans Colab :** ouvrir le même notebook, puis *Exécution → Tout exécuter*.

**Sur un ordinateur** (Python 3.11 ou plus récent, et [FFmpeg](https://ffmpeg.org) installé) :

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
| `src/detection.py` | détection des points (MediaPipe) |
| `src/maquillage.py` | zones, masques, couleurs et looks |
| `src/suivi.py` | filtre One Euro et traitement des vidéos |
| `src/segmentation.py` | CNN de segmentation (BiSeNet) |
| `src/evaluation.py` | mesures |
| `src/app.py` | interface Gradio |

## Résultats sur la vidéo de test synthétique

Valeurs en % de la distance entre les yeux. Plus petit = mieux.

| Méthode | Tremblement à l'arrêt | Erreur en mouvement |
|---|---|---|
| Image par image | 0,374 | 0,41 |
| Mode vidéo MediaPipe | 0,030 | 0,77 |
| Mode vidéo + moyenne simple | 0,015 | 3,71 |
| **Mode vidéo + One Euro** | **0,014** | **0,91** |

La vidéo est créée par `creer_video_test` avec un mouvement connu et une graine fixe.

## Modèles et données

- [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) (Google)
- [BiSeNet ResNet18](https://github.com/yakhyo/face-parsing) (dépôt sous licence MIT)
- Image de test : [portrait généré par StyleGAN](https://commons.wikimedia.org/wiki/File:Woman_1.jpg), domaine public. Cette personne n'existe pas.
