"""Détection des 478 points du visage avec MediaPipe."""
import os
import urllib.request

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELE_VISAGE = "face_landmarker.task"
URL_MODELE = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task")
if not os.path.exists(MODELE_VISAGE):
    urllib.request.urlretrieve(URL_MODELE, MODELE_VISAGE)


def creer_detecteur(mode):
    """Charge le modèle pré-entraîné (mode IMAGE ou VIDEO)."""
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODELE_VISAGE),
        running_mode=mode,
        num_faces=1,  # une seule personne à maquiller
    )
    return vision.FaceLandmarker.create_from_options(options)


def extraire_points(resultat, image):
    """Convertit le résultat en tableau (478, 2) de pixels, ou None sans visage."""
    if not resultat.face_landmarks:
        return None
    hauteur, largeur = image.shape[:2]
    # MediaPipe donne des valeurs entre 0 et 1 : on multiplie par la taille
    return np.array([[p.x * largeur, p.y * hauteur] for p in resultat.face_landmarks[0]])


def detecter_points(image, detecteur):
    """Détecte les points du visage sur UNE image RGB."""
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    return extraire_points(detecteur.detect(image_mp), image)

detecteur_image = creer_detecteur(vision.RunningMode.IMAGE)
