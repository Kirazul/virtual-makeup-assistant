"""Segmentation du visage par un CNN pré-entraîné (BiSeNet)."""
import os
import shutil
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort

from maquillage import adoucir, taille_visage

MODELE_CNN = "face_parsing.onnx"

URL_CNN = ("https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx")

if not os.path.exists(MODELE_CNN):
    urllib.request.urlretrieve(URL_CNN, MODELE_CNN)

# Le GPU si la machine en a un (nvidia-smi est l'outil de NVIDIA), sinon le processeur
PROCESSEURS = ["CPUExecutionProvider"]

if shutil.which("nvidia-smi"):
    PROCESSEURS.insert(0, "CUDAExecutionProvider")

reseau = ort.InferenceSession(MODELE_CNN, providers=PROCESSEURS)

# Numéros des classes utiles (le modèle en connaît 19)
CLASSES_LEVRES = [12, 13]

CLASSE_CHEVEUX = 17


def segmenter(image, points):
    """Donne une classe (peau, lèvres, cheveux...) à chaque pixel autour du visage."""
    marge = 0.8 * taille_visage(points)
    x1, y1 = np.maximum(points.min(axis=0) - marge, 0).astype(int)
    x2, y2 = (points.max(axis=0) + marge).astype(int)
    visage = image[y1:y2, x1:x2]

    # Même préparation que pendant l'entraînement du modèle (statistiques ImageNet)
    entree = cv2.resize(visage, (512, 512)).astype(np.float32) / 255
    entree = (entree - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    entree = entree.transpose(2, 0, 1)[None].astype(np.float32)  # (1, 3, 512, 512)

    nom_entree = reseau.get_inputs()[0].name
    scores = reseau.run(["output"], {nom_entree: entree})[0][0]  # (19, 512, 512) : un score par classe
    classes = scores.argmax(axis=0).astype(np.uint8)

    # On remet le résultat à sa place dans l'image complète
    resultat = np.zeros(image.shape[:2], dtype=np.uint8)
    hauteur, largeur = visage.shape[:2]
    resultat[y1:y2, x1:x2] = cv2.resize(classes, (largeur, hauteur),
                                       interpolation=cv2.INTER_NEAREST)
    return resultat


def proteger_cheveux(original, maquille, classes, points):
    """Remet les pixels d'origine partout où le CNN a vu des cheveux."""
    cheveux = (classes == CLASSE_CHEVEUX).astype(np.float32)
    cheveux = adoucir(cheveux, 0.02 * taille_visage(points))[:, :, None]
    return (cheveux * original + (1 - cheveux) * maquille).astype(np.uint8)
