"""Segmentation du visage par un CNN pré-entraîné (BiSeNet)."""
import shutil

import cv2
import numpy as np
import onnxruntime as ort

from maquillage import adoucir, taille_visage
from telechargement import telecharger

MODELE_CNN = "face_parsing.onnx"

URL_CNN = ("https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx")

telecharger(URL_CNN, MODELE_CNN)

# Le GPU si la machine en a un (nvidia-smi est l'outil de NVIDIA), sinon le processeur
PROCESSEURS = ["CPUExecutionProvider"]

if shutil.which("nvidia-smi") and "CUDAExecutionProvider" in ort.get_available_providers():
    PROCESSEURS.insert(0, "CUDAExecutionProvider")

reseau = ort.InferenceSession(MODELE_CNN, providers=PROCESSEURS)

# Numéros des classes utiles (le modèle en connaît 19)
CLASSES_LEVRES = [12, 13]

CLASSE_LUNETTES = 6

CLASSES_DEVANT = [0, 16, 17, 18]  # décor, vêtement, cheveux, chapeau ou voile

GPU = "CUDA" in reseau.get_providers()[0]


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


def proteger(original, maquille, points, classes=None):
    """Remet les pixels d'origine partout où un objet passe devant la peau."""
    if classes is None:  # segmentation pas encore calculée
        classes = segmenter(original, points)
    devant = np.isin(classes, CLASSES_DEVANT)

    # Lunettes : on garde le maquillage derrière les verres, mais pas sur la monture.
    # La monture est la partie nettement plus sombre que la peau.
    gris = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    lunettes = classes == CLASSE_LUNETTES
    peau = classes == 1
    if lunettes.any() and peau.any():
        devant |= lunettes & (gris < 0.6 * np.median(gris[peau]))

    masque = adoucir(devant.astype(np.float32), 0.02 * taille_visage(points))[:, :, None]
    return (masque * original + (1 - masque) * maquille).astype(np.uint8)
