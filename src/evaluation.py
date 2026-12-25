"""Mesures : tremblement, erreur, IoU et vitesse. Lancer : python evaluation.py"""
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from skimage import data

from detection import creer_detecteur, detecter_points, detecteur_image, extraire_points
from maquillage import LOOKS, creer_masque, maquiller, taille_visage
from segmentation import CLASSES_LEVRES, segmenter
from suivi import FiltreOneEuro


def creer_video_test(image, points, nb_images=150, bruit=12, graine=0):
    """Bouge l'image avec un mouvement connu : 50 images fixes, puis du mouvement.

    Renvoie les images et la vraie position des points dans chacune."""
    hasard = np.random.default_rng(graine)  # graine fixe = résultat reproductible
    hauteur, largeur = image.shape[:2]
    images, verite = [], []

    for i in range(nb_images):
        t = max(i - 50, 0) / 30  # temps de mouvement, en secondes
        angle = 10 * np.sin(2 * np.pi * 0.4 * t)
        matrice = cv2.getRotationMatrix2D((largeur / 2, hauteur / 2), angle, 1.0)
        matrice[0, 2] += 40 * np.sin(2 * np.pi * 0.5 * t)  # déplacement horizontal

        trame = cv2.warpAffine(image, matrice, (largeur, hauteur), borderMode=cv2.BORDER_REFLECT)
        trame = trame + hasard.normal(0, bruit, trame.shape)  # bruit d'une caméra
        images.append(np.clip(trame, 0, 255).astype(np.uint8))

        # On applique exactement le même mouvement aux points de départ
        verite.append(points @ matrice[:, :2].T + matrice[:, 2])
    return images, np.array(verite)


def moyenne_glissante(positions, a=0.3):
    """Lissage simple : 30 % de nouvelle mesure, 70 % d'ancienne position."""
    sortie = [positions[0]]
    for p in positions[1:]:
        sortie.append(a * p + (1 - a) * sortie[-1])
    return np.array(sortie)


def one_euro(positions, dt=1 / 30):
    """Applique notre filtre à toute la séquence."""
    filtre = FiltreOneEuro()
    return np.array([filtre.filtrer(p, dt) for p in positions])


def mesurer(positions, verite):
    """Tremblement à l'arrêt et erreur en mouvement, en % de la distance entre les yeux."""
    taille = taille_visage(verite[0])
    ecart = positions - verite
    sauts = np.linalg.norm(np.diff(ecart[5:50], axis=0), axis=2)
    erreurs = np.linalg.norm(ecart[51:], axis=2)
    return 100 * sauts.mean() / taille, 100 * erreurs.mean() / taille


def iou(masque_a, masque_b):
    """Surface commune divisée par surface totale : 1 = masques identiques."""
    return (masque_a & masque_b).sum() / (masque_a | masque_b).sum()


def chronometrer(fonction, repetitions=20):
    """Durée moyenne d'un appel, en millisecondes."""
    fonction()  # premier appel ignoré, car souvent plus lent
    debut = time.time()
    for _ in range(repetitions):
        fonction()
    return 1000 * (time.time() - debut) / repetitions


if __name__ == "__main__":
    image_test = data.astronaut()  # portrait NASA, domaine public
    points_test = detecter_points(image_test, detecteur_image)
    images_video, verite = creer_video_test(image_test, points_test)
    print(len(images_video), "images créées")
    detecteur_video = creer_detecteur(vision.RunningMode.VIDEO)
    brut_image = np.array([detecter_points(im, detecteur_image) for im in images_video])
    brut_video = np.array([
        extraire_points(detecteur_video.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=im), int(i * 1000 / 30)), im)
        for i, im in enumerate(images_video)])

    methodes = {
        "Image par image": brut_image,
        "Mode vidéo": brut_video,
        "Mode vidéo + moyenne": moyenne_glissante(brut_video),
        "Mode vidéo + One Euro": one_euro(brut_video),
    }
    print(f"{'Méthode':<24}{'Tremblement (%)':>16}{'Erreur (%)':>13}")
    for nom, positions in methodes.items():
        tremblement, erreur = mesurer(positions, verite)
        print(f"{nom:<24}{tremblement:>16.3f}{erreur:>13.2f}")

    classes_test = segmenter(image_test, points_test)
    levres_points = creer_masque("levres", image_test.shape, points_test) > 0.5
    levres_cnn = np.isin(classes_test, CLASSES_LEVRES)
    print(f"IoU des lèvres entre les deux modèles : {iou(levres_points, levres_cnn):.2f}\n")

    durees = {
        "MediaPipe (points)": chronometrer(lambda: detecter_points(image_test, detecteur_image)),
        "Maquillage": chronometrer(lambda: maquiller(image_test, points_test, LOOKS["Soirée"])),
        "CNN (segmentation)": chronometrer(lambda: segmenter(image_test, points_test), 5),
    }
    for nom, duree in durees.items():
        print(f"{nom:<22}{duree:>8.1f} ms")
