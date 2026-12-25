"""Mesures : tremblement, erreur, IoU et vitesse. Lancer : python evaluation.py"""
import glob
import json
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from detection import creer_detecteur, detecter_points, detecteur_image, extraire_points
from maquillage import LEVRES_EXTERIEUR, LOOKS, creer_masque, maquiller, taille_visage
from segmentation import CLASSES_LEVRES, segmenter
from suivi import FiltreOneEuro, cadence, lire_video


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


def trouver(nom):
    """Cherche un fichier de données dans le projet ou dans les données Kaggle."""
    dossiers = ["donnees", "../donnees", "/kaggle/input/**"]
    trouves = [f for d in dossiers for f in glob.glob(f"{d}/{nom}", recursive=True)]
    return trouves[0] if trouves else None


def rotation(points):
    """0 = visage de face ; plus grand = tête tournée (le nez s'éloigne du milieu des yeux)."""
    axe = (points[263] - points[33]) / np.linalg.norm(points[263] - points[33])
    nez = points[1] - (points[33] + points[263]) / 2
    return abs(nez @ axe) / taille_visage(points)


def saccades(positions, tailles):
    """Changement brusque de vitesse entre 3 images, en % de la taille du visage."""
    ecart = np.linalg.norm(positions[2:] - 2 * positions[1:-1] + positions[:-2], axis=2)
    return 100 * (ecart.mean(axis=1) / tailles[1:-1]).mean()


def tester_video(chemin):
    """Suit le visage dans une vraie vidéo.

    Renvoie une image sur 10, les points stabilisés {numéro d'image: points} et les mesures."""
    fps = cadence(chemin)
    detecteur = creer_detecteur(vision.RunningMode.VIDEO)
    images, suivis, seuls = {}, [], []
    for i, image in enumerate(lire_video(chemin)):
        if i % 10 == 0:
            images[i] = image
        image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        suivis.append(extraire_points(detecteur.detect_for_video(image_mp, int(i * 1000 / fps)), image))
        seuls.append(detecter_points(image, detecteur_image))

    # On compare les méthodes sur les images où le visage est trouvé par les deux modes
    bons = [i for i in range(len(suivis)) if suivis[i] is not None and seuls[i] is not None]
    seul, suivi = np.array([seuls[i] for i in bons]), np.array([suivis[i] for i in bons])
    lisse = one_euro(suivi, 1 / fps)
    tailles = np.array([taille_visage(p) for p in suivi])

    stables = dict(zip(bons, lisse))

    # Accord entre nos lèvres et celles du CNN, sur les images gardées
    accords = {"face": [], "tournée": []}
    for i in images.keys() & stables.keys():
        image, points = images[i], stables[i]
        levres = creer_masque("levres", image.shape, points) > 0.5
        cnn_levres = np.isin(segmenter(image, points), CLASSES_LEVRES)
        accords["face" if rotation(points) < 0.15 else "tournée"].append(iou(levres, cnn_levres))

    return images, stables, {
        "Images": len(suivis),
        "Visage suivi (%)": 100 * sum(p is not None for p in suivis) / len(suivis),
        "Saccades, image par image (%)": saccades(seul, tailles),
        "Saccades, mode vidéo (%)": saccades(suivi, tailles),
        "Saccades, One Euro (%)": saccades(lisse, tailles),
        "Écart dû au filtre (%)": 100 * (np.linalg.norm(lisse - suivi, axis=2).mean(axis=1) / tailles).mean(),
        "IoU lèvres, de face": np.mean(accords["face"] or [np.nan]),
        "IoU lèvres, tête tournée": np.mean(accords["tournée"] or [np.nan]),
    }

VIDEOS = {nom: trouver(f"{nom.lower()}.mp4") for nom in ("Rimel", "Aziz")}


def comparer_annotations(chemin):
    """IoU entre nos lèvres et les contours tracés à la main avec src/annoter.py."""
    for nom, contours in json.load(open(chemin)).items():
        if nom not in tests:
            continue
        images, stables, _ = tests[nom]
        scores = []
        for numero, contour in contours.items():
            if int(numero) not in stables:  # visage perdu sur cette image
                scores.append(0)
                continue
            verite, nos_levres = np.zeros((2, *images[0].shape[:2]), np.uint8)
            cv2.fillPoly(verite, [np.int32(contour)], 1)
            cv2.fillPoly(nos_levres, [np.int32(stables[int(numero)][LEVRES_EXTERIEUR])], 1)
            scores.append(iou(verite == 1, nos_levres == 1))
        print(f"{nom} : IoU moyen {np.mean(scores):.2f}, plus faible {np.min(scores):.2f} "
              f"({len(scores)} images annotées)")

ANNOTATIONS = trouver("annotations.json")


if __name__ == "__main__":
    image_test = cv2.cvtColor(cv2.imread("../images/visage_test.jpg"), cv2.COLOR_BGR2RGB)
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

    tests = {nom: tester_video(chemin) for nom, chemin in VIDEOS.items() if chemin}
    if tests:
        print(f"{'Mesure':<32}" + "".join(f"{nom:>10}" for nom in tests))
        for mesure in next(iter(tests.values()))[2]:
            print(f"{mesure:<32}" + "".join(f"{t[2][mesure]:>10.2f}" for t in tests.values()))
    else:
        print("Vidéos personnelles absentes : seule la vidéo de test est évaluée.")

    if ANNOTATIONS:
        comparer_annotations(ANNOTATIONS)
    else:
        print("Aucune annotation. Pour en créer : python src/annoter.py")
