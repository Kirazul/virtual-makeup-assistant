"""Tracer à la main le contour des lèvres, pour évaluer le suivi. Lancer : python annoter.py

Clic gauche : ajouter un point      Z : annuler le dernier point
Entrée : valider l'image            Échap : quitter en gardant le travail déjà validé
"""
import json
import os

import cv2
import numpy as np

DONNEES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "donnees")
SORTIE = os.path.join(DONNEES, "annotations.json")
IMAGES_PAR_VIDEO = 10
ZOOM_HAUTEUR = 900  # hauteur de la fenêtre, en pixels

contour = []


def cliquer(evenement, x, y, *_):
    """Ajoute un point au contour à chaque clic gauche."""
    if evenement == cv2.EVENT_LBUTTONDOWN:
        contour.append((x, y))


def annoter_image(image, titre):
    """Affiche une image et renvoie le contour tracé, ou None si on quitte."""
    contour.clear()
    zoom = ZOOM_HAUTEUR / image.shape[0]
    grande = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    while True:
        vue = grande.copy()
        cv2.putText(vue, titre, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if len(contour) > 1:
            cv2.polylines(vue, [np.int32(contour)], True, (0, 255, 0), 1, cv2.LINE_AA)
        for point in contour:
            cv2.circle(vue, point, 3, (0, 0, 255), -1)
        cv2.imshow("Annotation", vue)

        touche = cv2.waitKey(20) & 0xFF
        if touche in (ord("z"), ord("Z")) and contour:
            contour.pop()
        elif touche == 13 and len(contour) >= 6:  # Entrée
            return [[round(x / zoom, 1), round(y / zoom, 1)] for x, y in contour]
        elif touche == 27:  # Échap
            return None


def principal():
    """Parcourt les deux vidéos et enregistre après chaque image."""
    annotations = json.load(open(SORTIE)) if os.path.exists(SORTIE) else {}
    cv2.namedWindow("Annotation")
    cv2.setMouseCallback("Annotation", cliquer)
    for nom in ("Rimel", "Aziz"):
        lecture = cv2.VideoCapture(os.path.join(DONNEES, f"{nom.lower()}.mp4"))
        total = int(lecture.get(cv2.CAP_PROP_FRAME_COUNT))
        deja = annotations.setdefault(nom, {})
        for numero in np.linspace(0, total - 1, IMAGES_PAR_VIDEO).astype(int):
            if str(numero) in deja:  # reprise d'un travail commencé
                continue
            lecture.set(cv2.CAP_PROP_POS_FRAMES, int(numero))
            ok, image = lecture.read()
            if not ok:
                continue
            resultat = annoter_image(image, f"{nom} - image {numero} : contour exterieur des levres")
            if resultat is None:
                return
            deja[str(numero)] = resultat
            json.dump(annotations, open(SORTIE, "w"))
    print("Annotations terminées :", os.path.abspath(SORTIE))


if __name__ == "__main__":
    principal()
    cv2.destroyAllWindows()
