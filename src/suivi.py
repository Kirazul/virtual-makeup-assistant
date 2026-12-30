"""Stabilisation des points et traitement des vidéos."""
import shutil
import subprocess
import time

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from detection import creer_detecteur, extraire_points
from maquillage import dessiner_points, maquiller, taille_visage

# FFmpeg de l'ordinateur, sinon celui installé avec imageio-ffmpeg
FFMPEG = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


class FiltreOneEuro:
    """Lisse beaucoup quand le visage est immobile, et peu quand il bouge vite."""

    def __init__(self, coupure_min=1.0, beta=100):
        self.coupure_min = coupure_min  # plus petit = plus stable à l'arrêt
        self.beta = beta                # plus grand = moins de retard en mouvement
        self.points = None              # dernière position lissée
        self.vitesse = 0.0              # dernière vitesse lissée

    def alpha(self, coupure, dt):
        """Poids de la nouvelle mesure, entre 0 et 1."""
        r = 2 * np.pi * coupure * dt
        return r / (r + 1)

    def filtrer(self, points, dt):
        """Renvoie les points lissés. dt = secondes depuis l'image précédente."""
        if self.points is None:  # première image : rien à lisser
            self.points = points
            return points

        # 1. Vitesse de chaque point, elle-même lissée
        vitesse = (points - self.points) / dt
        a = self.alpha(1.0, dt)
        self.vitesse = a * vitesse + (1 - a) * self.vitesse

        # 2. Plus le point va vite, plus on fait confiance à la nouvelle mesure
        # (divisée par la taille du visage : même réglage pour toutes les résolutions)
        rapidite = np.linalg.norm(self.vitesse, axis=1, keepdims=True) / taille_visage(points)
        a = self.alpha(self.coupure_min + self.beta * rapidite, dt)

        # 3. Moyenne pondérée entre la mesure et la position précédente
        self.points = a * points + (1 - a) * self.points
        return self.points


class SuiviVisage:
    """Détecte les points image après image, puis les stabilise."""

    def __init__(self):
        self.detecteur = creer_detecteur(vision.RunningMode.VIDEO)
        self.filtre = FiltreOneEuro()
        self.dernier_temps = -33

    def suivre(self, image, temps_ms):
        """Renvoie les points stabilisés, ou None si aucun visage n'est visible."""
        temps_ms = max(temps_ms, self.dernier_temps + 1)  # le temps doit toujours avancer
        dt = (temps_ms - self.dernier_temps) / 1000
        self.dernier_temps = temps_ms

        image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        points = extraire_points(self.detecteur.detect_for_video(image_mp, temps_ms), image)

        if points is None:  # visage perdu : on oublie l'ancienne position
            self.filtre = FiltreOneEuro()
            return None

        return self.filtre.filtrer(points, dt)


def lire_video(chemin):
    """Donne les images RGB d'une vidéo une par une, pour ne pas remplir la mémoire."""
    lecture = cv2.VideoCapture(chemin)
    annoncees, lues = int(lecture.get(cv2.CAP_PROP_FRAME_COUNT)), 0
    while True:
        ok, image = lecture.read()
        if not ok:  # fin de la vidéo
            break
        lues += 1
        yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV lit en BGR
    lecture.release()
    if lues < 0.9 * annoncees:
        print(f"Attention : {lues} images lues sur {annoncees} dans {chemin}")


def cadence(chemin):
    """Nombre d'images par seconde (25 si la vidéo ne le précise pas)."""
    return cv2.VideoCapture(chemin).get(cv2.CAP_PROP_FPS) or 25


def maquiller_video(chemin, reglages, sortie="resultat.mp4", retouche=None,
                    montrer_points=False, largeur_max=720):
    """Maquille chaque image d'une vidéo et renvoie (chemin du résultat, statistiques).

    retouche : fonction facultative appelée après le maquillage (le CNN de la section 6)."""
    fps = cadence(chemin)
    suivi = SuiviVisage()
    ecriture = None
    total = visages = 0
    debut = time.time()

    for image in lire_video(chemin):
        # On réduit les grandes vidéos (dimensions paires exigées par le format mp4)
        echelle = min(1, largeur_max / image.shape[1])
        taille = [int(c * echelle) // 2 * 2 for c in (image.shape[1], image.shape[0])]
        image = cv2.resize(image, taille)

        points = suivi.suivre(image, int(total * 1000 / fps))
        if points is not None:
            maquillee = maquiller(image, points, reglages)
            if retouche:
                maquillee = retouche(image, maquillee, points)
            image = dessiner_points(maquillee, points) if montrer_points else maquillee
            visages += 1

        if ecriture is None:
            ecriture = cv2.VideoWriter("temporaire.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps, taille)
        ecriture.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        total += 1

    if total == 0:
        raise ValueError("Vidéo illisible ou vide")
    ecriture.release()
    duree = time.time() - debut

    # Conversion en H.264, le format lu par les navigateurs
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", "temporaire.mp4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", sortie], check=True)
    return sortie, {"images": total, "visages (%)": 100 * visages / total,
                    "images/seconde": total / duree}
