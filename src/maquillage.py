"""Zones du visage, masques, couleurs et looks."""
import cv2
import numpy as np


def zoom_visage(image, points, marge=30):
    """Découpe l'image autour du visage."""
    x1, y1 = np.maximum(points.min(axis=0).astype(int) - marge, 0)
    x2, y2 = points.max(axis=0).astype(int) + marge
    return image[y1:y2, x1:x2]

# Chaque nombre est le numéro d'un point MediaPipe. Relier les points donne un contour.
LEVRES_EXTERIEUR = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                    375, 321, 405, 314, 17, 84, 181, 91, 146]

LEVRES_INTERIEUR = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                    324, 318, 402, 317, 14, 87, 178, 88, 95]

# Bord de la paupière supérieure, du coin externe au coin interne de l'oeil
PAUPIERE_DROITE = [33, 246, 161, 160, 159, 158, 157, 173, 133]

PAUPIERE_GAUCHE = [263, 466, 388, 387, 386, 385, 384, 398, 362]

# Paupière + ligne située sous le sourcil = zone du fard
FARD_DROIT = PAUPIERE_DROITE + [221, 222, 223, 224, 225]

FARD_GAUCHE = PAUPIERE_GAUCHE + [441, 442, 443, 444, 445]

# Centre des joues, et coins externes des yeux (pour mesurer la taille du visage)
JOUES = [50, 280]

COINS_YEUX = [33, 263]


def taille_visage(points):
    """Distance entre les deux yeux : elle sert d'unité de mesure."""
    return np.linalg.norm(points[COINS_YEUX[0]] - points[COINS_YEUX[1]])


def remplir(masque, points, indices, valeur):
    """Remplit le polygone formé par les points demandés."""
    cv2.fillPoly(masque, [points[indices].astype(np.int32)], valeur)


def adoucir(masque, rayon):
    """Floute les bords du masque pour éviter un effet « autocollant »."""
    noyau = 2 * max(int(rayon), 1) + 1  # la taille du noyau doit être impaire
    return cv2.GaussianBlur(masque, (noyau, noyau), 0)


def creer_masque(zone, forme, points):
    """Renvoie un masque entre 0 (rien) et 1 (maquillage) pour une zone."""
    masque = np.zeros(forme[:2], dtype=np.float32)
    taille = taille_visage(points)

    if zone == "levres":
        remplir(masque, points, LEVRES_EXTERIEUR, 1.0)
        remplir(masque, points, LEVRES_INTERIEUR, 0.0)  # on retire dents et langue
        return adoucir(masque, 0.02 * taille)

    if zone == "fard":
        remplir(masque, points, FARD_DROIT, 1.0)
        remplir(masque, points, FARD_GAUCHE, 1.0)
        return adoucir(masque, 0.08 * taille)

    if zone == "liner":
        epaisseur = max(int(0.025 * taille), 1)
        for paupiere in (PAUPIERE_DROITE, PAUPIERE_GAUCHE):
            ligne = points[paupiere].astype(np.int32)
            cv2.polylines(masque, [ligne], False, 1.0, epaisseur, cv2.LINE_AA)
        return adoucir(masque, 0.008 * taille)

    if zone == "blush":
        for joue in JOUES:
            x, y = points[joue].astype(int)
            cv2.circle(masque, (int(x), int(y)), int(0.16 * taille), 1.0, -1)
        return adoucir(masque, 0.20 * taille)

    return creer_masque_personnage(zone, forme, points)  # zones définies en 4.5


def couleur_en_lab(couleur_hex):
    """Convertit une couleur « #RRGGBB » en LAB."""
    rgb = [int(couleur_hex[i:i + 2], 16) for i in (1, 3, 5)]
    pixel = np.uint8([[rgb]])  # une image d'un seul pixel
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

# Part de la luminosité qui change : forte pour le liner, faible pour le blush
FORCE_LUMINOSITE = {"levres": 0.6, "fard": 0.5, "liner": 1.0, "blush": 0.1,
                    "fond": 0.8, "orbites": 1.0, "sourire": 0.8,
                    "bande_haute": 1.0, "bande_basse": 1.0}


def appliquer_zones(image, points, reglages):
    """Applique chaque zone. reglages = {zone: (couleur, intensité entre 0 et 1)}."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    for zone, (couleur, intensite) in reglages.items():
        if intensite == 0:
            continue
        masque = creer_masque(zone, image.shape, points) * intensite
        if masque.sum() == 0:  # zone hors de l'image
            continue
        cible = couleur_en_lab(couleur)

        # Luminosité L : on décale toute la zone, donc la texture reste visible
        moyenne = np.average(lab[:, :, 0], weights=masque)
        decalage = (cible[0] - moyenne) * FORCE_LUMINOSITE[zone]
        lab[:, :, 0] += masque * decalage

        # Couleur A et B : mélange entre la couleur d'origine et la couleur choisie
        for canal in (1, 2):
            lab[:, :, canal] = (1 - masque) * lab[:, :, canal] + masque * cible[canal]

    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def maquiller(image, points, reglages):
    """Maquille l'image en ne calculant que la partie du visage (plus rapide)."""
    marge = 0.2 * taille_visage(points)
    x1, y1 = np.maximum(points.min(axis=0) - marge, 0).astype(int)
    x2, y2 = np.maximum(points.max(axis=0) + marge, 0).astype(int)

    resultat = image.copy()
    visage = image[y1:y2, x1:x2]
    if visage.size > 0:  # vide si le visage est sorti de l'image
        resultat[y1:y2, x1:x2] = appliquer_zones(visage, points - [x1, y1], reglages)
    return resultat

LOOKS = {
    "Naturel": {"levres": ("#B5525C", 0.45), "fard": ("#A9746E", 0.30),
                "liner": ("#2B1B17", 0.40), "blush": ("#E0757A", 0.25)},
    "Soirée":  {"levres": ("#A3081F", 0.75), "fard": ("#4A2C4F", 0.55),
                "liner": ("#0A0A0A", 0.85), "blush": ("#D45D6A", 0.35)},
    "Pop":     {"levres": ("#D6217A", 0.70), "fard": ("#2F6FB5", 0.50),
                "liner": ("#101030", 0.70), "blush": ("#F06A8A", 0.35)},
}

CONTOUR_VISAGE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Oeil complet = paupière supérieure + paupière inférieure
OEIL_DROIT = PAUPIERE_DROITE + [155, 154, 153, 145, 144, 163, 7]

OEIL_GAUCHE = PAUPIERE_GAUCHE + [382, 381, 380, 374, 373, 390, 249]

# Tour des yeux, du dessous du sourcil jusqu'aux cernes
ORBITE_DROITE = [221, 222, 223, 224, 225, 226, 31, 228, 229, 230, 231, 232, 233, 244]

ORBITE_GAUCHE = [441, 442, 443, 444, 445, 446, 261, 448, 449, 450, 451, 452, 453, 464]

# Traits : du coin de la bouche vers la joue, puis deux bandes sur chaque joue
LIGNES = {
    "sourire": [[61, 216, 205], [291, 436, 425]],
    "bande_haute": [[116, 117, 118, 119], [345, 346, 347, 348]],
    "bande_basse": [[123, 50, 101], [352, 280, 330]],
}


def creer_masque_personnage(zone, forme, points):
    """Masques de la peinture de visage : fond, orbites, sourire et bandes."""
    masque = np.zeros(forme[:2], dtype=np.float32)
    taille = taille_visage(points)

    if zone == "fond":
        remplir(masque, points, CONTOUR_VISAGE, 1.0)
        remplir(masque, points, LEVRES_EXTERIEUR, 0.0)
    elif zone == "orbites":
        remplir(masque, points, ORBITE_DROITE, 1.0)
        remplir(masque, points, ORBITE_GAUCHE, 1.0)
        masque = adoucir(masque, 0.07 * taille)
    else:
        for ligne in LIGNES[zone]:
            trace = points[ligne].astype(np.int32)
            cv2.polylines(masque, [trace], False, 1.0, max(int(0.09 * taille), 1), cv2.LINE_AA)

    # Les yeux ne sont jamais peints
    remplir(masque, points, OEIL_DROIT, 0.0)
    remplir(masque, points, OEIL_GAUCHE, 0.0)
    return adoucir(masque, 0.02 * taille)

# « Supporter » porte le rouge et le blanc de la Tunisie
LOOKS_PERSONNAGES = {
    "Joker": {"fond": ("#F2F2EE", 0.80), "orbites": ("#101418", 0.90),
              "sourire": ("#A80F1C", 0.85), "levres": ("#A80F1C", 0.90)},
    "Guerrier": {"orbites": ("#15120F", 0.75), "bande_haute": ("#15120F", 0.85),
                 "bande_basse": ("#15120F", 0.85)},
    "Supporter": {"bande_haute": ("#E70013", 0.90), "bande_basse": ("#FFFFFF", 0.90)},
}

LOOKS.update(LOOKS_PERSONNAGES)


def conseiller_teinte(image, points):
    """Mesure la clarté de la peau (angle ITA) et propose un rouge à lèvres."""
    masque = creer_masque("blush", image.shape, points) > 0.5  # peau des joues
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    clarte, _, jaune = np.median(lab[masque], axis=0)
    ita = np.degrees(np.arctan2(clarte - 50, jaune))

    if ita > 41:
        return f"Peau claire (ITA {ita:.0f}°) : essayez un rose framboise, #C2456B."
    if ita > 10:
        return f"Peau moyenne (ITA {ita:.0f}°) : essayez un rouge corail, #C8453B."
    return f"Peau foncée (ITA {ita:.0f}°) : essayez un rouge bordeaux, #8E1B3A."
