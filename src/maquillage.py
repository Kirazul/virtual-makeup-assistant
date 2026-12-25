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

    return creer_masque_forme(FORMES[zone], forme, points)  # personnages, définis en 4.5


def couleur_en_lab(couleur_hex):
    """Convertit une couleur « #RRGGBB » en LAB."""
    rgb = [int(couleur_hex[i:i + 2], 16) for i in (1, 3, 5)]
    pixel = np.uint8([[rgb]])  # une image d'un seul pixel
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

# Part de la luminosité qui change : forte pour le liner, faible pour le blush.
# Les zones absentes de cette liste sont peintes complètement (1.0).
FORCE_LUMINOSITE = {"levres": 0.6, "fard": 0.5, "blush": 0.1}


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
        decalage = (cible[0] - moyenne) * FORCE_LUMINOSITE.get(zone, 1.0)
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
    "Soirée": {"levres": ("#A3081F", 0.75), "fard": ("#4A2C4F", 0.55),
               "liner": ("#0A0A0A", 0.85), "blush": ("#D45D6A", 0.35)},
}

# Oeil complet = paupière supérieure + paupière inférieure
OEIL_DROIT = PAUPIERE_DROITE + [155, 154, 153, 145, 144, 163, 7]

OEIL_GAUCHE = PAUPIERE_GAUCHE + [382, 381, 380, 374, 373, 390, 249]

YEUX = [OEIL_DROIT, OEIL_GAUCHE]

# Contour du visage, et masque de super-héros (des sourcils au haut des joues)
VISAGE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
          152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

MASQUE_HEROS = [70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300, 383, 372, 346,
                347, 348, 349, 195, 120, 119, 118, 117, 143, 156]

# Visage sans le front : tempes, mâchoire, puis sourcils
SOURCILS = [70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300]

VISAGE_SANS_FRONT = VISAGE[VISAGE.index(389):VISAGE.index(162) + 1] + SOURCILS

PAS_PEINT = YEUX + [LEVRES_EXTERIEUR]  # zones laissées naturelles

# Tracé du look Cyber, et points lumineux au bout des lignes
CIRCUIT = [[127, 116, 118, 100], [147, 205, 36], [205, 212, 170], [10, 151, 9],
           [356, 345, 347, 329], [376, 425, 266], [425, 432, 395]]

BOUTS = [100, 36, 170, 9, 329, 266, 395]


def etoile(rayon, x=0.0):
    """Étoile à 5 branches : 10 sommets, un grand rayon puis un petit."""
    angles = np.pi + np.arange(10) * np.pi / 5
    rayons = np.where(np.arange(10) % 2 == 0, rayon, 0.4 * rayon)
    return np.stack([x + rayons * np.cos(angles), rayons * np.sin(angles)], axis=1).tolist()


def bande(hauteur, epaisseur, phase=0):
    """Bande inclinée et ondulée qui traverse tout le visage."""
    x = np.linspace(-0.8, 0.8, 24)
    haut = hauteur + 0.35 * x + 0.035 * np.sin(9 * x + phase)
    bas = haut + epaisseur * (1 + 0.35 * np.sin(6 * x + phase))
    return np.concatenate([np.stack([x, haut], 1), np.stack([x, bas], 1)[::-1]]).tolist()

# Une forme = des dessins simples, placés sur les points du visage :
#   pleins / vides : contours à remplir / à effacer      lignes : traits
#   limite  : zone à ne pas dépasser (le visage entier par défaut)
#   ronds   : [point, rayon horizontal, rayon vertical]
#   dessins : [point, sommets]   ronds_vides : [point, décalage, rayon]
# Toutes les tailles sont des fractions de la distance entre les yeux.
FORMES = {
    "masque_heros": {"pleins": [MASQUE_HEROS], "vides": YEUX, "flou": 0.012},
    "contour_heros": {"lignes": [MASQUE_HEROS + MASQUE_HEROS[:1]], "epaisseur": 0.03, "flou": 0.008},

    # Camouflage : une base kaki, puis des bandes ondulées vertes et brunes
    "camo_base": {"pleins": [VISAGE_SANS_FRONT], "vides": PAS_PEINT, "flou": 0.03},
    "camo_vert": {"dessins": [[4, bande(y, 0.17)] for y in (-0.46, 0.00, 0.44)],
                  "limite": VISAGE_SANS_FRONT, "vides": PAS_PEINT, "flou": 0.02},
    "camo_brun": {"dessins": [[4, bande(y, 0.09, phase=2)] for y in (-0.22, 0.24, 0.66)],
                  "limite": VISAGE_SANS_FRONT, "vides": PAS_PEINT, "flou": 0.02},

    # Bandes noires des sportifs, plus fines vers l'extérieur
    "bandes_sport": {"dessins": [[119, [[-0.22, -0.02], [0.10, -0.05], [0.10, 0.06], [-0.22, 0.04]]],
                                 [348, [[0.22, -0.02], [-0.10, -0.05], [-0.10, 0.06], [0.22, 0.04]]]],
                     "flou": 0.012},

    # Drapeau tunisien : fond rouge, disque blanc, croissant et étoile rouges
    "drapeau": {"dessins": [[joue, [[-0.19, -0.13], [0.19, -0.13], [0.19, 0.13], [-0.19, 0.13]]]
                            for joue in JOUES], "flou": 0.010},
    "disque": {"ronds": [[joue, 0.090, 0.090] for joue in JOUES], "flou": 0.004},
    "croissant": {"ronds": [[joue, 0.066, 0.066] for joue in JOUES],
                  "ronds_vides": [[joue, 0.018, 0.053] for joue in JOUES], "flou": 0.002},
    "etoile": {"dessins": [[joue, etoile(0.040, x=0.022)] for joue in JOUES], "flou": 0.002},

    # Lignes néon : un halo large et flou, puis un trait fin et clair
    "halo": {"lignes": CIRCUIT, "epaisseur": 0.07, "flou": 0.09},
    "neon": {"lignes": CIRCUIT, "ronds": [[point, 0.025, 0.025] for point in BOUTS],
             "epaisseur": 0.018, "flou": 0.004},
}


def creer_masque_forme(forme, taille_image, points):
    """Dessine une forme de FORMES et renvoie son masque, entre 0 et 1."""
    masque = np.zeros(taille_image[:2], dtype=np.float32)
    taille = taille_visage(points)
    # Axes du visage : les dessins tournent avec la tête
    axe_x = points[COINS_YEUX[1]] - points[COINS_YEUX[0]]
    axe_y = np.array([-axe_x[1], axe_x[0]])
    angle = np.degrees(np.arctan2(axe_x[1], axe_x[0]))

    def rond(centre, rx, ry, valeur):
        x, y = centre.astype(int)
        cv2.ellipse(masque, (int(x), int(y)), (int(rx * taille), int(ry * taille)),
                    angle, 0, 360, valeur, -1, cv2.LINE_AA)

    for contour in forme.get("pleins", []):
        remplir(masque, points, contour, 1.0)
    for point, sommets in forme.get("dessins", []):
        sommets = [points[point] + x * axe_x + y * axe_y for x, y in sommets]
        cv2.fillPoly(masque, [np.int32(sommets)], 1.0, cv2.LINE_AA)
    for ligne in forme.get("lignes", []):
        epaisseur = max(int(forme["epaisseur"] * taille), 1)
        cv2.polylines(masque, [np.int32(points[ligne])], False, 1.0, epaisseur, cv2.LINE_AA)
    for point, rx, ry in forme.get("ronds", []):
        rond(points[point], rx, ry, 1.0)

    # Rien ne doit dépasser du visage, même quand la tête tourne
    visage = np.zeros_like(masque)
    remplir(visage, points, forme.get("limite", VISAGE), 1.0)
    masque *= visage

    # On efface à la fin : yeux, lèvres, intérieur du croissant
    for contour in forme.get("vides", []):
        remplir(masque, points, contour, 0.0)
    for point, decalage, rayon in forme.get("ronds_vides", []):
        rond(points[point] + decalage * axe_x, rayon, rayon, 0.0)

    return adoucir(masque, forme["flou"] * taille)

LOOKS_PERSONNAGES = {
    "Super-héros": {"masque_heros": ("#A30F1E", 0.90), "contour_heros": ("#F2B632", 0.90)},
    "Camouflage": {"camo_base": ("#7A7A48", 0.80), "camo_vert": ("#34502C", 0.90),
                   "camo_brun": ("#2A221A", 0.90)},
    "Sportif": {"bandes_sport": ("#0E0E10", 0.92)},
    "Tunisie": {"drapeau": ("#E70013", 0.90), "disque": ("#FFFFFF", 0.95),
                "croissant": ("#E70013", 0.95), "etoile": ("#E70013", 0.95)},
    "Cyber": {"halo": ("#00B4FF", 0.55), "neon": ("#C8FBFF", 0.95)},
}

LOOKS = {**LOOKS_PERSONNAGES, **LOOKS}  # les personnages d'abord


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
