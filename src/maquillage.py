"""Zones du visage, masques, couleurs et looks."""
import os
import urllib.request

import cv2
import numpy as np

URL_PROJET = "https://raw.githubusercontent.com/Kirazul/virtual-makeup-assistant/main/"


def dessiner_points(image, points):
    """Dessine un petit cercle vert sur chaque point."""
    copie = image.copy()
    rayon = max(image.shape[1] // 250, 1)  # visible aussi sur une grande photo
    for x, y in points.astype(int):
        cv2.circle(copie, (int(x), int(y)), rayon, (0, 255, 0), -1)
    return copie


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

# Oeil complet = paupière supérieure + paupière inférieure
OEIL_DROIT = PAUPIERE_DROITE + [155, 154, 153, 145, 144, 163, 7]

OEIL_GAUCHE = PAUPIERE_GAUCHE + [382, 381, 380, 374, 373, 390, 249]


def taille_visage(points):
    """Distance entre les coins externes des yeux : notre unité de mesure.

    De profil, les yeux semblent se rapprocher. On utilise alors la hauteur
    du visage (front-menton), qui vaut environ deux fois cette distance."""
    yeux = np.linalg.norm(points[33] - points[263])
    hauteur = np.linalg.norm(points[10] - points[152])
    return max(yeux, hauteur / 2)

# Visage 3D moyen fourni par MediaPipe : 468 sommets reliés par 898 triangles
VISAGE_3D = "visage_3d.obj"

if not os.path.exists(VISAGE_3D):
    urllib.request.urlretrieve(URL_PROJET + "images/visage_3d.obj", VISAGE_3D)


def lire_visage_3d(chemin):
    """Lit les sommets (lignes « v ») et les triangles (lignes « f ») du fichier."""
    lignes = [ligne.split() for ligne in open(chemin)]
    sommets = np.array([l[1:4] for l in lignes if l and l[0] == "v"], dtype=float)
    triangles = np.array([[int(n.split("/")[0]) - 1 for n in l[1:4]]
                          for l in lignes if l and l[0] == "f"])
    # Repère de dessin : (0, 0) entre les yeux, 1 = distance entre les yeux, y vers le bas
    centre, unite = (sommets[33] + sommets[263]) / 2, sommets[263, 0] - sommets[33, 0]
    return (sommets - centre) / unite * [1, -1, 1], triangles

SOMMETS, TRIANGLES = lire_visage_3d(VISAGE_3D)


def aires(points):
    """Aire de chaque triangle, avec un signe : positif = le triangle nous fait face."""
    a, b, c = points[TRIANGLES[:, 0]], points[TRIANGLES[:, 1]], points[TRIANGLES[:, 2]]
    return (c - a)[:, 0] * (b - a)[:, 1] - (c - a)[:, 1] * (b - a)[:, 0]


def ancrer(dessin):
    """Trouve, pour chaque sommet d'un dessin, son triangle et sa place dans ce triangle.

    La place est donnée par 3 poids (coordonnées barycentriques) dont la somme vaut 1."""
    devant = TRIANGLES[aires(SOMMETS[:, :2]) > 1e-6]
    a, b, c = (SOMMETS[devant[:, k], :2] for k in range(3))
    numeros, poids = [], []
    for sommet in np.array(dessin, dtype=float):
        # w1 et w2 résolvent : sommet = a + w1 (b - a) + w2 (c - a)
        u, v, d = b - a, c - a, sommet - a
        double = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        w1 = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / double
        w2 = (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / double
        w = np.stack([1 - w1 - w2, w1, w2], axis=1)
        choix = np.argmax(np.minimum(w.min(axis=1), 0))  # le triangle qui contient le sommet
        w = np.clip(w[choix], 0, 1)                      # hors du visage : ramené au bord
        numeros.append(devant[choix])
        poids.append(w / w.sum())
    return np.array(numeros), np.array(poids)


def ancrer_points(indices):
    """Même format pour un contour fait de points MediaPipe : un seul poids, égal à 1."""
    return np.array([[i, i, i] for i in indices]), np.array([[1.0, 0.0, 0.0]] * len(indices))


def placer(ancrage, points, visibles):
    """Position du dessin dans l'image, sans la partie cachée par la rotation de la tête."""
    numeros, poids = ancrage
    position = (points[numeros] * poids[:, :, None]).sum(axis=1)  # moyenne pondérée
    return position[visibles[numeros].all(axis=1)]


def miroir(dessin):
    """Copie un dessin de l'autre côté du visage."""
    return [[-x, y] for x, y in dessin]

# Une forme = des contours à remplir, à tracer ou à effacer.
# « epaisseur » et « flou » sont des fractions de la distance entre les yeux.
JOUE = [[0.36, 0.36], [0.46, 0.26], [0.62, 0.12], [0.74, 0.02], [0.76, 0.14],
        [0.66, 0.30], [0.52, 0.42], [0.40, 0.44]]

FORMES = {
    "levres": {"pleins": [ancrer_points(LEVRES_EXTERIEUR)],
               "vides": [ancrer_points(LEVRES_INTERIEUR)], "flou": 0.02},
    "fard": {"pleins": [ancrer_points(FARD_DROIT), ancrer_points(FARD_GAUCHE)],
             "vides": [ancrer_points(OEIL_DROIT), ancrer_points(OEIL_GAUCHE)], "flou": 0.07},
    "liner": {"lignes": [ancrer_points(PAUPIERE_DROITE), ancrer_points(PAUPIERE_GAUCHE)],
              "pleins": [ancrer_points([160, 33, 226]), ancrer_points([387, 263, 446])],
              "epaisseur": 0.022, "flou": 0.008},
    "blush": {"pleins": [ancrer(JOUE), ancrer(miroir(JOUE))], "flou": 0.16},
}


def aire(contour):
    """Aire d'un contour, en pixels carrés."""
    return cv2.contourArea(contour.astype(np.float32))


def longueur(ligne):
    """Longueur d'une ligne, en pixels."""
    return cv2.arcLength(ligne.astype(np.float32), False)


def modele(ancrage):
    """Le même dessin sur le visage 3D moyen, vu de face : il sert de référence."""
    numeros, poids = ancrage
    return (SOMMETS[numeros, :2] * poids[:, :, None]).sum(axis=1)


def pixels(sommets):
    """Coordonnées pour OpenCV : 4 bits après la virgule, donc des bords plus précis."""
    return np.round(sommets * 16).astype(np.int32)


def analyser_pose(points, taille_image):
    """Trouve les points visibles et la surface du visage tournée vers la caméra."""
    face = TRIANGLES[aires(points) > 0]
    visibles = np.zeros(len(points), dtype=bool)
    visibles[face] = True
    surface = np.zeros(taille_image[:2], dtype=np.float32)
    for triangle in pixels(points[face]):
        cv2.fillConvexPoly(surface, triangle, 1.0, cv2.LINE_8, shift=4)
    return visibles, adoucir(surface, 0.02 * taille_visage(points))


def adoucir(masque, rayon):
    """Floute les bords du masque pour éviter un effet « autocollant »."""
    noyau = 2 * max(int(rayon), 1) + 1  # la taille du noyau doit être impaire
    return cv2.GaussianBlur(masque, (noyau, noyau), 0)


def opacite(mesure, reference):
    """1 = dessin vu de face. Diminue jusqu'à 0 quand il est vu presque par la tranche."""
    return float(np.clip((mesure / reference - 0.15) / 0.25, 0, 1))


def creer_masque(zone, taille_image, points, pose=None):
    """Renvoie un masque entre 0 (rien) et 1 (maquillage) pour une zone."""
    forme, taille = FORMES[zone], taille_visage(points)
    visibles, surface = pose or analyser_pose(points, taille_image)
    masque = np.zeros(taille_image[:2], dtype=np.float32)

    for ancrage in forme.get("pleins", []):
        contour = placer(ancrage, points, visibles)
        if len(contour) > 2:  # sinon ce côté du visage est caché
            valeur = opacite(aire(contour), aire(modele(ancrage)) * taille ** 2)
            cv2.fillPoly(masque, [pixels(contour)], valeur, cv2.LINE_AA, shift=4)

    for ancrage in forme.get("lignes", []):
        ligne = placer(ancrage, points, visibles)
        if len(ligne) > 1:
            valeur = opacite(longueur(ligne), longueur(modele(ancrage)) * taille)
            epaisseur = max(round(forme["epaisseur"] * taille), 1)
            cv2.polylines(masque, [pixels(ligne)], False, valeur, epaisseur, cv2.LINE_AA, shift=4)

    for ancrage in forme.get("vides", []):  # on efface à la fin : dents, yeux...
        contour = placer(ancrage, points, visibles)
        if len(contour) > 2:
            cv2.fillPoly(masque, [pixels(contour)], 0.0, cv2.LINE_AA, shift=4)

    return adoucir(masque, forme["flou"] * taille) * surface  # rien ne dépasse du visage


def couleur_en_lab(couleur_hex):
    """Convertit une couleur « #RRGGBB » en LAB."""
    rgb = [int(couleur_hex[i:i + 2], 16) for i in (1, 3, 5)]
    pixel = np.uint8([[rgb]])  # une image d'un seul pixel
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

# Part de la luminosité qui change : forte pour le liner, faible pour le blush.
# Les zones absentes de cette liste sont peintes complètement (1.0).
FORCE_LUMINOSITE = {"levres": 0.6, "fard": 0.6, "blush": 0.15}


def mesurer_eclairage(luminosite, surface):
    """1 = visage bien éclairé ; plus petit = pièce sombre, donc peinture plus sombre."""
    moyenne = luminosite[surface > 0.5].mean() if (surface > 0.5).any() else 160
    return float(min(0.35 + 0.65 * moyenne / 160, 1))


def appliquer_zones(image, points, reglages):
    """Applique chaque zone. reglages = {zone: (couleur, intensité entre 0 et 1)}."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    origine = lab[:, :, 0].copy()  # les ombres d'origine du visage
    pose = analyser_pose(points, image.shape)
    eclairage = mesurer_eclairage(origine, pose[1])

    for zone, (couleur, intensite) in reglages.items():
        masque = creer_masque(zone, image.shape, points, pose) * intensite
        if masque.sum() == 0:  # intensité nulle ou zone cachée
            continue
        cible = couleur_en_lab(couleur)

        # Luminosité L : la peinture reçoit les mêmes ombres que la peau
        ombres = np.clip(origine / np.average(origine, weights=masque), 0, 1.4)
        peinture = cible[0] * eclairage * ombres
        poids = masque * FORCE_LUMINOSITE.get(zone, 1.0)
        lab[:, :, 0] += poids * (peinture - lab[:, :, 0])

        # Couleur A et B (128 = gris) : moins vive dans l'ombre et dans une pièce sombre
        for canal in (1, 2):
            teinte = 128 + (cible[canal] - 128) * eclairage * np.minimum(ombres, 1)
            lab[:, :, canal] += masque * (teinte - lab[:, :, canal])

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
    "Soirée": {"fard": ("#6E3B3F", 0.65), "liner": ("#0A0A0A", 0.85),
               "blush": ("#B8574F", 0.28), "levres": ("#9E1228", 0.78)},
}

# Les dessins utilisent le repère du visage : (0, 0) est entre les yeux,
# 1 = distance entre les yeux, x va vers la droite et y vers le bas.
YEUX = [ancrer_points(OEIL_DROIT), ancrer_points(OEIL_GAUCHE)]

# Contour complet du visage
VISAGE_ENTIER = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
                 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
                 54, 103, 67, 109]


def arrondir(contour, tours=3):
    """Coupe les coins d'un contour fermé, plusieurs fois : il devient une courbe."""
    p = np.array(contour, dtype=float)
    for _ in range(tours):
        suivant = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * suivant, 0.25 * p + 0.75 * suivant], 1).reshape(-1, 2)
    return p.tolist()


def detailler(contour, pas=0.03, ferme=True):
    """Ajoute des sommets sur les côtés, pour que le dessin épouse la courbe du visage."""
    contour = contour + contour[:1] if ferme else contour
    sortie = []
    for debut, fin in zip(np.array(contour), np.array(contour[1:])):
        nombre = max(int(np.linalg.norm(fin - debut) / pas), 1)
        sortie += [debut + (fin - debut) * k / nombre for k in range(nombre)]
    return [list(s) for s in sortie] + ([] if ferme else [contour[-1]])


def rond(x, y, rayon):
    """Cercle fait de 40 sommets."""
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return np.stack([x + rayon * np.cos(angles), y + rayon * np.sin(angles)], 1).tolist()


def etoile(x, y, rayon):
    """Étoile à 5 branches : 10 sommets, un grand rayon puis un petit."""
    angles = np.pi + np.arange(10) * np.pi / 5
    rayons = np.where(np.arange(10) % 2 == 0, rayon, 0.4 * rayon)
    return np.stack([x + rayons * np.cos(angles), y + rayons * np.sin(angles)], 1).tolist()


def taches(graine, part):
    """Taches de camouflage : du bruit flouté, dont on garde les valeurs les plus hautes."""
    bruit = np.random.default_rng(graine).normal(size=(230, 200)).astype(np.float32)
    bruit = cv2.GaussianBlur(bruit, (0, 0), sigmaX=11, sigmaY=6)
    zone = (bruit > np.quantile(bruit, 1 - part)).astype(np.uint8)

    # 1 pixel du bruit = 0.01 unité. On ne garde que l'intérieur du visage.
    origine = np.array([-1.0, -0.75])
    visage = np.zeros_like(zone)
    cv2.fillPoly(visage, [np.int32((SOMMETS[VISAGE_ENTIER, :2] - origine) * 100)], 1)
    contours, _ = cv2.findContours(zone & visage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [ancrer(c[::3, 0] * 0.01 + origine) for c in contours if len(c) > 40]

# Masque de super-héros : on dessine la moitié droite, le miroir fait l'autre
DEMI_MASQUE = [[0.06, -0.17], [0.22, -0.30], [0.46, -0.36], [0.80, -0.50], [0.76, -0.16],
               [0.70, 0.08], [0.54, 0.24], [0.32, 0.25], [0.17, 0.16], [0.09, 0.25]]

MASQUE = arrondir(DEMI_MASQUE + miroir(DEMI_MASQUE)[::-1])

# Deux traits sous chaque oeil, plus fins vers l'extérieur
TRAIT_1 = [[0.17, 0.17], [0.40, 0.18], [0.68, 0.10], [0.69, 0.14], [0.42, 0.29], [0.19, 0.28]]

TRAIT_2 = [[0.29, 0.36], [0.46, 0.34], [0.66, 0.23], [0.67, 0.26], [0.48, 0.42], [0.31, 0.42]]

# Drapeau sur chaque joue
DRAPEAU = [[0.27, 0.27], [0.69, 0.27], [0.69, 0.55], [0.27, 0.55]]

CENTRES = [0.48, -0.48]

# Circuit du look Cyber (moitié droite) et points lumineux au bout des lignes
CIRCUIT = [[[0.80, -0.06], [0.62, 0.17], [0.34, 0.21]], [[0.76, 0.40], [0.56, 0.40], [0.40, 0.33]],
           [[0.56, 0.40], [0.47, 0.62], [0.47, 0.88], [0.30, 1.08]],
           [[0.10, -0.52], [0.10, -0.34], [0.34, -0.34], [0.62, -0.30]]]

BOUTS = [[0.34, 0.21], [0.40, 0.33], [0.30, 1.08], [0.10, -0.52], [0.62, -0.30]]

LIGNES = [ancrer(detailler(l, ferme=False)) for l in CIRCUIT + [miroir(l) for l in CIRCUIT]]


def deux_cotes(contour):
    """Ancre un contour et son miroir."""
    return [ancrer(detailler(contour)), ancrer(detailler(miroir(contour)))]

FORMES.update({
    "masque": {"pleins": [ancrer(detailler(MASQUE))], "vides": YEUX, "flou": 0.012},
    "bordure": {"lignes": [ancrer(detailler(MASQUE + MASQUE[:1], ferme=False))],
                "epaisseur": 0.032, "flou": 0.008},

    "camo_base": {"pleins": [ancrer_points(VISAGE_ENTIER)],
                  "vides": YEUX + [ancrer_points(LEVRES_EXTERIEUR)], "flou": 0.03},
    "camo_vert": {"pleins": taches(4, 0.42),
                  "vides": YEUX + [ancrer_points(LEVRES_EXTERIEUR)], "flou": 0.015},
    "camo_brun": {"pleins": taches(104, 0.22),
                  "vides": YEUX + [ancrer_points(LEVRES_EXTERIEUR)], "flou": 0.015},

    "traits": {"pleins": deux_cotes(arrondir(TRAIT_1, 2)) + deux_cotes(arrondir(TRAIT_2, 2)),
               "flou": 0.015},

    "drapeau": {"pleins": deux_cotes(DRAPEAU), "flou": 0.012},
    "disque": {"pleins": [ancrer(rond(x, 0.41, 0.095)) for x in CENTRES], "flou": 0.006},
    "croissant": {"pleins": [ancrer(rond(x, 0.41, 0.070)) for x in CENTRES],
                  "vides": [ancrer(rond(x + 0.018, 0.41, 0.056)) for x in CENTRES], "flou": 0.004},
    "etoile": {"pleins": [ancrer(etoile(x + 0.022, 0.41, 0.042)) for x in CENTRES], "flou": 0.004},

    "halo": {"lignes": LIGNES, "epaisseur": 0.07, "flou": 0.10},
    "neon": {"lignes": LIGNES, "epaisseur": 0.018, "flou": 0.006,
             "pleins": [ancrer(rond(x * cote, y, 0.024)) for x, y in BOUTS for cote in (1, -1)]},
})

LOOKS_PERSONNAGES = {
    "Super-héros": {"masque": ("#A30F1E", 0.92), "bordure": ("#E8B23A", 0.95)},
    "Camouflage": {"camo_base": ("#8A8458", 0.85), "camo_vert": ("#3E5631", 0.90),
                   "camo_brun": ("#2E261D", 0.90)},
    "Sportif": {"traits": ("#101012", 0.92)},
    "Tunisie": {"drapeau": ("#E70013", 0.92), "disque": ("#FFFFFF", 0.95),
                "croissant": ("#E70013", 0.95), "etoile": ("#E70013", 0.95)},
    "Cyber": {"halo": ("#00A8FF", 0.60), "neon": ("#D8FCFF", 0.95)},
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
