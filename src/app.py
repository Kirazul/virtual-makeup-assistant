"""Interface Gradio. Lancer : python app.py"""
import json

import cv2
import gradio as gr

from detection import URL_MODELE, detecter_points, detecteur_image
from maquillage import (FORCE_LUMINOSITE, FORMES, LOOKS, TRIANGLES, aire, conseiller_teinte,
                        dessiner_points, longueur, maquiller, modele, zoom_visage)
from segmentation import GPU, proteger, segmenter
from suivi import maquiller_video


def preparer_look(nom, force):
    """Multiplie l'intensité de chaque zone par la force choisie."""
    return {zone: (couleur, intensite * force)
            for zone, (couleur, intensite) in LOOKS[nom].items()}


def choisir_look(evenement: gr.SelectData):
    """Renvoie le nom du look correspondant à la vignette cliquée."""
    return list(LOOKS)[evenement.index]


def traiter_image(image, nom, force, avec_cnn, montrer_points):
    """Onglet Photo : renvoie (avant, après) et un conseil de teinte."""
    if image is None:  # pas encore de photo
        return None, ""
    points = detecter_points(image, detecteur_image)
    if points is None:
        gr.Warning("Aucun visage trouvé. Essayez une photo de face, bien éclairée.")
        return (image, image), ""

    resultat = maquiller(image, points, preparer_look(nom, force))
    if avec_cnn:
        resultat = proteger(image, resultat, points)
    if montrer_points:
        resultat = dessiner_points(resultat, points)
    return (image, resultat), conseiller_teinte(image, points)


def traiter_video(chemin, nom, force, avec_cnn, montrer_points):
    """Onglet Vidéo : renvoie la vidéo maquillée et les mesures du suivi."""
    if chemin is None:
        raise gr.Error("Ajoutez d'abord une vidéo.")
    sortie, stats = maquiller_video(chemin, preparer_look(nom, force),
                                    retouche=proteger if avec_cnn else None,
                                    montrer_points=montrer_points)
    return sortie, (f"{stats['images']} images · visage suivi dans {stats['visages (%)']:.0f} % "
                    f"des images · {stats['images/seconde']:.0f} images/seconde")


# Portrait créé par une IA (StyleGAN), domaine public
image_test = cv2.cvtColor(cv2.imread("../images/visage_test.jpg"), cv2.COLOR_BGR2RGB)
points_test = detecter_points(image_test, detecteur_image)
classes_test = segmenter(image_test, points_test)

# Couleurs et police : un thème Gradio avec des étiquettes discrètes
THEME = gr.themes.Soft(
    primary_hue="rose", neutral_hue="stone", radius_size="lg", font=gr.themes.GoogleFont("Inter"),
).set(
    block_label_background_fill="white", block_label_background_fill_dark="*neutral_800",
    block_label_text_color="*neutral_600", block_label_text_color_dark="*neutral_300",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_text_color="*neutral_500", block_title_text_color_dark="*neutral_400",
)

# Quelques règles CSS : page centrée, titre, vignettes et textes discrets
CSS = """
.gradio-container main {box-sizing: border-box; width: 100% !important;
    max-width: 960px !important; margin: 0 auto !important; padding: 16px !important;}
.titre {text-align: center; padding: 20px 0 4px;}
.titre h1 {font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em;}
.titre p {opacity: 0.65; font-size: 1.05rem;}
.conseil p {text-align: center; opacity: 0.8;}
#galerie, #galerie * {min-height: 0 !important;}
#galerie, #galerie .grid-wrap {height: auto !important; max-height: none !important;
    overflow: hidden !important;}
#galerie {background: transparent; border: 0 !important; box-shadow: none;}
#galerie .caption-label {left: 0; right: 0; bottom: 0; max-width: none; border: none;
    border-radius: 0; text-align: center; color: white; background: rgba(0, 0, 0, 0.55);}
.reglages {align-items: center;}
.direct {text-align: center;}
.direct video {position: absolute; width: 1px; height: 1px; opacity: 0;}
.direct canvas {display: block; margin: auto; width: 100%; max-width: 640px;
    border-radius: 16px; background: #1c1917; transform: scaleX(-1);}
.direct button {display: block; margin: 16px auto 8px; padding: 12px 28px; border-radius: 999px;
    background: #f43f5e; color: white; font-weight: 600; cursor: pointer;}
.direct p {opacity: 0.7;}
footer {display: none !important;}
@media (max-width: 640px) {
    .gradio-container main {padding: 0 !important;}
    #galerie .grid-container {grid-template-columns: repeat(3, minmax(0, 1fr)) !important;}
    #galerie .grid-container button {width: 100% !important; min-width: 0 !important;}
    #galerie .caption-label {font-size: 0.75rem !important; padding: 4px 0 !important;}
    .titre h1 {font-size: 1.5rem;}
    .paire {flex-direction: column;}
}
"""


def creer_vignette(nom):
    """Montre un look sur l'image de test."""
    image = maquiller(image_test, points_test, LOOKS[nom])
    image = proteger(image_test, image, points_test, classes_test)
    return zoom_visage(image, points_test, marge=10), nom


VIGNETTES = [creer_vignette(nom) for nom in LOOKS]

HTML_CAMERA = """
<div class="direct">
  <video autoplay muted playsinline></video>
  <canvas width="640" height="480"></canvas>
  <button>Démarrer la caméra</button>
  <p>Votre image reste dans votre navigateur : elle n'est jamais envoyée.</p>
</div>
"""

# Le navigateur ne comprend pas Python : le direct est donc écrit en JavaScript.
# Il reprend les mêmes étapes : points (3.2), filtre (5.1), masques (4.3), couleur (4.4).
JS_CAMERA = """
const {FORMES, LOOKS, FORCE_LUMINOSITE, TRIANGLES, MODELE} = DONNEES;
const MEDIAPIPE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0';

const video = element.querySelector('video');    // image brute, invisible
const toile = element.querySelector('canvas');   // image maquillée, visible
const bouton = element.querySelector('button');
const infos = element.querySelector('p');
const dessin = toile.getContext('2d');
// Images de travail, gardées sur le GPU : masque, surface visible, visage gris, peinture
const [pochoir, peau, gris, peinture] =
  [1, 2, 3, 4].map(() => document.createElement('canvas').getContext('2d'));
const mini = document.createElement('canvas').getContext('2d', {willReadFrequently: true});

let detecteur = null, processeur = '', actif = false, derniereImage = -1;
let filtre = null;                               // mémoire du filtre One Euro
let images = 0, debutMesure = 0;

// Étape 1 : charger MediaPipe, sur le GPU du visiteur si possible
async function chargerDetecteur() {
  const {FaceLandmarker, FilesetResolver} = await import(MEDIAPIPE + '/vision_bundle.mjs');
  const fichiers = await FilesetResolver.forVisionTasks(MEDIAPIPE + '/wasm');
  for (processeur of ['GPU', 'CPU']) {
    try {
      detecteur = await FaceLandmarker.createFromOptions(fichiers, {
        baseOptions: {modelAssetPath: MODELE, delegate: processeur}, runningMode: 'VIDEO', numFaces: 1});
      return;
    } catch (erreur) { console.warn(processeur + ' indisponible', erreur); }
  }
  throw new Error('MediaPipe indisponible');
}

let chargement = null;                           // un seul téléchargement à la fois
function charger() {
  chargement = chargement || chargerDetecteur().catch(erreur => { chargement = null; throw erreur; });
  return chargement;
}
charger().catch(() => {});                       // on commence avant le clic

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const tailleVisage = points =>
  Math.max(distance(points[33], points[263]), distance(points[10], points[152]) / 2);

// Étape 2 : stabiliser les points (filtre One Euro)
function filtrer(points, temps) {
  if (!filtre) {
    filtre = {points, temps, vitesses: points.map(() => [0, 0])};
    return points;
  }
  const dt = Math.max(temps - filtre.temps, 1) / 1000;
  const alpha = coupure => { const c = 2 * Math.PI * coupure * dt; return c / (c + 1); };
  const taille = tailleVisage(points), aVitesse = alpha(1);

  const lisses = points.map((point, i) => {
    const avant = filtre.points[i], v = filtre.vitesses[i];
    for (const k of [0, 1])
      v[k] = aVitesse * (point[k] - avant[k]) / dt + (1 - aVitesse) * v[k];
    const a = alpha(1 + 100 * Math.hypot(v[0], v[1]) / taille);
    return [a * point[0] + (1 - a) * avant[0], a * point[1] + (1 - a) * avant[1]];
  });
  filtre.points = lisses;
  filtre.temps = temps;
  return lisses;
}

// Étape 3 : trouver ce qui est visible, puis dessiner le masque d'une zone
function analyserPose(points) {
  const visibles = new Set(), surface = new Path2D();
  for (const [i, j, k] of TRIANGLES) {
    const a = points[i], b = points[j], c = points[k];
    // Aire signée : négative si le triangle est vu de dos
    if ((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0]) <= 0) continue;
    visibles.add(i).add(j).add(k);
    surface.moveTo(...a);
    surface.lineTo(...b);
    surface.lineTo(...c);
  }
  return {visibles, surface};
}

// Position d'un dessin : moyenne pondérée de 3 points du visage pour chaque sommet
function placer(ancrage, points, visibles) {
  const sommets = [];
  ancrage.numeros.forEach((n, s) => {
    if (!n.every(i => visibles.has(i))) return;  // partie cachée
    const w = ancrage.poids[s];
    sommets.push([0, 1].map(k => w[0] * points[n[0]][k] + w[1] * points[n[1]][k] + w[2] * points[n[2]][k]));
  });
  return sommets;
}

function aire(p) {
  let somme = 0;
  p.forEach((a, i) => { const b = p[(i + 1) % p.length]; somme += a[0] * b[1] - b[0] * a[1]; });
  return Math.abs(somme) / 2;
}
const longueur = p => p.slice(1).reduce((somme, b, i) => somme + distance(p[i], b), 0);
const opacite = (mesure, reference) => Math.min(Math.max((mesure / reference - 0.15) / 0.25, 0), 1);

function tracer(ctx, sommets) {
  ctx.beginPath();
  for (const sommet of sommets) ctx.lineTo(...sommet);
}

// Dessine le masque d'une zone dans « pochoir » et renvoie les sommets visibles
function creerMasque(forme, points, visibles, cadre) {
  const taille = tailleVisage(points), sommets = [];
  preparer(pochoir, cadre);
  pochoir.filter = `blur(${0.3 * forme.flou * taille + 0.3}px)`;
  pochoir.lineCap = pochoir.lineJoin = 'round';
  pochoir.lineWidth = Math.max((forme.epaisseur || 0) * taille, 1);

  for (const ancrage of forme.pleins || []) {
    const contour = placer(ancrage, points, visibles);
    pochoir.globalAlpha = opacite(aire(contour), ancrage.aire * taille ** 2);
    tracer(pochoir, contour);
    pochoir.fill();
    sommets.push(...contour);
  }
  for (const ancrage of forme.lignes || []) {
    const ligne = placer(ancrage, points, visibles);
    pochoir.globalAlpha = opacite(longueur(ligne), ancrage.longueur * taille);
    tracer(pochoir, ligne);
    pochoir.stroke();
    sommets.push(...ligne);
  }
  pochoir.globalAlpha = 1;
  pochoir.globalCompositeOperation = 'destination-out';  // gomme : dents, yeux, croissant
  for (const ancrage of forme.vides || []) {
    tracer(pochoir, placer(ancrage, points, visibles));
    pochoir.fill();
  }
  pochoir.filter = 'none';
  pochoir.globalCompositeOperation = 'destination-in';   // rien ne dépasse du visage
  pochoir.drawImage(peau.canvas, cadre.x, cadre.y);
  return sommets;
}

// Donne à une image de travail la taille du visage, et l'efface
function preparer(ctx, {x, y, largeur, hauteur}) {
  ctx.canvas.width = largeur;
  ctx.canvas.height = hauteur;
  ctx.translate(-x, -y);                         // mêmes coordonnées que l'image complète
}

// Étape 4 : préparer la couleur, avec les ombres de la peau
// peinture = luminosité de la peau × facteur (un facteur pour le rouge, le vert et le bleu)
function peindre(couleur, moyenne, eclairage, force, {x, y, largeur, hauteur}) {
  const cible = [1, 3, 5].map(i => parseInt(couleur.slice(i, i + 2), 16));
  const lumCible = 0.299 * cible[0] + 0.587 * cible[1] + 0.114 * cible[2];
  const facteurs = cible.map(c => Math.max(
    (1 - force) + eclairage * (force * lumCible + c - lumCible) / moyenne, 0));
  const maxi = Math.min(Math.max(...facteurs, 1), 2);

  preparer(peinture, {x, y, largeur, hauteur});
  peinture.drawImage(gris.canvas, x, y);
  peinture.globalCompositeOperation = 'lighter';         // addition : éclaircit si facteur > 1
  peinture.globalAlpha = maxi - 1;
  peinture.drawImage(gris.canvas, x, y);
  peinture.globalAlpha = 1;
  peinture.globalCompositeOperation = 'multiply';        // multiplie par la couleur
  peinture.fillStyle = `rgb(${facteurs.map(f => Math.min(255 * f / maxi, 255)).join(',')})`;
  peinture.fillRect(x, y, largeur, hauteur);
  peinture.globalCompositeOperation = 'destination-in';  // garde seulement la zone
  peinture.drawImage(pochoir.canvas, x, y);
}

function maquiller(points) {
  const marge = 0.1 * tailleVisage(points);
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const x = Math.max(Math.floor(Math.min(...xs) - marge), 0);
  const y = Math.max(Math.floor(Math.min(...ys) - marge), 0);
  const largeur = Math.min(Math.ceil(Math.max(...xs) + marge), toile.width) - x;
  const hauteur = Math.min(Math.ceil(Math.max(...ys) + marge), toile.height) - y;
  if (largeur < 1 || hauteur < 1) return;        // visage sorti de l'image
  const cadre = {x, y, largeur, hauteur};
  const {look, force, montrer} = window.reglages || {look: 'Super-héros', force: 1};

  const {visibles, surface} = analyserPose(points);
  preparer(peau, cadre);
  peau.fill(surface);
  preparer(gris, cadre);
  gris.drawImage(video, 0, 0);
  gris.globalCompositeOperation = 'saturation';  // retire la couleur, garde la luminosité
  gris.fillRect(x, y, largeur, hauteur);

  // Luminosité lue sur une copie de 32 × 32 pixels : c'est bien plus rapide
  mini.drawImage(gris.canvas, 0, 0, 32, 32);
  const petits = mini.getImageData(0, 0, 32, 32).data;
  const lire = (px, py) => {
    const colonne = Math.min(Math.max(Math.floor(32 * (px - x) / largeur), 0), 31);
    const ligne = Math.min(Math.max(Math.floor(32 * (py - y) / hauteur), 0), 31);
    return petits[4 * (32 * ligne + colonne)];
  };
  const moyenner = sommets =>
    Math.max(sommets.reduce((somme, s) => somme + lire(...s), 0) / Math.max(sommets.length, 1), 1);
  const lumVisage = moyenner(points.filter((_, i) => visibles.has(i)));
  const eclairage = Math.min(0.35 + 0.65 * lumVisage / 150, 1);

  for (const [zone, [couleur, intensite]] of Object.entries(LOOKS[look])) {
    const sommets = creerMasque(FORMES[zone], points, visibles, cadre);
    if (!sommets.length) continue;               // zone cachée
    // Un voile sombre sous le dessin ne doit pas fausser la moyenne de la zone
    const moyenne = Math.max(moyenner(sommets), 0.75 * lumVisage);
    peindre(couleur, moyenne, eclairage, FORCE_LUMINOSITE[zone] ?? 1, cadre);
    dessin.globalAlpha = intensite * force;
    dessin.drawImage(peinture.canvas, x, y);
  }
  dessin.globalAlpha = 1;

  if (montrer) {                                 // points suivis
    dessin.fillStyle = '#00ff00';
    for (const [px, py] of points) dessin.fillRect(px - 1, py - 1, 2, 2);
  }
}

// Boucle : une exécution par image de la caméra
function boucle() {
  if (!actif) return;
  requestAnimationFrame(boucle);
  if (video.currentTime === derniereImage) return;  // pas de nouvelle image
  derniereImage = video.currentTime;

  toile.width = video.videoWidth;
  toile.height = video.videoHeight;
  dessin.drawImage(video, 0, 0);
  const temps = performance.now();
  const visage = detecteur.detectForVideo(video, temps).faceLandmarks[0];
  if (visage) maquiller(filtrer(visage.map(p => [p.x * toile.width, p.y * toile.height]), temps));
  else filtre = null;                            // visage perdu : on oublie sa position

  if (!debutMesure) { debutMesure = performance.now(); return; }  // 1re image : mise en route
  images++;
  if (temps - debutMesure > 1000) {              // affichage mis à jour chaque seconde
    const fps = Math.round(1000 * images / (temps - debutMesure));
    const calcul = Math.round(performance.now() - temps);
    infos.textContent = visage ? `${fps} images/seconde · ${calcul} ms par image · ${processeur}`
                               : 'Placez votre visage devant la caméra.';
    images = 0;
    debutMesure = temps;
  }
}

function arreter() {
  actif = false;
  filtre = null;
  if (video.srcObject) video.srcObject.getTracks().forEach(piste => piste.stop());
  bouton.textContent = 'Démarrer la caméra';
}

bouton.onclick = async () => {
  if (actif) return arreter();
  bouton.disabled = true;
  try {
    infos.textContent = 'Préparation de la caméra...';
    video.srcObject = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
    await video.play();
    if (!detecteur) infos.textContent = 'Chargement de MediaPipe (une seule fois, environ 7 Mo)...';
    await charger();
    actif = true;
    images = 0;
    debutMesure = 0;
    bouton.textContent = 'Arrêter la caméra';
    boucle();
  } catch (erreur) {
    console.error(erreur);
    arreter();
    infos.textContent = erreur.name === 'NotAllowedError'
      ? 'Caméra refusée. Autorisez-la dans votre navigateur, puis réessayez.'
      : 'La caméra ou MediaPipe est indisponible. Vérifiez votre connexion, puis réessayez.';
  }
  bouton.disabled = false;
};
"""


def decrire(ancrage):
    """Écrit un dessin sous une forme lisible par JavaScript."""
    numeros, poids = ancrage
    dessin = modele(ancrage)
    return {"numeros": numeros.tolist(), "poids": poids.round(4).tolist(),
            "aire": aire(dessin), "longueur": longueur(dessin)}


# Python transmet ses réglages à la page : les looks ne sont écrits qu'une seule fois
FORMES_JS = {zone: {cle: [decrire(a) for a in valeur] if isinstance(valeur, list) else valeur
                    for cle, valeur in forme.items()} for zone, forme in FORMES.items()}
DONNEES = {"FORMES": FORMES_JS, "LOOKS": LOOKS, "FORCE_LUMINOSITE": FORCE_LUMINOSITE,
           "TRIANGLES": TRIANGLES.tolist(), "MODELE": URL_MODELE}
JS_CAMERA = JS_CAMERA.replace("DONNEES", json.dumps(DONNEES))

with gr.Blocks(title="Virtual Makeup Assistant") as application:
    gr.Markdown("# Quel look voulez-vous essayer ?\n"
                "Choisissez un style, puis ajoutez une photo, une vidéo ou activez la caméra.",
                elem_classes="titre")

    look = gr.Textbox("Super-héros", visible=False)  # look choisi, propre à chaque visiteur
    galerie = gr.Gallery(VIGNETTES, columns=6, height="auto", selected_index=0,
                         allow_preview=False, interactive=False, show_label=False,
                         buttons=[], elem_id="galerie")
    galerie.select(choisir_look, None, look)
    with gr.Row(elem_classes=["paire", "reglages"]):
        force = gr.Slider(0, 1, value=1, step=0.05, label="Intensité", scale=2)
        montrer_points = gr.Checkbox(label="Afficher les points suivis", scale=1)

    with gr.Tab("Photo"):
        with gr.Row(elem_classes="paire"):
            image_entree = gr.Image(label="Votre photo", sources=["upload", "webcam"], height=420)
            image_sortie = gr.ImageSlider(label="Avant / Après", height=420,
                                         slider_position=5, format="jpeg",
                                         interactive=False)
        conseil = gr.Markdown(elem_classes="conseil")
        cnn_photo = gr.Checkbox(value=True, label="Protéger cheveux, voile et lunettes (CNN)")
        # Le résultat se met à jour tout seul à chaque changement
        gr.on([image_entree.change, look.change, force.release, cnn_photo.change,
               montrer_points.change], traiter_image,
              [image_entree, look, force, cnn_photo, montrer_points], [image_sortie, conseil])

    with gr.Tab("Vidéo"):
        with gr.Row(elem_classes="paire"):
            video_entree = gr.Video(label="Votre vidéo", height=420)
            video_sortie = gr.Video(label="Résultat", height=420, interactive=False)
        # Sans GPU, le CNN est lent sur une vidéo : il est alors décoché au départ
        cnn_video = gr.Checkbox(value=GPU, label="Protéger cheveux, voile et lunettes (CNN)")
        bouton_video = gr.Button("Maquiller la vidéo", variant="primary")
        mesures = gr.Markdown(elem_classes="conseil")
        bouton_video.click(traiter_video, [video_entree, look, force, cnn_video, montrer_points],
                           [video_sortie, mesures])

    # render_children : la caméra se prépare dès l'ouverture de la page
    with gr.Tab("Caméra en direct", render_children=True):
        gr.HTML(HTML_CAMERA, js_on_load=JS_CAMERA)
        # Transmet les réglages à la page, sans passer par Python
        gr.on([look.change, force.change, montrer_points.change], None,
              [look, force, montrer_points], None,
              js="(look, force, montrer) => { window.reglages = {look, force, montrer}; }")

if __name__ == "__main__":
    application.launch(theme=THEME, css=CSS, inbrowser=True)  # ouvre le navigateur
