"""Interface Gradio. Lancer : python app.py"""
import time

import cv2
import gradio as gr
import numpy as np
from fastapi import Request, Response

from detection import detecter_points, detecteur_image
from maquillage import LOOKS, conseiller_teinte, maquiller, zoom_visage
from segmentation import proteger_cheveux, segmenter
from suivi import SuiviVisage, maquiller_video


def preparer_look(nom, force):
    """Multiplie l'intensité de chaque zone par la force choisie."""
    return {zone: (couleur, intensite * force)
            for zone, (couleur, intensite) in LOOKS[nom].items()}


def choisir_look(evenement: gr.SelectData):
    """Renvoie le nom du look correspondant à la vignette cliquée."""
    return list(LOOKS)[evenement.index]


def traiter_image(image, nom, force, proteger):
    """Onglet Photo : renvoie (avant, après) et un conseil de teinte."""
    if image is None:  # pas encore de photo
        return None, ""
    points = detecter_points(image, detecteur_image)
    if points is None:
        gr.Warning("Aucun visage trouvé. Essayez une photo de face, bien éclairée.")
        return (image, image), ""

    resultat = maquiller(image, points, preparer_look(nom, force))
    if proteger:
        resultat = proteger_cheveux(image, resultat, segmenter(image, points), points)
    return (image, resultat), conseiller_teinte(image, points)


def traiter_video(chemin, nom, force):
    """Onglet Vidéo : renvoie la vidéo maquillée et les mesures du suivi."""
    if chemin is None:
        raise gr.Error("Ajoutez d'abord une vidéo.")
    sortie, stats = maquiller_video(chemin, preparer_look(nom, force))
    return sortie, (f"{stats['images']} images · visage suivi dans {stats['visages (%)']:.0f} % "
                    f"des images · {stats['images/seconde']:.0f} images/seconde")

SUIVIS = {}  # un suivi par visiteur, pour ne pas mélanger deux visages


def maquiller_direct(octets, visiteur, nom, force):
    """Caméra : reçoit une image JPEG, renvoie l'image maquillée en JPEG."""
    image = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if visiteur not in SUIVIS:
        if len(SUIVIS) >= 20:  # on libère la mémoire des anciens visiteurs
            SUIVIS.clear()
        SUIVIS[visiteur] = SuiviVisage()

    points = SUIVIS[visiteur].suivre(image, int(time.time() * 1000))
    if points is not None:
        image = maquiller(image, points, preparer_look(nom, force))

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def brancher_camera(serveur):
    """Ajoute l'adresse /direct, appelée par la page pour chaque image de la caméra."""
    @serveur.post("/direct")
    async def direct(requete: Request):
        p = requete.query_params
        resultat = maquiller_direct(await requete.body(), p["visiteur"], p["look"],
                                    float(p["force"]))
        return Response(resultat, media_type="image/jpeg")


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
.direct {text-align: center;}
.direct video {position: absolute; width: 1px; height: 1px; opacity: 0;}
.direct canvas {display: block; margin: auto; width: 100%; max-width: 640px; border-radius: 16px; background: #1c1917;
    transform: scaleX(-1);}
.direct button {display: block; margin: 16px auto 8px; padding: 12px 28px; border-radius: 999px;
    background: #f43f5e; color: white; font-weight: 600; cursor: pointer;}
.direct p {opacity: 0.7;}
footer {display: none !important;}
@media (max-width: 640px) {
    #galerie .grid-container {grid-template-columns: repeat(3, 1fr) !important;}
    .titre h1 {font-size: 1.5rem;}
    .paire {flex-direction: column;}
}
"""


def creer_vignette(nom):
    """Montre un look sur l'image de test, sans peindre les cheveux."""
    image = maquiller(image_test, points_test, LOOKS[nom])
    image = proteger_cheveux(image_test, image, classes_test, points_test)
    return zoom_visage(image, points_test, marge=10), nom


VIGNETTES = [creer_vignette(nom) for nom in LOOKS]

# La page web a besoin d'un peu de JavaScript : Python ne peut pas lire la caméra du visiteur
HTML_CAMERA = """
<div class="direct">
  <video autoplay muted playsinline></video>
  <canvas width="640" height="480"></canvas>
  <button>Démarrer la caméra</button>
  <p>Votre image est traitée en direct et n'est pas enregistrée.</p>
</div>
"""

JS_CAMERA = """
const video = element.querySelector('video');     // image brute, invisible
const toile = element.querySelector('canvas');    // image maquillée, visible
const bouton = element.querySelector('button');
const infos = element.querySelector('p');
const petite = document.createElement('canvas');  // image réduite envoyée au serveur
const visiteur = Math.random().toString(36).slice(2);
let minuteur = null, numero = 0, affiche = 0, enCours = 0, recues = 0, debutMesure = 0;

async function envoyerImage() {
  if (enCours >= 3 || !video.videoWidth) return;  // 3 images en route au maximum
  const n = ++numero;
  const depart = performance.now();
  enCours++;
  try {
    petite.width = 400;
    petite.height = Math.round(400 * video.videoHeight / video.videoWidth);
    petite.getContext('2d').drawImage(video, 0, 0, petite.width, petite.height);
    const photo = await new Promise(ok => petite.toBlob(ok, 'image/jpeg', 0.6));

    const r = window.reglages || {look: 'Soirée', force: 1};
    const adresse = `direct?visiteur=${visiteur}&look=${encodeURIComponent(r.look)}&force=${r.force}`;
    const reponse = await fetch(adresse, {method: 'POST', body: photo});
    const image = await createImageBitmap(await reponse.blob());

    if (minuteur && n > affiche) {  // on ignore une image arrivée en retard
      affiche = n;
      recues++;
      toile.width = image.width;
      toile.height = image.height;
      toile.getContext('2d').drawImage(image, 0, 0);
      const fps = 1000 * recues / (performance.now() - debutMesure);
      infos.textContent = `${fps.toFixed(0)} images/seconde · délai ${(performance.now() - depart).toFixed(0)} ms`;
      if (recues >= 30) { recues = 0; debutMesure = performance.now(); }
    }
  } catch (erreur) {
    infos.textContent = 'Connexion interrompue, nouvel essai...';
  } finally {
    enCours--;
  }
}

bouton.onclick = async () => {
  if (minuteur) {  // arrêter
    clearInterval(minuteur);
    minuteur = null;
    video.srcObject.getTracks().forEach(piste => piste.stop());
    bouton.textContent = 'Démarrer la caméra';
    return;
  }
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}});
  } catch (erreur) {
    infos.textContent = 'Caméra refusée. Autorisez-la dans votre navigateur, puis réessayez.';
    return;
  }
  await video.play();
  bouton.textContent = 'Arrêter la caméra';
  recues = 0;
  debutMesure = performance.now();
  minuteur = setInterval(envoyerImage, 40);  // au plus 25 images par seconde
};
"""

with gr.Blocks(title="Virtual Makeup Assistant") as application:
    gr.Markdown("# Quel look voulez-vous essayer ?\n"
                "Choisissez un style, puis ajoutez une photo, une vidéo ou activez la caméra.",
                elem_classes="titre")

    look = gr.Textbox("Soirée", visible=False)  # look choisi, propre à chaque visiteur
    galerie = gr.Gallery(VIGNETTES, columns=6, height="auto", selected_index=1,
                         allow_preview=False, interactive=False, show_label=False,
                         buttons=[], elem_id="galerie")
    galerie.select(choisir_look, None, look)
    force = gr.Slider(0, 1, value=1, step=0.05, label="Intensité")

    with gr.Tab("Photo"):
        with gr.Row(elem_classes="paire"):
            image_entree = gr.Image(label="Votre photo", sources=["upload", "webcam"], height=420)
            image_sortie = gr.ImageSlider(label="Avant / Après", height=420,
                                         slider_position=5, format="jpeg",
                                         interactive=False)
        conseil = gr.Markdown(elem_classes="conseil")
        proteger = gr.Checkbox(value=True, label="Protéger les cheveux (CNN)")
        # Le résultat se met à jour tout seul à chaque changement
        gr.on([image_entree.change, look.change, force.release, proteger.change], traiter_image,
              [image_entree, look, force, proteger], [image_sortie, conseil])

    with gr.Tab("Vidéo"):
        with gr.Row(elem_classes="paire"):
            video_entree = gr.Video(label="Votre vidéo", height=420)
            video_sortie = gr.Video(label="Résultat", height=420, interactive=False)
        bouton_video = gr.Button("Maquiller la vidéo", variant="primary")
        mesures = gr.Markdown(elem_classes="conseil")
        bouton_video.click(traiter_video, [video_entree, look, force], [video_sortie, mesures])

    with gr.Tab("Caméra en direct"):
        gr.HTML(HTML_CAMERA, js_on_load=JS_CAMERA)
        # Transmet le look et l'intensité à la page, sans passer par Python
        gr.on([look.change, force.change], None, [look, force], None,
              js="(look, force) => { window.reglages = {look, force}; }")

if __name__ == "__main__":
    serveur, _, _ = application.launch(theme=THEME, css=CSS, prevent_thread_lock=True)
    brancher_camera(serveur)
    application.block_thread()
