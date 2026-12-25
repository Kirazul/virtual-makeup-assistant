"""Interface Gradio. Lancer : python app.py"""
import time

import cv2
import gradio as gr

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


def traiter_camera(image, nom, force, suivi):
    """Onglet Caméra : traite une image du direct. « suivi » est gardé en mémoire."""
    if image is None:
        return None, suivi
    if suivi is None:  # première image de cette personne
        suivi = SuiviVisage()
    points = suivi.suivre(image, int(time.time() * 1000))
    if points is not None:
        image = maquiller(image, points, preparer_look(nom, force))
    return image, suivi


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
footer {display: none !important;}
@media (max-width: 640px) {
    #galerie .grid-container {grid-template-columns: repeat(3, 1fr) !important;}
    .titre h1 {font-size: 1.5rem;}
    .paire {flex-direction: column;}
}
"""


# Petites images de caméra : le direct reste fluide même avec une connexion lente
CAMERA = gr.WebcamOptions(mirror=True, constraints={"video": {"width": 480, "height": 360}})


def creer_vignette(nom):
    """Montre un look sur l'image de test, sans peindre les cheveux."""
    image = maquiller(image_test, points_test, LOOKS[nom])
    image = proteger_cheveux(image_test, image, classes_test, points_test)
    return zoom_visage(image, points_test, marge=10), nom


VIGNETTES = [creer_vignette(nom) for nom in LOOKS]

with gr.Blocks(title="Virtual Makeup Assistant") as application:
    gr.Markdown("# Quel look voulez-vous essayer ?\n"
                "Choisissez un style, puis ajoutez une photo, une vidéo ou activez la caméra.",
                elem_classes="titre")

    look = gr.State("Soirée")  # look choisi, propre à chaque visiteur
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
        memoire = gr.State(None)  # un suivi différent pour chaque visiteur
        with gr.Row(elem_classes="paire"):
            camera = gr.Image(label="Caméra", sources=["webcam"], streaming=True, height=420,
                              webcam_options=CAMERA)
            direct = gr.Image(label="Résultat en direct", height=420, format="jpeg",
                              interactive=False)
        camera.stream(traiter_camera, [camera, look, force, memoire], [direct, memoire],
                      stream_every=0.04, show_progress="hidden")

if __name__ == "__main__":
    application.launch(theme=THEME, css=CSS)
