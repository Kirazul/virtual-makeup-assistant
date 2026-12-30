"""Téléchargement des modèles."""
import os
import shutil
import time
import urllib.request


def telecharger(url, fichier, essais=3):
    """Télécharge un fichier s'il n'est pas déjà présent.

    On écrit d'abord dans un fichier provisoire : un téléchargement interrompu
    ne laisse donc jamais un modèle incomplet."""
    if os.path.exists(fichier):
        return
    for essai in range(1, essais + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as reponse, \
                    open(fichier + ".partiel", "wb") as sortie:
                shutil.copyfileobj(reponse, sortie)
                if reponse.length:  # octets annoncés mais jamais reçus
                    raise OSError("fichier incomplet")
            os.replace(fichier + ".partiel", fichier)
            return
        except OSError as erreur:
            print(f"{fichier} : essai {essai} sur {essais} échoué ({erreur})")
            time.sleep(2)
    raise RuntimeError(f"Impossible de télécharger {fichier}. Vérifiez la connexion Internet.")
