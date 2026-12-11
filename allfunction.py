import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

TAILLE = 28  # taille d'entrée (images 28x28)


  
# Étape 0 : un seul carré
  
def dessin(image, x_start, x_stop, y_start, y_stop):
    """Trace le carré [x_start:x_stop] x [y_start:y_stop] sur l'image et affiche le recadrage."""
    image_cropped = image[y_start:y_stop, x_start:x_stop]  # lignes = y / colonnes = x

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image, cmap="gray")
    axes[0].add_patch(Rectangle((x_start - 0.5, y_start - 0.5),
                                x_stop - x_start, y_stop - y_start,
                                fill=False, edgecolor="red", linewidth=2))
    axes[0].set_title("Image originale")
    axes[1].imshow(image_cropped, cmap="gray")
    axes[1].set_title("Image recadrée {}x{}".format(*image_cropped.shape[:2]))
    return image, image_cropped


  
# Étape 1 : balayage par fenêtre glissante
  
def balayage_carre(image, taille=TAILLE, pas=4):
    
    h, w = image.shape[:2]
    return [(x, y)
            for y in range(0, h - taille + 1, pas)
            for x in range(0, w - taille + 1, pas)]


def dessiner_carres(image, positions, taille=TAILLE, ax=None, alpha=0.8, couleur=None, titre=None):
    """Trace les carrés donnés par `positions` (une couleur par carré pour les différencier si couleur=None)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(image, cmap="gray")
    n = max(len(positions), 1)
    for i, (x, y) in enumerate(positions):
        c = couleur if couleur is not None else plt.cm.hsv(i / n)
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), taille, taille,
                               fill=False, edgecolor=c, linewidth=1, alpha=alpha))
    ax.set_title(titre if titre is not None else "{} fenêtres".format(len(positions)))
    return ax


def afficher_fenetres(fenetres, titres=None, n_col=8, taille_case=1.6):
    """Affiche une grille de fenêtres (N, 28, 28) ou (N, 28, 28, 1)."""
    n = len(fenetres)
    if n == 0:
        print("Aucune fenêtre à afficher")
        return
    n_lig = int(np.ceil(n / n_col))
    fig, axes = plt.subplots(n_lig, n_col, figsize=(n_col * taille_case, n_lig * taille_case),
                             squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(np.squeeze(fenetres[i]), cmap="gray", vmin=0, vmax=1)
            if titres is not None:
                ax.set_title(titres[i], fontsize=8)
    plt.tight_layout()


  
# Étape 2 : prétraitement pour ressembler à MNIST
  
def pretraitement(image, facteur=1.0, inverser=False, p_bas=50, p_haut=99.5, flou=True):
    """Prétraitement pour ressembler à MNIST : gris, redimensionnement, inversion, normalisation."""
    gris = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    gris = gris.astype(np.float32)
    if facteur != 1.0:
        interp = cv2.INTER_AREA if facteur < 1 else cv2.INTER_CUBIC
        gris = cv2.resize(gris, None, fx=facteur, fy=facteur, interpolation=interp)
    if flou:
        gris = cv2.GaussianBlur(gris, (3, 3), 0)
    if inverser:
        gris = 255.0 - gris
    bas, haut = np.percentile(gris, [p_bas, p_haut])
    gris = np.clip((gris - bas) / (haut - bas + 1e-8), 0.0, 1.0)
    return gris.astype(np.float32)

# Étape 5 : prédiction LeNet-5
  
def predire(model_def, params, fenetres):
    """Renvoie les probabilités softmax (N, 10) pour chaque fenêtre."""
    import jax
    import jax.numpy as jnp
    logits = model_def.apply({"params": params}, jnp.asarray(fenetres))
    return np.asarray(jax.nn.softmax(logits, axis=-1))


  
# Étape 6 : le piège des fenêtres à cheval sur deux chiffres
  
def centre_de_masse(fenetre):
    """(cx, cy) du centre de masse de l'intensité d'une fenêtre (28, 28[, 1])."""
    f = np.squeeze(fenetre)
    total = f.sum()
    if total <= 1e-8:
        return np.nan, np.nan
    ys, xs = np.indices(f.shape)
    return (xs * f).sum() / total, (ys * f).sum() / total


# Étape A : isoler les traits fins et clairs (chiffres + barre)
def masque_traits(image, k=9):
    """
    Top-hat blanc : image - ouverture(image). L'ouverture avec un carré k x k
    efface les objets clairs plus fins que k (les traits des chiffres, ~3 px)
    mais garde les grandes zones claires (contacts métalliques).
    La différence ne garde donc QUE les traits fins -> puis seuil d'Otsu.
    Renvoie (tophat uint8, masque binaire 0/1).
    """
    gris = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if gris.dtype != np.uint8:
        gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    tophat = cv2.morphologyEx(gris, cv2.MORPH_TOPHAT, noyau)
    _, binaire = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return tophat, (binaire > 0).astype(np.uint8)


# Étape B : score de chaque carré de 28 px
def score_fenetres(masque, positions, taille=TAILLE):
    """Proportion de pixels 'trait' dans chaque carré (0 = vide)."""
    return np.array([masque[y:y + taille, x:x + taille].mean() for (x, y) in positions],
                    dtype=np.float32)


# Étape C : rassemblage des carrés
def rassembler_carres(forme, positions, garde, taille=TAILLE):
    """
    Union des carrés retenus -> masque. Les carrés qui se recouvrent forment
    des régions connexes ; on garde la plus grande = zone du marquage.
    """
    union = np.zeros(forme[:2], np.uint8)
    for (x, y), g in zip(positions, garde):
        if g:
            union[y:y + taille, x:x + taille] = 1
    n, lab, stats, _ = cv2.connectedComponentsWithStats(union)
    if n <= 1:
        return union
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (lab == i).astype(np.uint8)


# Étape D : séparer la barre de soulignement des chiffres
def separer_barre(traits, longueur=15):
    """
    Ouverture avec un segment horizontal de `longueur` px : seule la barre
    (longue et plate) survit. Renvoie (barre, traits sans la barre).
    """
    seg = cv2.getStructuringElement(cv2.MORPH_RECT, (longueur, 1))
    barre = cv2.morphologyEx(traits, cv2.MORPH_OPEN, seg)
    barre = cv2.dilate(barre, np.ones((3, 1), np.uint8))
    return barre, traits & (1 - barre)


# Étape E : une boîte par chiffre
def boites_chiffres(traits, aire_min=10, ecart_max=4, tol_h=0.35, tol_y=0.3):
    """
    1) composantes connexes ; 2) on recolle les morceaux d'un même chiffre
    (un 0 ou un 5 peut être coupé en deux) : chevauchement en x + petit écart
    vertical ; 3) on garde les boîtes de la taille d'un chiffre (hauteur proche
    de la médiane, pas plus larges que hautes, alignées sur la même ligne).
    Renvoie une liste de boîtes [x0, y0, x1, y1] triées de gauche à droite.
    """
    n, _, st, _ = cv2.connectedComponentsWithStats(traits, connectivity=8)
    boites = [[st[i, 0], st[i, 1], st[i, 0] + st[i, 2], st[i, 1] + st[i, 3]]
              for i in range(1, n) if st[i, 4] >= aire_min]

    fusion = True
    while fusion:
        fusion = False
        for i in range(len(boites)):
            for j in range(i + 1, len(boites)):
                a, b = boites[i], boites[j]
                recouv_x = min(a[2], b[2]) - max(a[0], b[0])
                ecart_y = max(a[1], b[1]) - min(a[3], b[3])
                if recouv_x >= 0.5 * min(a[2] - a[0], b[2] - b[0]) and ecart_y <= ecart_max:
                    boites[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boites[j]
                    fusion = True
                    break
            if fusion:
                break
    if not boites:
        return []

    h = np.array([b[3] - b[1] for b in boites], dtype=float)
    h_ref = np.median(h[h >= 8]) if (h >= 8).any() else h.max()
    boites = [b for b in boites
              if abs((b[3] - b[1]) - h_ref) <= tol_h * h_ref and (b[2] - b[0]) <= 1.2 * (b[3] - b[1])]
    if boites:
        cy = np.array([(b[1] + b[3]) / 2 for b in boites])
        boites = [b for b, c in zip(boites, cy) if abs(c - np.median(cy)) <= tol_y * h_ref]
    return sorted(boites, key=lambda b: b[0])


def est_renverse(barre, boites):
    """La barre est SOUS les chiffres quand le composant est à l'endroit."""
    if not barre.any() or not boites:
        return False
    y_barre = np.nonzero(barre)[0].mean()
    y_chiffres = np.mean([(b[1] + b[3]) / 2 for b in boites])
    return y_barre < y_chiffres


# Étape F : mise au format MNIST
def format_mnist(crop, cote=20, taille=TAILLE):
    """
    Exactement la normalisation de MNIST : le chiffre est redimensionné pour
    que son plus grand côté fasse 20 px (en gardant les proportions), posé
    dans un carré noir 28x28, puis recentré sur son centre de masse.
    """
    h, w = crop.shape
    f = cote / max(h, w)
    nh, nw = max(1, round(h * f)), max(1, round(w * f))
    petit = cv2.resize(crop.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((taille, taille), np.float32)
    y0, x0 = (taille - nh) // 2, (taille - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = petit
    cx, cy = centre_de_masse(out)
    M = np.float32([[1, 0, (taille - 1) / 2 - cx], [0, 1, (taille - 1) / 2 - cy]])
    return np.clip(cv2.warpAffine(out, M, (taille, taille)), 0, 1)


# Tout le pipeline V2 en une fonction (pour la boucle sur toutes les images)
def lire_resistance(image, model_def, params, taille=TAILLE, pas=4, seuil_rel=0.7):
    """Renvoie un dict avec toutes les étapes intermédiaires et le nombre lu."""
    _, masque = masque_traits(image)
    positions = balayage_carre(masque, taille, pas)
    scores = score_fenetres(masque, positions, taille)
    garde = scores >= seuil_rel * scores.max()
    zone = rassembler_carres(masque.shape, positions, garde, taille)
    barre, chiffres = separer_barre(masque & zone)
    boites = boites_chiffres(chiffres)
    renverse = est_renverse(barre, boites)
    vignettes = [format_mnist(chiffres[y0:y1, x0:x1]) for (x0, y0, x1, y1) in boites]
    if renverse:  # tourner le composant de 180° = inverser l'ordre + tourner chaque chiffre
        vignettes = [np.rot90(v, 2) for v in vignettes[::-1]]
    if vignettes:
        probas = predire(model_def, params, np.stack(vignettes)[..., None])
        nombre = "".join(str(c) for c in probas.argmax(1))
    else:
        probas, nombre = np.zeros((0, 10)), ""
    return {"masque": masque, "positions": positions, "garde": garde, "zone": zone,
            "barre": barre, "chiffres": chiffres, "boites": boites, "renverse": renverse,
            "vignettes": vignettes, "probas": probas, "nombre": nombre}


def dessiner_boites(image, boites, etiquettes=None, ax=None, titre=None):
    """Trace les boîtes des chiffres (et éventuellement le chiffre prédit)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(image, cmap="gray")
    for k, (x0, y0, x1, y1) in enumerate(boites):
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                               fill=False, edgecolor="lime", linewidth=1.5))
        if etiquettes is not None:
            ax.text(x0, y0 - 1, str(etiquettes[k]), color="yellow", fontsize=10, va="bottom")
    ax.set_title(titre if titre is not None else "{} chiffres".format(len(boites)))
    return ax


def dessiner_detections(gris, detections, taille=TAILLE, ax=None, titre=None):
    """Trace les fenêtres retenues avec le chiffre prédit et sa probabilité."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 8))
    ax.imshow(gris, cmap="gray")
    for d in detections:
        ax.add_patch(Rectangle((d["x"] - 0.5, d["y"] - 0.5), taille, taille,
                               fill=False, edgecolor="lime", linewidth=1.5))
        ax.text(d["x"], d["y"] - 1, "{} ({:.2f})".format(d["chiffre"], d["proba"]),
                color="yellow", fontsize=8, va="bottom")
    ax.set_title(titre if titre is not None else "{} détections".format(len(detections)))
    return ax
