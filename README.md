# Lecture du marquage de résistances CMS avec LeNet-5

Projet de traitement d'image : lire automatiquement le code écrit sur une résistance CMS à partir d'une photo, avec un réseau **LeNet-5** entraîné sur **MNIST**.

## Le problème

Sur les photos (~125 × 66 px), un chiffre fait ~20 px de haut mais seulement ~10 px de large, et les chiffres sont espacés de ~12 px. Une fenêtre glissante de 28 × 28 px (taille d'entrée de LeNet) contient donc **toujours 2 ou 3 chiffres** : classer chaque fenêtre directement donne n'importe quoi (ex. `88438334440428` au lieu de `335`). C'était le résultat de ma première vague de test, j'ai donc compris qu'il fallait mieux faire des fenêtres qui servent donc à **localiser** le marquage, puis je peux **découper chaque chiffre** et je le remets au format MNIST avant de le classer.

## Pipeline

| Étape | Méthode | Rôle |
|---|---|---|
| 0 | Rotation 90° | Mettre le texte à l'horizontale |
| A | Top-hat blanc (9 × 9) + seuil d'Otsu | Garder uniquement les traits fins et clairs (chiffres, barre), éliminer les contacts métalliques |
| B | Fenêtre glissante 28 px, pas de 4 px | Score de chaque fenêtre = proportion de pixels « trait » |
| C | Rassemblage des fenêtres | Union des fenêtres retenues et plus grande région connexe = zone du marquage |
| D | Ouverture par un segment horizontal | Isoler la barre de soulignement ; sa position (dessus/dessous) indique si le composant est à l'envers |
| E | Composantes connexes + fusion | Une boîte par chiffre (les morceaux d'un même chiffre sont recollés) ; profil de projection verticale pour visualiser la séparation |
| F | Normalisation MNIST | Plus grand côté → 20 px, centré par centre de masse dans un carré 28 × 28 |
| G | LeNet-5 | Classification de chaque vignette, lecture de gauche à droite |

## Structure

```
Projet_TI/
├── lenet_training.ipynb   # entraînement de LeNet-5 sur MNIST + démonstration étape par étape
├── allfunction.py         # fonctions du pipeline 
├── utils.py               # chargement des images
├── lenet5_params.pkl      # poids du modèle entraîné
└── lenet5_opt_state.pkl   # état de l'optimiseur
```

Les images du dataset (`smd_resistors/`) ne sont **pas** publiées dans ce dépôt.

## Résultats

- **Entraînement MNIST** : ~99 % de précision.
- **Découpage** : 3 chiffres correctement isolés sur 35 des 36 images testées, y compris les composants à l'envers.
- **Lecture** : les marquages `335`, `330`, `334`… sont lus correctement.

## Limites

- Le **5** de la police des résistances ne ressemble pas aux 5 manuscrits de MNIST : il est souvent confondu avec 8.  Pistes : réentraîner avec des exemples de cette police, ou signaler les chiffres dont la confiance est < 0,9.
- **Détection du 9** : Sur les photos, ce chiffre a souvent différents contrastes, ce qui empêche la bonne détection du chiffre exact.
