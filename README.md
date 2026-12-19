# Pokédex 3.0

Sur ce Mac, double-clique sur **Pokédex.command** après installation. Tu peux aussi exécuter `.venv/bin/python pokedexsource.py` depuis la racine du projet.

## Installation avec Python 3.11

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python pokedexsource.py
```

Sous Windows, utilise `py -3.11` pour créer l’environnement et remplace `.venv/bin/python` par `.venv\Scripts\python.exe`.

## Tester le réseau

Choisis Pikachu, Lucario, Cosmog ou Élektek. La fenêtre affiche la préparation de l’image, le chargement ou l’entraînement du réseau, l’extraction des motifs et la comparaison des espèces. Chaque étape reste visible au moins 0,8 seconde. Le temps d’inférence indiqué mesure uniquement le calcul des couches.

Le réseau conserve les quatre classes du dossier `dataset`, dont Élektek. Les quatre fichiers de démonstration définis dans `recognition.py` sont exclus des 158 images d’apprentissage et des 38 images de validation. Les scores softmax expriment la confiance du réseau pour l’image choisie. La rubrique **Détails du réseau et de l’entraînement** indique séparément ses performances sur les deux ensembles.

## Entraînement et fichiers locaux

Sans modèle enregistré, le premier clic lance jusqu’à 20 époques d’entraînement. Le réseau s’arrête après quatre époques sans baisse de la perte de validation. Il réutilise ensuite le meilleur modèle enregistré dans `models/interface/pokemon.keras`. Les classes et les mesures sont dans `models/interface/metrics.json`, les journaux TensorBoard dans `logs/`.

Pour relancer l’entraînement, par exemple après avoir remplacé des images, ferme la fenêtre et renomme le dossier `models/interface` avant le prochain test.
