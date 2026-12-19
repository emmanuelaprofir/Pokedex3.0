#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    echo "Installe d’abord l’environnement Python indiqué dans README.md."
    exit 1
fi
exec .venv/bin/python pokedexsource.py
