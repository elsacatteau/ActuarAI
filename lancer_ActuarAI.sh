#!/usr/bin/env bash
# Lance l'application ActuarAI (macOS / Linux) :  bash lancer_ActuarAI.sh
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
