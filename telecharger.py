"""Télécharge les caractéristiques RGB + flux optique de UCF-Crime (environ 437 Mo) dans data/ucf."""
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

archive = hf_hub_download("nmcnamee24/ucf-crime-rgb-flow-features", "ucf-crime-rgb-flow.zip", repo_type="dataset")
cible = Path("data/ucf")
cible.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(cible)
racine = next(cible.rglob("train_anomaly.txt")).parent
print("Données prêtes. Lancer :  python experiences.py --data", racine)
