import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(BASE))
from metrics import exact_match, similarite_cosinus, verifier_attendus


def main():
    parser = argparse.ArgumentParser(description="Évaluer Pulls-Events sur 5 questions annotées")
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--dataset", type=Path, default=BASE / "test_dataset.json")
    parser.add_argument("--output", type=Path, default=BASE / "results" / "evaluation_results.csv")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    cle = os.getenv("RAG_API_KEY")
    if not cle:
        parser.error("RAG_API_KEY absent. Renseigner .env ou variable d'environnement.")
    tests = json.loads(args.dataset.read_text(encoding="utf-8"))["tests"]
    assert len(tests) == 5, "Le jeu doit contenir exactement 5 cas."
    print("Chargement du modèle d'embeddings multilingue pour la similarité...")
    from sentence_transformers import SentenceTransformer
    modele = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")

    rows=[]
    for test in tests:
        debut=time.perf_counter()
        r=requests.post(f"{args.url.rstrip('/')}/ask", json={"question":test["question"]},
                        headers={"X-API-Key":cle}, timeout=180)
        r.raise_for_status()
        sortie=r.json()
        if not isinstance(sortie.get("reponse"),str) or not isinstance(sortie.get("sources"),list):
            raise ValueError(f"Réponse API invalide pour {test['id']}")
        duree=round(time.perf_counter()-debut,3)
        reference=test["reference"]
        prediction=sortie["reponse"]
        # Même modèle pour la référence et pour la réponse évaluée.
        vecteurs=modele.encode([reference,prediction],convert_to_numpy=True)
        sim=similarite_cosinus(vecteurs[0],vecteurs[1])
        controles=verifier_attendus(test,sortie)
        rows.append({
          "id":test["id"],"type":test["type"],"question":test["question"],
          "reference":reference,"reponse":prediction,
          "exact_match":exact_match(reference,prediction),
          "similarite_cosinus":round(sim,6),
          "sources_vides":controles["sources_vides"],
          "faits_source":controles["faits_source"],
          "nombre_sources":len(sortie["sources"]),"duree_secondes":duree,
          "evaluation_manuelle":"A_COMPLETER", "execute_le_utc":datetime.now(timezone.utc).isoformat()
        })
        print(f"{test['id']} : EM={rows[-1]['exact_match']}, cosinus={sim:.3f}, sources={len(sortie['sources'])}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w",encoding="utf-8-sig",newline="") as fichier:
        writer=csv.DictWriter(fichier,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(f"\nRésultats sauvegardés : {args.output}")
    print(f"Exact Match moyen : {sum(x['exact_match'] for x in rows)/len(rows):.3f}")
    print(f"Similarité cosinus moyenne : {sum(x['similarite_cosinus'] for x in rows)/len(rows):.3f}")
    print("NOTE : les scores ne mesurent pas la fidélité factuelle.")


if __name__ == "__main__":
    main()
