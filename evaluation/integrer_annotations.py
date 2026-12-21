
from pathlib import Path
import pandas as pd

# Répertoire du projet d'évaluation
BASE = Path(__file__).resolve().parent

# Fichiers à utiliser
chemin_resultats = BASE / "results" / "evaluation_results.csv"
chemin_annotations = BASE / "annotations_manuelles.csv"

#les métriques calculées
resultats = pd.read_csv(chemin_resultats)

#annotations humaines
annotations = pd.read_csv(chemin_annotations)

# 3. Vérifier la présence des colonnes attendues
assert {"id", "verdict", "justification"}.issubset(
    annotations.columns
), "Colonnes manquantes dans les annotations"

assert resultats["id"].is_unique
assert annotations["id"].is_unique

# 4. Vérifier que les cinq tests sont annotés
assert set(resultats["id"]) == set(annotations["id"]), (
    "Les identifiants des tests et annotations diffèrent"
)

# 5. Retirer les anciennes colonnes d'annotation
resultats = resultats.drop(
    columns=["evaluation_manuelle", "justification_manuelle"],
    errors="ignore"
)

# 6. Associer les annotations aux métriques grâce à l'ID
resultats = resultats.merge(
    annotations.rename(
        columns={
            "verdict": "evaluation_manuelle",
            "justification": "justification_manuelle"
        }
    ),
    on="id",
    how="left",
    validate="one_to_one"
)

# 7. Sauvegarder les résultats enrichis
resultats.to_csv(
    chemin_resultats,
    index=False,
    encoding="utf-8-sig"
)

# 8. Afficher le bilan
print("\nÉvaluation complète :\n")

colonnes = [
    "id",
    "exact_match",
    "similarite_cosinus",
    "evaluation_manuelle"
]

print(resultats[colonnes].to_string(index=False))

print("\nRépartition des verdicts :")
print(resultats["evaluation_manuelle"].value_counts())

print("\nFichier mis à jour :", chemin_resultats)
