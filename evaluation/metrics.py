import re
import unicodedata


def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKC", texte).casefold()
    return re.sub(r"\s+", " ", texte).strip()


def exact_match(reference: str, reponse: str) -> int:
    """Regarde les informations clés, Correspondance exacte du texte normalisé : 0 ou 1."""
    return int(normaliser(reference) == normaliser(reponse))


def similarite_cosinus(vecteur_a, vecteur_b) -> float:
    """Regarde le sens proche entre les mots , ne garatntit la similarité factuelle."""
    import numpy as np
    a = np.asarray(vecteur_a, dtype=float)
    b = np.asarray(vecteur_b, dtype=float)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0:
        return 0.0
    return float(np.dot(a, b) / den)


def verifier_attendus(test: dict, reponse: dict) -> dict:
    """Contrôles déterministes métier sur le JSON de l’API (non assimilés à EM)."""
    sources = reponse.get("sources") or []
    if test["type"] == "hors_sujet":
        return {"sources_vides": int(len(sources) == 0), "faits_source": None}
    attendus = test["attendus"]
    def eq(a, b):
        return normaliser(str(a or "")) == normaliser(str(b or ""))
    def source_conforme(src):
        return (eq(src.get("titre"), attendus["titre"])
                and eq(src.get("lieu"), attendus["lieu"])
                and eq(src.get("date_fin"), attendus["date_fin"])
                and eq(src.get("url"), attendus["url"]))
    return {"sources_vides": None, "faits_source": int(any(source_conforme(s) for s in sources))}
