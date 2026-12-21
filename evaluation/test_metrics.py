"""Tests unitaires déterministes."""
from metrics import exact_match, similarite_cosinus, verifier_attendus


def test_exact_match_normalise():
    assert exact_match("Bonjour  Paris", "bonjour paris") == 1
    assert exact_match("Paris", "Lyon") == 0


def test_cosinus():
    assert abs(similarite_cosinus([1,0],[1,0]) - 1.0) < 1e-10
    assert abs(similarite_cosinus([1,0],[0,1])) < 1e-10


def test_hors_sujet_sources_vides():
    t={"type":"hors_sujet"}
    assert verifier_attendus(t,{"sources":[]})["sources_vides"]==1
    assert verifier_attendus(t,{"sources":[{"titre":"événement"}]})["sources_vides"]==0
