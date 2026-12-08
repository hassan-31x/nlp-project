"""Reference-free candidate selection using cached pairwise BERTScore F1."""

from statistics import mean


def agreement_scores(pairwise_f1: list[list[float]]) -> list[float]:
    """Average the similarity of each candidate to all other candidates."""
    count = len(pairwise_f1)
    if count < 2 or any(len(row) != count for row in pairwise_f1):
        raise ValueError("Provide a square similarity matrix for at least two candidates.")
    return [
        mean(score for other, score in enumerate(row) if other != candidate)
        for candidate, row in enumerate(pairwise_f1)
    ]


def select_candidate(pairwise_f1: list[list[float]]) -> tuple[int, list[float]]:
    """Return the best candidate index and all utilities. Ties keep input order."""
    utilities = agreement_scores(pairwise_f1)
    return max(range(len(utilities)), key=utilities.__getitem__), utilities
