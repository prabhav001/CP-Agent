"""Find training problems that overlap the held-out set (same title or near-identical text)."""

import re

from datasketch import MinHash, MinHashLSH

NUM_PERM = 128
THRESHOLD = 0.5  # estimated Jaccard similarity of word 5-grams
SHINGLE = 5


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normal_title(title: str) -> str:
    """'76_B. Mice' and '1234 B. Mice' both become 'mice'."""
    title = re.sub(r"^\s*[0-9_]+[ _]?[A-Z][0-9]?\.\s*", "", title)
    return " ".join(_words(title))


def signature(text: str) -> MinHash:
    words = _words(text)
    shingles = {" ".join(words[i:i + SHINGLE]) for i in range(max(1, len(words) - SHINGLE + 1))}
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch([s.encode() for s in shingles])
    return m


class HeldOutIndex:
    def __init__(self, problems: list[dict]):
        self.titles = {normal_title(p["title"]) for p in problems} - {""}
        self.lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
        for p in problems:
            self.lsh.insert(p["id"], signature(p["statement"]))

    def overlap(self, title: str, statement: str) -> str | None:
        """Why this problem is too close to the held-out set, or None."""
        if normal_title(title) in self.titles:
            return "same title"
        if self.lsh.query(signature(statement)):
            return "similar statement"
        return None
