"""Method cards: Markdown body with a small YAML head, matched by conditions then text.

Cards carry direction and acceptance criteria only: no patches, no timings.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .conditions import match_conditions
from .io import atomic, inside, locked, read
from .model import KnowledgeError, fingerprint, domain as validate_domain

_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def _tokens(value: str) -> set[str]:
    return {token.lower() for token in _TOKEN.findall(str(value or ""))}


def _scalar(raw: str):
    raw = raw.strip()
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise KnowledgeError("method structured values require valid JSON") from exc
    if raw[0] == "[" and raw[-1] == "]":
        inner = raw[1:-1].strip()
        return [_scalar(part) for part in inner.split(",")] if inner else []
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]
    return raw


def _front_matter(text: str) -> tuple[dict, str] | None:
    source = text.replace("\r\n", "\n")
    if not source.startswith("---\n"):
        return None
    end = source.find("\n---\n", 4)
    if end < 0:
        return None
    head: dict = {}
    current = None
    for line in source[4:end].split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith(" "):
            if current is None:
                continue
            stripped = line.strip()
            if stripped.startswith("- "):
                head[current] = head.get(current) or []
                if isinstance(head[current], list):
                    head[current].append(_scalar(stripped[2:]))
                continue
            if ":" in stripped:
                head[current] = head.get(current) or {}
                if isinstance(head[current], dict):
                    key, _, rest = stripped.partition(":")
                    head[current][key.strip()] = _scalar(rest)
            continue
        if ":" in line:
            key, _, rest = line.partition(":")
            current = key.strip()
            head[current] = _scalar(rest) if rest.strip() else None
    return head, source[end + 5 :].lstrip("\n")


def _match(required: dict, observed: dict) -> str:
    return match_conditions(required, observed)["status"]


class MethodCards:
    """Read-only view over ``<root>/<domain>/methods/*.md``."""

    REQUIRED = ("id", "title", "conditions", "keywords", "evidence_strength", "domain")

    def __init__(self, root: Path, *, domain_name="kernel"):
        self.domain = validate_domain(domain_name)
        base = Path(root).expanduser().resolve()
        self.root = inside(base, base / self.domain / "methods")

    def _manifest(self) -> list:
        result = []
        for path in sorted(self.root.glob("*.md")):
            path = inside(self.root, path)
            stat = path.stat()
            result.append([path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino])
        return result

    def _index(self) -> dict:
        """Reuse parsed cards and terms across short-lived CLI invocations."""
        if not self.root.exists():
            return {"cards": [], "frequencies": {}, "average": 0}
        inside(self.root.parent, self.root)
        with locked(self.root.parent, 2):
            path = inside(self.root.parent, self.root.parent / "methods-index.json")
            manifest = self._manifest()
            if path.exists():
                try:
                    index = read(path)
                    if index.get("version") == 2 and index.get("manifest") == manifest:
                        if index.get("checksum") != fingerprint(index.get("cards")):
                            raise ValueError("method index checksum differs")
                        self._validate_index(index)
                        return index
                except (KnowledgeError, KeyError, TypeError, ValueError):
                    pass  # The disposable index is rebuilt from Markdown.
            cards = self._read_cards()
            frequencies = Counter()
            lengths = []
            for card in cards:
                head = card["head"]
                title = str(head["title"])
                keywords = " ".join(str(item) for item in head["keywords"])
                card["terms"] = dict(Counter(_TOKEN.findall((title + " " + keywords + " " + card["body"]).casefold())))
                card["title_terms"] = sorted(_tokens(title))
                card["keyword_terms"] = sorted(_tokens(keywords))
                if head["status"] == "active":
                    frequencies.update(card["terms"].keys())
                    lengths.append(sum(card["terms"].values()))
            if manifest != self._manifest():
                raise KnowledgeError("method cards changed while building index; retry query")
            index = {"version": 2, "manifest": manifest, "cards": cards,
                     "frequencies": dict(frequencies), "average": sum(lengths) / max(len(lengths), 1), "checksum": fingerprint(cards)}
            atomic(path, index)
            return index

    @staticmethod
    def _validate_index(index):
        if not isinstance(index["cards"], list) or not isinstance(index["frequencies"], dict):
            raise ValueError("invalid method index")
        if type(index["average"]) not in (int, float) or not math.isfinite(index["average"]) or index["average"] < 0:
            raise ValueError("invalid average")
        if any(type(v) is not int or v < 1 for v in index["frequencies"].values()):
            raise ValueError("invalid document frequencies")
        for card in index["cards"]:
            for field in ("id", "title", "conditions", "keywords", "revision", "status", "evidence_strength"):
                card["head"][field]
            validate_domain(card["head"]["domain"])
            if not isinstance(card["terms"], dict) or not isinstance(card["body"], str) or any(type(v) is not int or v < 1 for v in card["terms"].values()):
                raise ValueError("invalid indexed card")
            for field in ("title_terms", "keyword_terms"):
                if not isinstance(card[field], list):
                    raise ValueError("invalid header terms")

    def _read_cards(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        cards = []
        for path in sorted(self.root.glob("*.md")):
            path = inside(self.root, path)
            parsed = _front_matter(path.read_text(encoding="utf-8"))
            if parsed is None:
                raise KnowledgeError(f"method card requires front matter: {path}")
            head, body = parsed
            if any(key not in head or (key != "conditions" and not head[key]) for key in self.REQUIRED):
                raise KnowledgeError(f"missing method fields: {path}")
            if validate_domain(head["domain"]) != self.domain:
                raise KnowledgeError("method domain differs from storage namespace")
            if not isinstance(head.get("conditions"), dict) or not isinstance(head.get("keywords"), list):
                raise KnowledgeError(f"malformed method conditions/keywords: {path}")
            head.setdefault("revision", "1")
            if not str(head["revision"]).isdigit() or int(head["revision"]) < 1:
                raise KnowledgeError(f"invalid method revision: {path}")
            head.setdefault("status", "active")
            if head["status"] not in {"active", "suspect", "archived", "superseded"}:
                raise KnowledgeError(f"invalid method status: {path}")
            cards.append({"head": head, "body": body, "path": path.name})
        if len({card["head"]["id"] for card in cards}) != len(cards):
            raise KnowledgeError("duplicate method IDs")
        return cards

    def cards(self, *, include_inactive: bool = False) -> list[dict]:
        return [{key: card[key] for key in ("head", "body", "path")}
                for card in self._index()["cards"]
                if include_inactive or card["head"]["status"] == "active"]

    def get(self, method_id: str, *, domain: str, revision: int | None = None) -> dict | None:
        validate_domain(domain)
        for card in self.cards(include_inactive=True):
            if card["head"]["domain"] == domain and str(card["head"].get("id")) == method_id:
                if revision is not None and int(card["head"]["revision"]) != revision:
                    raise KnowledgeError("method revision changed; query again")
                return {"id": method_id, **card, "path": str(self.root / card["path"])}
        return None

    def search(self, query: str, observed: dict, *, domain: str, include_unknown: bool = False,
               limit: int = 5) -> list[dict]:
        validate_domain(domain)
        if not isinstance(query, str) or not query.strip() or not isinstance(observed, dict):
            raise KnowledgeError("method search requires query and observed facts")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise KnowledgeError("limit must be between 1 and 100")
        words = _tokens(query)
        hits = []
        index = self._index()
        cards = [card for card in index["cards"] if card["head"]["status"] == "active" and card["head"]["domain"] == domain]
        frequencies, avg_length = index["frequencies"], index["average"]
        for card in cards:
            document = card["terms"]
            head = card["head"]
            applicability = match_conditions(head.get("conditions") or {}, observed)
            verdict = applicability["status"]
            if verdict == "mismatch":
                continue
            if verdict == "unknown" and not include_unknown:
                continue
            title, keywords = card["title_terms"], card["keyword_terms"]
            score = 0.0
            for word in words:
                tf = document.get(word, 0)
                df = frequencies.get(word, 0)
                idf = math.log(1 + (len(cards) - df + 0.5) / (df + 0.5))
                norm = 1.2 * (0.25 + 0.75 * sum(document.values()) / max(avg_length, 1))
                score += idf * tf * 2.2 / (tf + norm) * (3 if word in title else 2 if word in keywords else 1)
            if score <= 0:
                continue
            hits.append({
                "id": str(head.get("id")),
                "title": str(head.get("title")),
                "evidence_strength": str(head.get("evidence_strength")),
                "match_status": verdict,
                "reasons": applicability["reasons"],
                "revision": int(head["revision"]),
                "status": head["status"],
                "provenance": head.get("provenance"),
                "score": float(score),
                "path": str(self.root / card["path"]),
                "domain": domain,
            })
        hits.sort(key=lambda row: (-row["score"], row["id"]))
        return hits[: max(0, int(limit))]


__all__ = ["KnowledgeError", "MethodCards"]
