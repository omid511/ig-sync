"""Bounded, local project and technique graph; per-Reel reports retain the full evidence."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from hashlib import sha256
from pathlib import Path
from time import time
from urllib.parse import urlsplit

_MAX_NODES = 1024
_MAX_SUPPORT = 4
_FINDINGS_PER_REEL = 16
_BASE_PROJECT_SLOTS = 3
_OVERFLOW_MIN_PRIORITY = 3
_LINK_AGE = 90 * 86400
_STOP = set("a an and are as at be by for from in is it of on or that the their this to use using with you your".split())
_CONVERSATIONAL_TERMS = _STOP | frozenset(
    "agent agents advice calls could current have how just keep must need one only our should tool tools want what when which why will without would".split()
)
_GENERIC_FALLBACK_TERMS = frozenset(
    "add app build check code create deploy file find fix get guide help list make open project run set show start stop task test view workflow write".split()
)
_PREFLIGHT_NOISE_TERMS = _GENERIC_FALLBACK_TERMS | frozenset(
    "ai antigravity claude codex component cursor default design install library link mcp omp page prompt replace review setup skill skills verify work".split()
)
_TASK_BREAK = re.compile(r"[.!?;]\s+|\n+|(?:,\s*|\s+)(?:(?:and )?then|and also|also)\s+", re.IGNORECASE)
_QUERY_EXCLUSION = re.compile(
    r"(?:(?:^|(?<=[.!?;,\n]))\s*|\s+but\s+)"
    r"(?:not\s+(?!only\b|just\b|necessarily\b)|exclud(?:e|ing)\s+"
    r"|(?:do not|don['’]t)\s+(?:include|recommend|suggest|use)\s+)([^.!?;,\n]+)",
    re.IGNORECASE,
)
_COLLABORATION = re.compile(r"\bcollaborat(?:e[ds]?|ing|ion|ive(?:ly)?)\b", re.IGNORECASE)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS node (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL,
    detail TEXT NOT NULL, link TEXT, checked_at INTEGER NOT NULL, seen_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    node_id TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    reel TEXT NOT NULL, url TEXT NOT NULL, seen_at INTEGER NOT NULL,
    PRIMARY KEY (node_id, reel)
);
CREATE INDEX IF NOT EXISTS evidence_reel ON evidence(reel);
CREATE TABLE IF NOT EXISTS alias (
    name TEXT NOT NULL, node_id TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    detail TEXT NOT NULL, seen_at INTEGER NOT NULL, PRIMARY KEY (name, node_id)
);
CREATE INDEX IF NOT EXISTS alias_node ON alias(node_id);
"""

# Bump the cache schema version when compact normalization changes.
_COMPACT_SCHEMA = """
CREATE TABLE IF NOT EXISTS compact_cache_v1 (node_id TEXT PRIMARY KEY, terms TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS compact_posting_v1 (
    term TEXT NOT NULL, node_id TEXT NOT NULL, PRIMARY KEY (term, node_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS compact_posting_node_v1 ON compact_posting_v1(node_id);
"""
for _event, _ids, _when in (
    ("INSERT", "(NEW.id)", ""),
    ("UPDATE OF id, label, detail", "(OLD.id, NEW.id)",
     "WHEN OLD.id IS NOT NEW.id OR OLD.label IS NOT NEW.label OR OLD.detail IS NOT NEW.detail"),
    ("DELETE", "(OLD.id)", ""),
):
    _COMPACT_SCHEMA += f"""
    CREATE TRIGGER IF NOT EXISTS compact_invalidate_{_event.split()[0].lower()}_v1
    AFTER {_event} ON node {_when} BEGIN
        DELETE FROM compact_cache_v1 WHERE node_id IN {_ids};
        DELETE FROM compact_posting_v1 WHERE node_id IN {_ids};
    END;
    """


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _name(text: str) -> str:
    return "".join(_words(text))


def _terms(text: str) -> set[str]:
    return {word for word in _words(text) if len(word) >= 3 and word not in _STOP}


def _query_parts(query: str) -> tuple[str, list[str]]:
    exclusions = _QUERY_EXCLUSION.findall(query)
    return (_QUERY_EXCLUSION.sub(" ", query) if exclusions else query), exclusions


def _compact_terms(text: str) -> set[str]:
    # Keep domain compounds intact, but let a bare platform match a "-based" qualifier.
    text = text.casefold()
    text = re.sub(r"\b(?:s3[- ]compatib(?:le|ility)|(?:speaks?|supports?|compatible with) s3)\b",
                  "s3compatible", text)
    text = re.sub(r"\bobject store\b", "object storage", text)
    text = re.sub(r"\bpostgres\b", "postgresql", text)
    text = re.sub(r"\bscale to zero\b", "scale-to-zero", text)
    text = re.sub(r"\bcommand line\b", "command-line", text)
    text = re.sub(r"\b(animation|download)s\b", r"\1", text)
    text = re.sub(r"\boutbound (?:data )?transfer\b", "egress", text)
    text = re.sub(r"\bfees\b", "fee", text)
    text = _COLLABORATION.sub("collaboration", text)
    text = re.sub(r"(?<=\w)-(?:based|looking)\b", "", text)
    terms = _terms(re.sub(r"(?<=\w)-(?=\w)", "", text)) - _CONVERSATIONAL_TERMS
    if "edit" in terms and ("together" in terms or "at the same time" in text):
        terms.add("collaboration")
    return terms


def _exclusion_terms(terms: set[str]) -> set[str]:
    return {term[:-3] + "y" if len(term) > 4 and term.endswith("ies")
            else term[:-1] if len(term) > 4 and term.endswith("s") and not term.endswith(("ss", "us"))
            else term for term in terms}


def _label_key(words: list[str]) -> str:
    return ":" + " ".join(words)


def _cache_compact_terms(db: sqlite3.Connection, key: str, label: str, detail: str) -> None:
    label_terms = _compact_terms(label)
    detail_terms = _compact_terms(detail)
    stripped = _query_parts(detail)[0]
    scoped_terms = detail_terms if stripped == detail else _compact_terms(stripped)
    exact = _label_key(_words(label))
    payload = (sorted(label_terms), sorted(detail_terms),
               sorted(scoped_terms) if scoped_terms != detail_terms else None, exact)
    db.execute("INSERT INTO compact_cache_v1 VALUES (?, ?)",
               (key, json.dumps(payload, separators=(",", ":"))))
    db.executemany("INSERT INTO compact_posting_v1 VALUES (?, ?)",
                   ((term, key) for term in {*label_terms, *detail_terms, *scoped_terms, exact}))


def _same_purpose(left: str, right: str) -> bool:
    a, b = _terms(left), _terms(right)
    return len(a & b) >= 2 and 2 * len(a & b) >= len(a | b)


def _project(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    path = parts.path.rstrip("/")
    # GitHub and Codeberg docs/issues are evidence about a repository, not new projects.
    if host in {"github.com", "codeberg.org"}:
        fields = path.split("/")
        if len(fields) >= 3:
            path = "/".join(fields[:3]).lower().removesuffix(".git")
    elif host == "gitlab.com":
        path = path.split("/-/", 1)[0].removesuffix(".git").lower()
    return f"project:{host}{path}"


def _technique(entry: dict) -> str:
    return _detail_key("technique", entry["instruction"])


def _detail_key(kind: str, detail: str) -> str:
    # Preserve punctuation in formulas, commands, flags, and selectors that changes meaning.
    normalized = " ".join(unicodedata.normalize("NFKC", detail).split())
    return f"{kind}:" + sha256(normalized.encode()).hexdigest()


def _decision_reason(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 600 and value.isprintable() and bool(value.strip())


def _valid_citation(value: object) -> bool:
    from ig_enrich import _text

    if not isinstance(value, dict) or value.keys() != {"source", "quote", "frame"} or not _text(value["quote"], 600):
        return False
    source, frame = value["source"], value["frame"]
    if source == "frame":
        return type(frame) is int and 0 <= frame < 24
    return source in ("caption", "transcript") and frame is None


def _reviews(report: dict):
    from ig_enrich import _safe_url, _text

    analysis = report["analysis"]
    admissions = report.get("admissions")
    if not isinstance(admissions, dict):
        admissions = {}
    links = report.get("links", [])
    items = analysis["items"]
    aligned = isinstance(links, list) and len(links) == len(items)
    for prefix, kind, entries, title, text, title_limit, text_limit in (
        ("p", "project", items, "name", "useful_for", 120, 600),
        ("t", "technique", analysis["insights"], "title", "instruction", 160, 1800),
        ("k", "knowledge", analysis.get("knowledge", []), "title", "detail", 160, 600),
    ):
        for index, entry in enumerate(entries):
            finding_id = f"{prefix}{index + 1}"
            fields = entry if isinstance(entry, dict) else {}
            label, detail, evidence = (fields.get(field) for field in (title, text, "evidence"))
            row = {"id": finding_id, "kind": kind, "label": label, "detail": detail,
                   "evidence": evidence, "for_skill": False}
            problem = None
            if not _text(label, title_limit) or not _text(detail, text_limit):
                problem = "Finding requires a label and a specific purpose, instruction, or knowledge detail."
            elif not _valid_citation(evidence):
                problem = "Finding requires a valid caption, transcript, or frame citation."
            identity = [finding_id, kind, label, detail, evidence]
            if kind == "project":
                link = links[index] if aligned else None
                row["link"] = link
                if (isinstance(link, dict) and link.get("status") == "verified"
                        and (url := _safe_url(link.get("url"))) and _safe_url(link.get("source_url"))
                        and _text(link.get("name"), 120) and _text(link.get("reason"), 600)
                        and (urlsplit(url).hostname not in {"github.com", "gitlab.com", "codeberg.org"}
                             or len(urlsplit(url).path.strip("/").split("/")) >= 2)):
                    identity.extend((_project(url), link["name"]))
                    row["label"] = link["name"]
                else:
                    problem = problem or "Project requires a verified official link for a standalone project."
            fingerprint = None if problem else sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            stored = admissions.get(finding_id)
            if finding_id in admissions:
                if (fingerprint is not None and isinstance(stored, dict)
                        and stored.get("fingerprint") == fingerprint and _decision_reason(stored.get("reason"))
                        and type(stored.get("for_skill")) is bool and (kind != "knowledge" or not stored["for_skill"])):
                    row.update(status="admitted", reason=stored["reason"], for_skill=stored["for_skill"])
                else:
                    row.update(status="stale", reason=problem or "Finding or admission changed; review it again.")
            elif problem:
                row.update(status="ineligible", reason=problem)
            else:
                row.update(status="pending", reason="No review decision recorded.")
            yield row, fingerprint, entry


def _bounded_reviews(report: dict) -> list:
    findings = list(_reviews(report))
    if sum(row["status"] == "admitted" for row, _, _ in findings) > _FINDINGS_PER_REEL:
        for row, _, _ in findings:
            if row["status"] == "admitted":
                row.update(status="stale", for_skill=False,
                           reason=f"Report exceeds {_FINDINGS_PER_REEL} admissions; review it again.")
    return findings


def review_findings(report: dict) -> list[dict]:
    """List source-position IDs and explain eligibility or the recorded human decision."""
    findings = [row for row, _, _ in _bounded_reviews(report)]
    admitted = {_rank_identity(report, row) for row in findings
                if row["kind"] == "project" and row["status"] == "admitted"}
    for row in findings:
        if row["kind"] != "project" or row["status"] != "pending":
            continue
        if report.get("curation", {}).get(row["id"], {}).get("disposition") == "leave":
            row.update(status="left", reason=report["curation"][row["id"]]["reason"])
        elif (decision := _project_keep(report, row)) and type(decision.get("priority")) is int:
            if _rank_identity(report, row) in admitted:
                row.update(status="duplicate", reason="This Reel already supports the same project.")
            else:
                reason = ("Passed project gate with low overflow priority; did not fit this Reel's slots."
                          if decision.get("priority", 0) < _OVERFLOW_MIN_PRIORITY
                          else "Passed project gate but did not fit this Reel's slots.")
                row.update(status="capacity_limited", reason=reason)
        elif ((decision := report.get("project_gate", {}).get(row["id"], {})).get("status") == "leave"
              and decision.get("url") == row["link"].get("url")):
            row.update(status="left", reason=decision["reason"])
    return findings


def select_finding(report: dict, finding_id: str, reason: str, *, for_skill: bool = False) -> dict:
    """Return the full report with one admission, graph-only unless explicitly scoped to skills."""
    if type(for_skill) is not bool:
        raise ValueError("for_skill must be a boolean.")
    if not _decision_reason(reason):
        raise ValueError("Explain what this finding changes or clarifies in one printable line of at most 600 characters.")
    findings = {row["id"]: (row, fingerprint) for row, fingerprint, _ in _bounded_reviews(report)}
    if finding_id not in findings:
        raise ValueError(f"Unknown finding ID: {finding_id}")
    row, fingerprint = findings[finding_id]
    if row["kind"] == "project" and not _project_keep(report, row):
        raise ValueError(f"{finding_id} needs a keep verdict from curate-projects")
    if for_skill and row["kind"] == "knowledge":
        raise ValueError(f"{finding_id} is standalone knowledge and can only be admitted to the graph.")
    if fingerprint is None:
        raise ValueError(f"{finding_id} is ineligible: {row['reason']}")
    admissions = {key: {"fingerprint": digest, "reason": finding["reason"], "for_skill": finding["for_skill"]}
                  for key, (finding, digest) in findings.items() if finding["status"] == "admitted"}
    if finding_id not in admissions and len(admissions) >= _FINDINGS_PER_REEL:
        raise ValueError(f"At most {_FINDINGS_PER_REEL} findings may be admitted per Reel.")
    admissions[finding_id] = {"fingerprint": fingerprint, "reason": reason.strip(), "for_skill": for_skill}
    return {**report, "admissions": admissions}

def _project_keep(report: dict, row: dict) -> dict | None:
    from ig_enrich import _text

    decision = report.get("project_gate", {}).get(row["id"], {})
    if (row.get("link") and decision.get("url") == row["link"].get("url")
            and decision.get("status") == "keep" and _text(decision.get("capability"), 400)
            and decision.get("evidence")):
        return decision
    return None

def _rank_identity(report: dict, row: dict) -> str:
    gate = _project_keep(report, row) or {}
    return _project(gate.get("canonical_url") or row["link"]["url"])


def rank_project_admissions(report: dict) -> None:
    """Allocate Reel slots to ranked projects without displacing other or skill admissions."""
    retained, ranked, identities = {}, [], set()
    for row, fingerprint, _ in _bounded_reviews(report):
        key = row["id"]
        decision = _project_keep(report, row) if row["kind"] == "project" else None
        priority = decision.get("priority") if decision else None
        if row["status"] == "admitted" and (row["for_skill"] or type(priority) is not int):
            retained[key] = report["admissions"][key]
            if row["kind"] == "project":
                identities.add(_rank_identity(report, row))
        elif (fingerprint and type(priority) is int and decision
              and report.get("curation", {}).get(key, {}).get("disposition") != "leave"):
            ranked.append((-priority, _rank_identity(report, row), key, fingerprint, decision["reason"]))
    for neg_priority, identity, key, fingerprint, reason in sorted(ranked):
        priority = -neg_priority
        if len(retained) >= _FINDINGS_PER_REEL:
            break
        if len(retained) >= _BASE_PROJECT_SLOTS and priority < _OVERFLOW_MIN_PRIORITY:
            break
        if identity not in identities:
            identities.add(identity)
            retained[key] = {"fingerprint": fingerprint, "reason": reason, "for_skill": False}
    report["admissions"] = retained




def admitted_report(report: dict, *, for_skill: bool = False) -> dict:
    """Project a full report onto current admissions, preserving original finding IDs."""
    from ig_enrich import _safe_url

    items, insights, knowledge, links, admissions = [], [], [], [], {}
    for row, fingerprint, entry in _bounded_reviews(report):
        if row["status"] != "admitted" or (for_skill and not row["for_skill"]):
            continue
        if row["kind"] == "project":
            link = row["link"]
            if decision := _project_keep(report, row):
                entry = {**entry, "useful_for": decision["capability"], "inspected": True}
                if url := _safe_url(decision.get("canonical_url")):
                    link = {**link, "url": url}
            items.append(entry)
            links.append(link)
        elif row["kind"] == "technique":
            insights.append(entry)
        else:
            knowledge.append(entry)
        admissions[row["id"]] = {"fingerprint": fingerprint, "reason": row["reason"], "for_skill": row["for_skill"]}
    analysis = {**report["analysis"], "items": items, "insights": insights}
    if "knowledge" in analysis:
        analysis["knowledge"] = knowledge
    return {**report, "analysis": analysis, "links": links, "admissions": admissions}


class KnowledgeGraph:
    supports_fallback = True

    def __init__(self, state: Path, *, read_only: bool = False):
        self.path = state / "reviewed.sqlite3"
        self.read_only = read_only

    def __enter__(self):
        if self.path.is_symlink():
            raise RuntimeError("knowledge graph must not be symlinked")
        empty = self.read_only and not self.path.exists()
        if self.read_only and not empty:
            self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        else:
            self.db = sqlite3.connect(":memory:" if empty else self.path)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            if not self.read_only or empty:
                self.db.executescript(_SCHEMA)
            if not self.read_only:
                self.db.executescript(_COMPACT_SCHEMA)
        except sqlite3.Error:
            self.db.close()
            raise
        return self

    def __exit__(self, *_):
        self.db.close()

    def _backfill_compact_terms(self) -> None:
        """Rebuild the cache on an existing graph without changing graph data."""
        if self.path.is_symlink():
            raise RuntimeError("knowledge graph must not be symlinked")
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)
        try:
            with db:
                db.executescript("BEGIN IMMEDIATE;\n" + _COMPACT_SCHEMA)
                db.execute("DELETE FROM compact_posting_v1")
                db.execute("DELETE FROM compact_cache_v1")
                for key, label, detail in db.execute("SELECT id,label,detail FROM node"):
                    _cache_compact_terms(db, key, label, detail)
        finally:
            db.close()

    def project_match(self, item: dict) -> tuple[dict | None, bool]:
        """Return a unique recent alias as a lead; only matching purposes can bypass search."""
        name = _name(item["name"])
        if len(name) < 4:
            return None, False
        rows = self.db.execute(
            "SELECT n.link, n.checked_at, a.detail FROM alias a JOIN node n ON n.id=a.node_id "
            "WHERE a.name=? AND n.kind='project' AND n.checked_at>=?",
            (name, int(time()) - _LINK_AGE),
        ).fetchall()
        matches = [row for row in rows if _same_purpose(item["useful_for"], row["detail"])]
        if len(matches) == 1:
            row = matches[0]
            return {**json.loads(row["link"]), "via": "graph", "checked_at": row["checked_at"]}, True
        if len(rows) == 1:
            return json.loads(rows[0]["link"]), False
        return None, False

    def record(self, report: dict) -> dict:
        report = admitted_report(report)
        now = int(time())
        reel, source = report["id"], report["url"]
        created = reused = 0
        with self.db:
            old_keys = {row[0] for row in self.db.execute("SELECT node_id FROM evidence WHERE reel=?", (reel,))}
            for item, link in zip(report["analysis"]["items"], report["links"], strict=True):
                key = _project(link["url"])
                old_keys.discard(key)
                payload = {field: link[field] for field in ("status", "name", "url", "source_url", "reason")}
                checked = link.get("checked_at", 0)
                added = self._add(key, "project", link["name"], item["useful_for"], payload, checked, reel, source, now,
                                  inspected=item.get("inspected", False))
                created += added
                reused += not added
                for name in {_name(item["name"]), _name(link["name"])} - {""}:
                    self.db.execute(
                        "INSERT INTO alias VALUES (?, ?, ?, ?) ON CONFLICT(name,node_id) DO UPDATE SET seen_at=excluded.seen_at",
                        (name, key, item["useful_for"], now),
                    )
                self.db.execute(
                    "DELETE FROM alias WHERE name IN (SELECT name FROM alias WHERE node_id=? "
                    "ORDER BY seen_at DESC, name LIMIT -1 OFFSET ?) AND node_id=?",
                    (key, _MAX_SUPPORT, key),
                )
            for insight in report["analysis"]["insights"]:
                key = _technique(insight)
                old_keys.discard(key)
                added = self._add(key, "technique", insight["title"], insight["instruction"],
                                  None, 0, reel, source, now)
                created += added
                reused += not added
            for entry in report["analysis"].get("knowledge", []):
                key = _detail_key("knowledge", entry["detail"])
                old_keys.discard(key)
                added = self._add(key, "knowledge", entry["title"], entry["detail"], None, 0, reel, source, now)
                created += added
                reused += not added
            self.db.executemany("DELETE FROM evidence WHERE node_id=? AND reel=?", [(key, reel) for key in old_keys])
            stale = self.db.executemany(
                "DELETE FROM node WHERE id=? AND NOT EXISTS (SELECT 1 FROM evidence WHERE node_id=node.id)",
                [(key,) for key in old_keys],
            ).rowcount
            pruned = self._trim(_MAX_NODES, True)
        return {"new_nodes": created, "existing_mentions": reused, "pruned_nodes": pruned,
                "stale_nodes_removed": stale}

    def _add(self, key, kind, label, detail, link, checked, reel, url, now, *, inspected=False) -> int:
        added = self.db.execute(
            "INSERT OR IGNORE INTO node VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, kind, label, detail, json.dumps(link) if link is not None else None, checked, now),
        ).rowcount
        refreshed = added
        if not added:
            self.db.execute("UPDATE node SET seen_at=? WHERE id=?", (now, key))
            if link is not None:
                self.db.execute("UPDATE node SET link=?, checked_at=? WHERE id=? AND checked_at<?",
                                (json.dumps(link), checked, key, checked))
            if inspected:
                refreshed = self.db.execute(
                    "UPDATE node SET label=?, detail=? WHERE id=? AND (label IS NOT ? OR detail IS NOT ?)",
                    (label, detail, key, label, detail),
                ).rowcount
        if refreshed:
            _cache_compact_terms(self.db, key, label, detail)
        else:
            missing = self.db.execute(
                "SELECT label,detail FROM node WHERE id=? AND NOT EXISTS "
                "(SELECT 1 FROM compact_cache_v1 WHERE node_id=?)", (key, key),
            ).fetchone()
            if missing is not None:
                _cache_compact_terms(self.db, key, missing["label"], missing["detail"])
        self.db.execute("INSERT OR IGNORE INTO evidence VALUES (?, ?, ?, ?)", (key, reel, url, now))
        self.db.execute(
            "DELETE FROM evidence WHERE node_id=? AND reel IN (SELECT reel FROM evidence WHERE node_id=? "
            "ORDER BY seen_at DESC, reel LIMIT -1 OFFSET ?)", (key, key, _MAX_SUPPORT),
        )
        return added

    def _trim(self, keep: int, apply: bool) -> int:
        excess = max(self.db.execute("SELECT count(*) FROM node").fetchone()[0] - keep, 0)
        if apply and excess:
            self.db.execute(
                "DELETE FROM node WHERE id IN (SELECT n.id FROM node n LEFT JOIN evidence e ON e.node_id=n.id "
                "GROUP BY n.id ORDER BY count(e.reel), n.seen_at, n.id LIMIT ?)", (excess,),
            )
        return excess

    def prune(self, keep: int, apply: bool) -> dict:
        if not 0 <= keep <= _MAX_NODES:
            raise ValueError(f"--keep must be between 0 and {_MAX_NODES}")
        with self.db:
            count = self._trim(keep, apply)
        return {"applied": apply, "kept_at_most": keep, "pruned" if apply else "would_prune": count,
                "graph": self.stats()}

    def stats(self) -> dict:
        counts = dict(self.db.execute("SELECT kind, count(*) FROM node GROUP BY kind"))
        return {"projects": counts.get("project", 0), "techniques": counts.get("technique", 0),
                "knowledge": counts.get("knowledge", 0),
                "evidence_edges": self.db.execute("SELECT count(*) FROM evidence").fetchone()[0],
                "source_reels": self.db.execute("SELECT count(DISTINCT reel) FROM evidence").fetchone()[0],
                "node_limit": _MAX_NODES, "evidence_per_node": _MAX_SUPPORT,
                "findings_per_reel": _FINDINGS_PER_REEL,
                "base_project_slots": _BASE_PROJECT_SLOTS,
                "overflow_min_priority": _OVERFLOW_MIN_PRIORITY}

    def _compact_rows(self, terms: set[str], exact: str, *, min_hits: int = 2):
        if not self.db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='compact_cache_v1'"
        ).fetchone():
            return self.db.execute("SELECT id,kind,label,detail,link,NULL AS cached FROM node")
        return self.db.execute(
            """WITH candidates AS (
                   SELECT node_id FROM json_each(?) q CROSS JOIN compact_posting_v1 p WHERE p.term=q.value
                   GROUP BY node_id HAVING count(*) >= ? OR max(p.term = ?)
               )
               SELECT n.id,n.kind,n.label,n.detail,n.link,c.terms AS cached
               FROM node n LEFT JOIN compact_cache_v1 c ON c.node_id=n.id
               LEFT JOIN candidates m ON m.node_id=n.id
               WHERE c.node_id IS NULL OR m.node_id IS NOT NULL""",
            (json.dumps([*terms, exact]), min_hits, exact),
        )

    def _distinctive_terms(self, terms: set[str]) -> set[str]:
        if len(terms) <= 1:
            return set(terms)
        candidates = terms - _GENERIC_FALLBACK_TERMS
        if not candidates:
            return set()
        if not self.db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='compact_posting_v1'"
        ).fetchone():
            return candidates
        total = self.db.execute("SELECT count(*) FROM node").fetchone()[0]
        max_df = max(12, total // 10)
        counts = dict(self.db.execute(
            "SELECT p.term, count(*) FROM json_each(?) q JOIN compact_posting_v1 p ON p.term=q.value GROUP BY p.term",
            (json.dumps(sorted(candidates)),),
        ))
        return {term for term in candidates if 0 < counts.get(term, 0) <= max_df}

    def find(self, query: str, *, compact: bool = False,
             related_sources: set[str] | None = None, fallback: bool = False) -> dict:
        """Find reviewed nodes; opt in to one unambiguous weak lead in source-aware compact mode."""
        terms_for = _compact_terms if compact else _terms
        if (len(query) > 240 and related_sources is None) or (not compact and not terms_for(query)):
            raise ValueError("query must contain a search term and be at most 240 characters")
        positive, excluded = _query_parts(query)
        query_words = _words(positive) if compact else []
        if compact and not query_words:
            return {"query": query, "matches": [], "total_matches": 0}
        terms = terms_for(positive)
        scopes = {frozenset(terms_for(clause)) for clause in _TASK_BREAK.split(positive)} if len(query) > 240 else ()
        exclusions = [part for clause in excluded for option in re.split(r"\bor\b", clause, flags=re.I)
                      if (part := _exclusion_terms(terms_for(option)))]
        positive_scope = _exclusion_terms(terms) if exclusions else set()
        if compact:
            terms.difference_update(("before", "after", "can", "into", "them"))
        matches = []
        # Candidate postings include both raw and exclusion-aware terms; rescore the right view.
        exact_key = _label_key(query_words) if compact else ""

        def _scan(scan_terms: set[str], *, min_hits: int, require_label: bool = False) -> list:
            found = []
            rows = (self._compact_rows(scan_terms, exact_key, min_hits=min_hits) if compact else
                    self.db.execute("SELECT id,kind,label,detail,link FROM node"))
            for row in rows:
                cached = row["cached"] if compact else None
                if cached is not None:
                    labels, raw, scoped, exact_label = json.loads(cached)
                    label_terms = set(labels)
                    detail_terms = set(scoped if exclusions and scoped is not None else raw)
                    exact = exact_key == exact_label
                else:
                    label_terms = terms_for(row["label"])
                    detail = _query_parts(row["detail"])[0] if exclusions else row["detail"]
                    detail_terms = terms_for(detail)
                    exact = compact and query_words == _words(row["label"])
                label_hits = scan_terms & label_terms
                detail_hits = scan_terms & detail_terms
                hits = label_hits | detail_hits
                distinct = len(hits)
                if compact and not exact and distinct < min_hits:
                    continue
                if require_label and not exact and not label_hits:
                    continue
                if exclusions:
                    evidence = _exclusion_terms(label_terms | detail_terms)
                    name = _exclusion_terms(label_terms)
                    if any(part == name or (part <= evidence and (len(part) > 1 or not part <= positive_scope))
                           for part in exclusions):
                        continue
                score = 2 * len(label_hits) + len(detail_hits)
                scoped_label_hits = label_hits
                scoped_hits = hits
                if scopes and not exact:
                    best = max(
                        (2 * len(scope & label_hits) + len(scope & detail_hits),
                         len(scope & hits), scope & label_hits, scope & hits)
                        for scope in scopes
                    )
                    score, distinct, scoped_label_hits, scoped_hits = best
                    if distinct < min_hits:
                        continue
                if exact or score:
                    found.append((exact, score, row["id"], distinct, len(scoped_label_hits),
                                  len(scoped_hits - _PREFLIGHT_NOISE_TERMS), row))
            return found

        matches = _scan(terms, min_hits=2 if compact else 1)
        if compact and related_sources is None and not matches and not exclusions and terms:
            focused = self._distinctive_terms(terms)
            if focused:
                matches = _scan(focused, min_hits=1, require_label=len(terms) > 1)
        results = []
        limit = 2 if (compact and related_sources is not None) else (4 if compact else 6)
        eligible = 0
        fallback = fallback and compact and related_sources is not None
        weak_score = None
        weak = None
        for exact, score, key, distinct, label_hit_count, substantive_count, row in sorted(matches, reverse=True):
            if related_sources is None and len(results) >= limit:
                break
            if row["kind"] == "project":
                strong = exact or (distinct >= 3 and substantive_count >= 2)
            else:
                strong = exact or (distinct >= 4 and label_hit_count >= 2 and substantive_count >= 3)
            consider_weak = fallback and not eligible and not exact and distinct == 2 and substantive_count >= 2 and (
                weak_score is None or weak_score == score
            )
            sources = None
            if related_sources is not None:
                shared = False
                if related_sources and (row["kind"] == "technique" or not strong):
                    sources = self._find_sources(key, -1)
                    shared = any(s["id"] in related_sources for s in sources)
                suppressed = shared and row["kind"] == "technique"
                if consider_weak:
                    weak = (row, sources) if weak_score is None and not suppressed else None
                    weak_score = score
                if suppressed or not (strong or shared):
                    continue
            eligible += 1
            if len(results) < limit:
                results.append(self._find_result(row, compact, sources))
        if not eligible and weak is not None:
            row, sources = weak
            results.append(self._find_result(row, compact, sources))
            eligible = 1
        return {"query": query, "matches": results,
                "total_matches": len(matches) if related_sources is None else eligible}

    def _find_sources(self, key: str, limit: int) -> list[dict]:
        return [dict(edge) for edge in self.db.execute(
            "SELECT reel AS id,url FROM evidence WHERE node_id=? ORDER BY seen_at DESC,reel LIMIT ?", (key, limit),
        )]

    def _find_result(self, row: sqlite3.Row, compact: bool, sources: list[dict] | None) -> dict:
        key = row["id"]
        if sources is None:
            sources = self._find_sources(key, 2 if compact else -1)
        neighbors = [] if compact else [dict(edge) for edge in self.db.execute(
            "SELECT n.id,n.kind,n.label,count(*) AS shared_sources FROM evidence a "
            "JOIN evidence b ON a.reel=b.reel AND a.node_id<>b.node_id JOIN node n ON n.id=b.node_id "
            "WHERE a.node_id=? GROUP BY n.id ORDER BY shared_sources DESC,n.id LIMIT 4", (key,),
        )]
        detail = row["detail"]
        return {"id": key, "kind": row["kind"], "label": row["label"],
                "detail": detail[:320] + ("…" if len(detail) > 320 else ""),
                "link": json.loads(row["link"]) if row["link"] else None,
                "sources": sources[:2] if compact else sources, "neighbors": neighbors}


def curate(reports: list[dict]) -> list[dict]:
    """Deduplicate only the findings explicitly admitted from each full report."""
    known_projects, known_techniques = {}, set()
    selected = []
    for report in reports:
        report = admitted_report(report, for_skill=True)
        analysis = report["analysis"]
        items, links, insights, admissions = [], [], [], {}
        project_ids = (key for key in report["admissions"] if key.startswith("p"))
        for finding_id, item, link in zip(project_ids, analysis["items"], report["links"], strict=True):
            key = _project(link["url"])
            detail = item["useful_for"]
            purposes = known_projects.setdefault(key, [])
            if any(detail == prior or _same_purpose(detail, prior) for prior in purposes):
                continue
            purposes.append(detail)
            items.append({**item, "name": link["name"]})
            links.append(link)
            admissions[finding_id] = report["admissions"][finding_id]
        technique_ids = (key for key in report["admissions"] if key.startswith("t"))
        for finding_id, insight in zip(technique_ids, analysis["insights"], strict=True):
            key = _technique(insight)
            if key not in known_techniques:
                known_techniques.add(key)
                insights.append(insight)
                admissions[finding_id] = report["admissions"][finding_id]
        if items or insights:
            selected.append({**report, "analysis": {**analysis, "items": items, "insights": insights},
                             "links": links, "admissions": admissions})
    if not selected:
        raise ValueError("Selected reports contain no findings admitted for skill use. Explicitly admit a project or technique for skills before drafting.")
    return selected


def skill_catalog(active: list[dict], roots: list[Path], name: str, trigger: str) -> list[dict]:
    """Block hard collisions; send only the closest existing metadata to the drafter."""
    catalog = list(active)
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"existing skill directory is not readable: {root}")
        for path in sorted(root.glob("*/SKILL.md")):
            if not path.is_file() or path.is_symlink():
                continue
            with path.open(encoding="utf-8") as stream:
                metadata = stream.read(4096).split("\n---", 1)[0]
            match_name = re.search(r"(?m)^name:\s*['\"]?([a-z0-9]+(?:-[a-z0-9]+)*)['\"]?\s*$", metadata)
            desc = re.search(r"(?m)^description:[ \t]*(?:[>|][-+]?\n)?([\s\S]+?)(?=\n[\w-]+:|\Z)", metadata)
            if metadata.startswith("---\n") and match_name:
                catalog.append({"name": match_name[1], "description": " ".join(desc[1].strip(' \"\'\n').split())[:300] if desc else "",
                                "path": str(path)})
    tokens = _terms(trigger) - {"when"}
    nearest = []
    for entry in catalog:
        existing = _terms(entry["description"]) - {"when"}
        if entry["name"] == name or (len(tokens) >= 2 and tokens == existing):
            raise ValueError(f"existing skill already covers this name or trigger: {entry['name']}")
        score = len(tokens & existing)
        if score or entry in active:
            nearest.append((score, entry["name"], entry))
    return [row[2] for row in sorted(nearest, key=lambda row: (-row[0], row[1]))[:8]]
