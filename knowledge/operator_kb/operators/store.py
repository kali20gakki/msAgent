"""Immutable candidate bundles and bounded measurement summaries; no execution."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from statistics import median

from .io import atomic, inside, locked, read
from .matching import adaptation, comparable_key, compare, FIELDS
from .model import Context, KnowledgeError, Limits, domain, encoded, fingerprint, identifier, number, relative_name, text

VERDICTS = frozenset({"kept", "restored", "operator_only", "no_gain", "unknown"})
OUTCOMES = {"passed", "no_gain", "compile_failure", "precision_failure", "infrastructure_failure"}


class OperatorKnowledge:
    def __init__(self, root, limits=None, *, domain_name="kernel"):
        self.root = Path(root).expanduser().resolve()
        self.domain = domain(domain_name)
        self.directory = inside(self.root, self.root / self.domain)
        self.limits = limits or Limits()

    def _check_domain(self, value):
        if domain(value) != self.domain:
            raise KnowledgeError("request domain differs from storage namespace")

    def _path(self, *parts):
        return inside(self.root, self.directory.joinpath(*parts))

    def _quota(self, extra):
        total = sum(p.stat().st_size for p in self.directory.rglob("*") if p.is_file() and not p.is_symlink())
        if total + extra > self.limits.max_bytes:
            raise KnowledgeError("knowledge quota exceeded")

    def _dirty(self):
        atomic(self._path(".dirty"), b"1")

    def _candidate(self, cid, *, materials=False):
        path = self._path("candidates", identifier(cid))
        doc = read(inside(self.root, path / "knowledge.json"))
        definition = doc.get("definition", {})
        if doc.get("schema_version") != 1 or doc.get("candidate_id") != cid or definition.get("schema_version") != 1 or fingerprint(definition) != cid:
            raise KnowledgeError("corrupt candidate definition/hash")
        self._check_domain(definition["domain"])
        Context.parse({"domain": definition["domain"], "identity": definition["identity"],
                       "implementation": definition["implementation"], "case": definition["source_case"]}, complete=True)
        if materials:
            for name, meta in definition["files"].items():
                raw = inside(self.root, path / "files" / relative_name(name)).read_bytes()
                if hashlib.sha256(raw).hexdigest() != meta["sha256"] or len(raw) != meta["bytes"]:
                    raise KnowledgeError("corrupt candidate artifact")
        return doc

    def _records(self, cid):
        path = self._path("candidates", identifier(cid), "measurements.json")
        if not path.exists():
            return {}
        doc = read(path)
        if doc.get("schema_version") != 1 or not isinstance(doc.get("records"), dict):
            raise KnowledgeError("invalid measurement file")
        for mid, row in doc["records"].items():
            text(mid, "measurement_id")
            if not isinstance(row, dict) or type(row.get("verified")) is not bool or row.get("outcome") not in OUTCOMES:
                raise KnowledgeError("invalid stored measurement")
            parsed = Context.parse({"domain": self.domain, "identity": row["identity"], "case": row["case"], "measurement": row["measurement"]}, complete=True)
            parsed.require_measurement()
        return doc["records"]

    def _manifest(self):
        rows = []
        for path in sorted(self._path("candidates").glob("*/*.json")):
            path = inside(self.root, path)
            stat = path.stat()
            rows.append([path.relative_to(self.directory).as_posix(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
        return rows

    def _index(self):
        manifest = self._manifest()
        path = self._path("index.json")
        if path.exists() and not self._path(".dirty").exists():
            try:
                doc = read(path)
                if doc.get("schema_version") == 1 and doc.get("manifest") == manifest and isinstance(doc.get("candidates"), dict) and doc.get("checksum") == fingerprint(doc["candidates"]):
                    return doc
            except KnowledgeError:
                pass
        candidates = {}
        for marker in sorted(self._path("candidates").glob("*/knowledge.json")):
            cid = marker.parent.name
            candidates[cid] = {"definition": self._candidate(cid)["definition"], "measurements": self._records(cid)}
        doc = {"schema_version": 1, "manifest": manifest, "candidates": candidates, "checksum": fingerprint(candidates)}
        self._quota(len(encoded(doc)))
        atomic(path, doc)
        self._path(".dirty").unlink(missing_ok=True)
        return doc

    def publish(self, context, files, *, requirements, summary="", provenance=None):
        ctx = Context.parse(context, complete=True)
        self._check_domain(ctx.domain)
        if not ctx.implementation or not isinstance(files, dict) or not files or not isinstance(requirements, dict) or not requirements:
            raise KnowledgeError("publication requires implementation, files and requirements")
        if not isinstance(summary, str) or not isinstance(provenance or {}, dict):
            raise KnowledgeError("invalid summary/provenance")
        base = requirements.get("base_sha256", {})
        if not isinstance(base, dict):
            raise KnowledgeError("base_sha256 requires a relative-path/hash map")
        for name, checksum in base.items():
            relative_name(name)
            identifier(checksum)
        normalized = {relative_name(name): raw for name, raw in files.items()}
        if any(other.startswith(name+"/") for name in normalized for other in normalized):
            raise KnowledgeError("overlapping artifact paths")
        if any(not isinstance(raw, bytes) or len(raw) > self.limits.max_artifact_bytes for raw in normalized.values()):
            raise KnowledgeError("artifact exceeds size limit or is not bytes")
        provenance = provenance or {}
        if provenance.get("source_candidate_id") is not None:
            identifier(provenance["source_candidate_id"])
        definition = {"schema_version": 1, "domain": ctx.domain, "identity": ctx.identity,
                      "implementation": ctx.implementation, "source_case": ctx.case,
                      "requirements": requirements, "summary": summary, "provenance": provenance or {},
                      "files": {name: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                                for name, raw in sorted(normalized.items())}}
        cid = fingerprint(definition)
        doc = {"schema_version": 1, "candidate_id": cid, "definition": definition}
        if len(encoded(doc)) > self.limits.max_metadata_bytes:
            raise KnowledgeError("candidate metadata exceeds size limit")
        with locked(self.directory, self.limits.lock_timeout):
            if provenance.get("source_candidate_id"):
                source = self._candidate(provenance["source_candidate_id"])["definition"]
                if source["domain"] != ctx.domain:
                    raise KnowledgeError("source candidate domain differs")
            marker = self._path("candidates", cid, "knowledge.json")
            if marker.exists():
                self._candidate(cid, materials=True)
                return {"status": "unchanged", "candidate_id": cid}
            if len(list(self._path("candidates").glob("*/knowledge.json"))) >= self.limits.max_candidates:
                raise KnowledgeError("candidate count quota exceeded")
            self._quota(3*len(encoded(doc)) + sum(map(len, normalized.values())))
            self._dirty()
            for name, raw in normalized.items():
                atomic(self._path("candidates", cid, "files", name), raw)
            atomic(marker, doc)
        return {"status": "created", "candidate_id": cid}

    def record(self, context, *, candidate_id, measurement_id, outcome, evidence,
               baseline_us=None, candidate_us=None, model_verdict="unknown", methods=None,
               verified=False, verification=None):
        ctx = Context.parse(context, complete=True)
        self._check_domain(ctx.domain)
        ctx.require_measurement()
        text(measurement_id, "measurement_id")
        if outcome not in OUTCOMES or model_verdict not in VERDICTS or type(verified) is not bool:
            raise KnowledgeError("invalid measurement result")
        if outcome == "passed" and model_verdict != "kept" or model_verdict == "kept" and outcome != "passed":
            raise KnowledgeError("passed requires kept and kept requires passed")
        if not isinstance(evidence, dict) or not evidence:
            raise KnowledgeError("measurement requires evidence")
        if verified and (not isinstance(verification, dict) or not verification):
            raise KnowledgeError("verified measurement requires host verification")
        if not verified and verification:
            raise KnowledgeError("unverified record cannot supply verification")
        for value in (baseline_us, candidate_us):
            if value is not None:
                number(value, "timing")
        if outcome in {"passed", "no_gain"} and (baseline_us is None or candidate_us is None):
            raise KnowledgeError("measurement requires both timings")
        methods = [] if methods is None else methods
        if not isinstance(methods, list):
            raise KnowledgeError("methods requires a list")
        from .methods import MethodCards
        for ref in methods:
            if not isinstance(ref, dict) or set(ref) != {"id", "revision"} or type(ref["revision"]) is not int:
                raise KnowledgeError("method reference requires id/revision")
            if MethodCards(self.root, domain_name=self.domain).get(text(ref["id"], "method_id"), revision=ref["revision"], domain=ctx.domain) is None:
                raise KnowledgeError("method reference not found")
        if len({(ref["id"], ref["revision"]) for ref in methods}) != len(methods):
            raise KnowledgeError("duplicate method reference")
        row = {"identity": ctx.identity, "case": ctx.case, "measurement": ctx.measurement,
               "baseline_us": baseline_us, "candidate_us": candidate_us, "outcome": outcome,
               "model_verdict": model_verdict, "verified": verified, "methods": methods,
               "evidence": evidence}
        if verified:
            row["verification"] = verification
        with locked(self.directory, self.limits.lock_timeout):
            definition = self._candidate(candidate_id, materials=True)["definition"]
            if definition["domain"] != ctx.domain or any(definition["identity"][k] != ctx.identity[k] for k in ("target_id", "framework", "backend")):
                raise KnowledgeError("measurement belongs to another object/domain")
            records = self._records(candidate_id)
            old = records.get(measurement_id)
            if old == row:
                return {"status": "unchanged", "candidate_id": candidate_id, "measurement_id": measurement_id}
            if old:
                # Host evidence is added under verification; original report references remain immutable.
                if verified:
                    row["evidence"] = old["evidence"]
                before, after = dict(old), dict(row)
                for value in (before, after):
                    value.pop("verification", None)
                    value.pop("verified", None)
                if old["verified"] or not verified or before != after:
                    raise KnowledgeError("measurement ID reused with different facts")
            elif len(records) >= self.limits.max_measurements:
                raise KnowledgeError("measurement count quota exceeded")
            records[measurement_id] = row
            payload = {"schema_version": 1, "records": records}
            size = len(encoded(payload))
            if size > self.limits.max_measurement_bytes:
                raise KnowledgeError("measurement file size quota exceeded")
            self._quota(size*2)
            self._dirty()
            atomic(self._path("candidates", candidate_id, "measurements.json"), payload)
        return {"status": "updated" if old else "created", "candidate_id": candidate_id, "measurement_id": measurement_id}

    def search(self, context, limit=5, *, include_analogous=True, expand_analogous=False,
               query="", include_methods=True, cursor=None):
        ctx = Context.parse(context)
        self._check_domain(ctx.domain)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise KnowledgeError("limit must be between 1 and 100")
        if any(type(v) is not bool for v in (include_analogous, expand_analogous, include_methods)):
            raise KnowledgeError("search switches must be boolean")
        with locked(self.directory, self.limits.lock_timeout):
            index = self._index()
        exact, near = [], []
        for cid, item in index["candidates"].items():
            definition = item["definition"]
            source = Context.parse({"domain": definition["domain"], "identity": definition["identity"],
                                    "case": definition["source_case"], "implementation": definition["implementation"]})
            match = compare(ctx, source)
            if not match:
                continue
            samples, history = [], []
            blocked = False
            for mid, record in item["measurements"].items():
                record_ctx = Context(ctx.domain, record["identity"], {}, record["case"], record["measurement"])
                key = comparable_key(ctx)
                comparable = key is not None and key == comparable_key(record_ctx)
                history.append({"measurement_id": mid, **record, "comparable": comparable})
                if comparable and record["verified"]:
                    blocked |= record["outcome"] in {"compile_failure", "precision_failure"}
                    if record["outcome"] in {"passed", "no_gain"}:
                        samples.append(record)
            accepted = [r for r in samples if r["outcome"] == "passed" and r["model_verdict"] == "kept" and r["candidate_us"] < r["baseline_us"]]
            row = {"candidate_id": cid, "domain": ctx.domain, "identity": source.identity,
                   "summary": definition["summary"], "source_case": source.case,
                   "requirements": definition["requirements"], "implementation": source.implementation,
                   "adaptation": adaptation(ctx, source, definition["requirements"]),
                   "measurements": history, "blocked_for_current_case": blocked,
                   "verified_samples": len(samples), "accepted_samples": len(accepted),
                   "median_us": median(r["candidate_us"] for r in accepted) if accepted and not blocked else None, **match}
            (exact if match["match_mode"] == "exact" else near).append(row)
        exact.sort(key=lambda row: row["candidate_id"])
        near.sort(key=lambda row: (row["reference_rank"], row["candidate_id"]))
        use_near = include_analogous and (not exact or expand_analogous)
        rows = near if expand_analogous or not exact else exact
        if (expand_analogous or not exact) and not use_near:
            rows = []
        binding = fingerprint({"context": ctx.as_dict(), "near": bool(expand_analogous or not exact),
                               "generation": [row["candidate_id"] for row in rows], "version": 1})
        offset = 0
        if cursor is not None:
            if not isinstance(cursor, dict) or set(cursor) != {"binding", "last"} or cursor["binding"] != binding:
                raise KnowledgeError("stale or invalid search cursor; restart query")
            ids = [row["candidate_id"] for row in rows]
            if cursor["last"] not in ids:
                raise KnowledgeError("invalid cursor candidate")
            offset = ids.index(cursor["last"])+1
        page = rows[offset:offset+limit]
        more = offset+len(page) < len(rows)
        methods = self._methods(ctx, query, limit) if include_methods else []
        return {"status": "ok" if page or methods else "empty", "domain": ctx.domain,
                "candidates": page if not (expand_analogous or not exact) else [],
                "analogous": page if expand_analogous or not exact else [], "methods": methods,
                "has_more": more, "next_cursor": {"binding": binding, "last": page[-1]["candidate_id"]} if more else None}

    def discover(self, query, observed, *, domain, include_unknown=False, limit=5):
        self._check_domain(domain)
        from .methods import MethodCards
        methods = MethodCards(self.root, domain_name=self.domain).search(query, observed, domain=domain, include_unknown=include_unknown, limit=limit)
        return {"status": "ok" if methods else "empty", "domain": domain, "candidates": [], "analogous": [], "methods": methods}

    def _methods(self, ctx, query, limit):
        observed = {**ctx.identity, **ctx.case}
        dtypes = sorted({t["dtype"] for t in ctx.case.get("inputs", [])})
        if dtypes:
            observed["input_dtypes"] = dtypes
            if len(dtypes) == 1:
                observed["dtype"] = dtypes[0]
        return self.discover(query or ctx.case.get("semantic_id") or ctx.identity["target_id"], observed,
                             domain=ctx.domain, limit=limit)["methods"]

    def materialize(self, context, candidate_id, destination):
        ctx = Context.parse(context)
        self._check_domain(ctx.domain)
        destination = Path(destination).absolute()
        if any(p.is_symlink() for p in (destination, *destination.parents)):
            raise KnowledgeError("destination must not be a symlink")
        destination = destination.resolve()
        if destination == self.root or destination.is_relative_to(self.root):
            raise KnowledgeError("destination must be outside knowledge root")
        with locked(self.directory, self.limits.lock_timeout):
            doc = self._candidate(candidate_id, materials=True)
            if doc["definition"]["domain"] != ctx.domain:
                raise KnowledgeError("candidate belongs to another domain")
            destination.mkdir(parents=True, exist_ok=False)
            try:
                for name in doc["definition"]["files"]:
                    target = inside(destination, destination / name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(self._path("candidates", candidate_id, "files", name).read_bytes())
                return doc
            except Exception:
                shutil.rmtree(destination)
                raise

    def method_evidence(self, domain_name, method_id, revision):
        self._check_domain(domain_name)
        with locked(self.directory, self.limits.lock_timeout):
            index = self._index()
        return [{"candidate_id": cid, "measurement_id": mid, **record}
                for cid, item in index["candidates"].items() if item["definition"]["domain"] == domain_name
                for mid, record in item["measurements"].items()
                if {"id": method_id, "revision": revision} in record.get("methods", [])]

    def prune(self, candidate_ids, *, dry_run=True):
        with locked(self.directory, self.limits.lock_timeout):
            index = self._index()
            referenced = {item["definition"]["provenance"].get("source_candidate_id") for item in index["candidates"].values()}
            for cid in candidate_ids:
                self._candidate(cid, materials=True)
                if self._records(cid) or cid in referenced:
                    raise KnowledgeError("only unmeasured, unreferenced candidates may be pruned")
            if not dry_run:
                self._dirty()
                for cid in set(candidate_ids):
                    shutil.rmtree(self._path("candidates", cid))
        return list(dict.fromkeys(candidate_ids))