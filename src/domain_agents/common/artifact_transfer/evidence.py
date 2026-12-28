"""Receipt evidence files; one file per transfer attempt."""

from __future__ import annotations

import json
from pathlib import Path
import time
import uuid


def write(evidence_dir, receipt: dict) -> str:
    """Write one immutable receipt and return its path."""
    directory = Path(evidence_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = directory / (
        str(receipt.get("mode") or "transfer") + "-" + stamp + "-" +
        uuid.uuid4().hex[:8] + ".json")
    path.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                               indent=2) + "\n", encoding="utf-8")
    return str(path)
