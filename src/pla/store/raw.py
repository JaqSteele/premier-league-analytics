"""Raw-file cache with a manifest of hashes.

Raw downloads are saved untouched under data/raw/<provider>/ (git-ignored), with
manifest.json recording URL, SHA-256, size and fetch time. A later run re-uses the
cached file instead of downloading again, after checking its hash still matches.
"""

from __future__ import annotations

import json
from pathlib import Path

from pla.ingest.base import Fetcher, RawFile, utc_now_iso


class RawStore:
    def __init__(self, root: Path, provider: str):
        self.dir = root / provider
        self.provider = provider
        self.manifest_path = self.dir / "manifest.json"

    def _manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {}

    def _save_manifest(self, manifest: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

    def get(
        self, season: str, url: str, fetcher: Fetcher, refresh: bool = False
    ) -> tuple[RawFile, bool]:
        """Return (raw_file, downloaded). Downloads only if not cached or refresh=True."""
        manifest = self._manifest()
        path = self.dir / f"{season}.json"
        entry = manifest.get(season)
        if entry and path.exists() and not refresh:
            raw = RawFile(
                self.provider, season, entry["url"], path.read_bytes(), entry["fetched_at_utc"]
            )
            if raw.sha256 != entry["sha256"]:
                raise ValueError(
                    f"cached file {path} no longer matches its manifest hash; use --refresh"
                )
            return raw, False
        raw = RawFile(self.provider, season, url, fetcher(url), utc_now_iso())
        self.dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw.content)
        manifest[season] = {
            "url": url,
            "sha256": raw.sha256,
            "bytes": len(raw.content),
            "fetched_at_utc": raw.fetched_at_utc,
        }
        self._save_manifest(manifest)
        return raw, True
