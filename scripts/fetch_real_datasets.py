"""
Real Open-Source Football Data Acquisition Script (TÜBİTAK 2209-A)
Downloads and caches primary open datasets with provenance tracking:
  1. Transfermarkt relational dataset (dcaribou/transfermarkt-datasets via Cloudflare R2)
     - Covers Big-5 European Leagues + Turkish Süper Lig (TR1) + European competitions
     - Includes players, historical player_valuations, match appearances, clubs, competitions, games, transfers
  2. EA Sports FC 25 / SoFIFA scout attribute dataset (17,737 players, 58 attributes)
  3. FBref Big-5 European Leagues advanced Per-90 stats CSV (via open GitHub mirror)
  4. Understat Big-5 xG / xA / npxG / xGChain / xGBuildup / key_passes JSON (2024 & 2025 seasons)
  5. FBref Süper Lig (and Big-5 fallback) polite rate-limited scraping with caching
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TM_DIR = RAW_DIR / "transfermarkt"
SOFIFA_DIR = RAW_DIR / "sofifa"
FBREF_DIR = RAW_DIR / "fbref"
UNDERSTAT_DIR = RAW_DIR / "understat"

for d in (RAW_DIR, TM_DIR, SOFIFA_DIR, FBREF_DIR, UNDERSTAT_DIR):
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

TM_BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TM_TABLES = [
    "competitions.csv.gz",
    "clubs.csv.gz",
    "players.csv.gz",
    "player_valuations.csv.gz",
    "appearances.csv.gz",
    "games.csv.gz",
    "transfers.csv.gz",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 120) -> dict[str, Any]:
    if dest.exists() and dest.stat().st_size > 100:
        return {
            "status": "cached",
            "url": url,
            "path": str(dest.relative_to(PROJECT_ROOT)),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    resp = requests.get(url, headers=HEADERS, timeout=timeout, stream=True)
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    return {
        "status": "downloaded",
        "url": url,
        "path": str(dest.relative_to(PROJECT_ROOT)),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def fetch_github_repo_csvs(owner_repo: str, out_dir: Path, max_files: int = 10) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    api_url = f"https://api.github.com/repos/{owner_repo}"
    r = requests.get(api_url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return [{"repo": owner_repo, "status": f"http_{r.status_code}"}]
    default_branch = r.json().get("default_branch", "main")
    tree_url = f"https://api.github.com/repos/{owner_repo}/git/trees/{default_branch}?recursive=1"
    tr = requests.get(tree_url, headers=HEADERS, timeout=30)
    if tr.status_code != 200:
        return [{"repo": owner_repo, "status": f"tree_http_{tr.status_code}"}]
    csv_paths = [
        item["path"]
        for item in tr.json().get("tree", [])
        if item.get("type") == "blob" and item.get("path", "").lower().endswith((".csv", ".parquet", ".xlsx"))
    ][:max_files]
    for rel_path in csv_paths:
        raw_url = f"https://raw.githubusercontent.com/{owner_repo}/{default_branch}/{rel_path}"
        safe_name = rel_path.replace("/", "__")
        dest = out_dir / safe_name
        try:
            info = download_file(raw_url, dest)
            info["repo"] = owner_repo
            info["repo_path"] = rel_path
            results.append(info)
            time.sleep(0.5)
        except Exception as exc:
            results.append({"repo": owner_repo, "repo_path": rel_path, "status": "error", "error": str(exc)})
    return results


def fetch_understat_leagues(seasons: list[str] = ["2024", "2025"]) -> list[dict[str, Any]]:
    leagues = {
        "EPL": "ENG-Premier League",
        "La_liga": "ESP-La Liga",
        "Bundesliga": "GER-Bundesliga",
        "Serie_A": "ITA-Serie A",
        "Ligue_1": "FRA-Ligue 1",
    }
    records: list[dict[str, Any]] = []
    all_rows: list[pd.DataFrame] = []
    for season in seasons:
        for slug, league_name in leagues.items():
            url = f"https://understat.com/league/{slug}/{season}"
            try:
                resp = requests.get(url, headers=HEADERS, timeout=30)
                if resp.status_code != 200:
                    records.append({"league": slug, "season": season, "status": f"http_{resp.status_code}"})
                    continue
                m = re.search(r"playersData\s*=\s*JSON\.parse\('([^']+)'\)", resp.text)
                if not m:
                    records.append({"league": slug, "season": season, "status": "regex_not_found"})
                    continue
                decoded = codecs.decode(m.group(1), "unicode_escape")
                data = json.loads(decoded)
                df = pd.DataFrame(data)
                df["understat_league"] = league_name
                df["understat_slug"] = slug
                df["season"] = season
                out_csv = UNDERSTAT_DIR / f"understat_{slug}_{season}.csv"
                df.to_csv(out_csv, index=False)
                all_rows.append(df)
                records.append({
                    "league": slug,
                    "season": season,
                    "status": "ok",
                    "rows": len(df),
                    "path": str(out_csv.relative_to(PROJECT_ROOT)),
                })
                time.sleep(1.0)
            except Exception as exc:
                records.append({"league": slug, "season": season, "status": "error", "error": str(exc)})
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined.to_csv(UNDERSTAT_DIR / "understat_big5_combined.csv", index=False)
    return records


def fetch_fbref_super_lig() -> list[dict[str, Any]]:
    """Polite rate-limited attempt to fetch FBref Süper Lig stats tables (2024-2025 / current)."""
    urls = {
        "superlig_standard": "https://fbref.com/en/comps/26/stats/Super-Lig-Stats",
        "superlig_shooting": "https://fbref.com/en/comps/26/shooting/Super-Lig-Stats",
        "superlig_passing": "https://fbref.com/en/comps/26/passing/Super-Lig-Stats",
        "superlig_defense": "https://fbref.com/en/comps/26/defense/Super-Lig-Stats",
        "superlig_keepers": "https://fbref.com/en/comps/26/keepers/Super-Lig-Stats",
    }
    results: list[dict[str, Any]] = []
    for key, url in urls.items():
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            if resp.status_code != 200:
                results.append({"table": key, "url": url, "status": f"http_{resp.status_code}"})
                time.sleep(2.5)
                continue
            html = resp.text.replace("<!--", "").replace("-->", "")
            tables = pd.read_html(html)
            # Pick the largest player table (>100 rows)
            player_tables = [t for t in tables if len(t) > 100]
            if not player_tables:
                results.append({"table": key, "url": url, "status": "no_player_table"})
            else:
                df = max(player_tables, key=len)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [
                        "_".join([str(c) for c in col if "Unnamed" not in str(c)]).strip("_")
                        for col in df.columns
                    ]
                out_csv = FBREF_DIR / f"{key}.csv"
                df.to_csv(out_csv, index=False)
                results.append({"table": key, "status": "ok", "rows": len(df), "path": str(out_csv.relative_to(PROJECT_ROOT))})
            time.sleep(3.5)
        except Exception as exc:
            results.append({"table": key, "url": url, "status": "error", "error": str(exc)})
            time.sleep(2.0)
    return results


def main() -> None:
    manifest: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {},
    }

    print("[1/5] Downloading Transfermarkt R2 open datasets...")
    tm_results = []
    for fname in TM_TABLES:
        url = f"{TM_BASE}/{fname}"
        dest = TM_DIR / fname
        try:
            info = download_file(url, dest)
            print(f"  OK {fname}: {info['bytes']:,} bytes ({info['status']})")
            tm_results.append(info)
        except Exception as exc:
            print(f"  FAIL {fname}: {exc}")
            tm_results.append({"url": url, "status": "error", "error": str(exc)})
    manifest["sources"]["transfermarkt_r2"] = tm_results

    print("[2/5] Downloading EA FC 25 / SoFIFA attributes from GitHub...")
    sofifa_res = fetch_github_repo_csvs("ONIGIRIIII/FC_25-Hidden-Gem-Player-Analysis", SOFIFA_DIR)
    for item in sofifa_res:
        print(f"  SoFIFA: {item}")
    manifest["sources"]["sofifa_fc25"] = sofifa_res

    print("[3/5] Downloading FBref Big-5 stats from open GitHub repository...")
    fbref_gh = fetch_github_repo_csvs("adhamkhafagy/Football-Players-Stats-Top-5-Leagues-2025", FBREF_DIR)
    for item in fbref_gh:
        print(f"  FBref-GH: {item}")
    manifest["sources"]["fbref_github"] = fbref_gh

    print("[4/5] Fetching Understat Big-5 xG/xA/npxG/xGChain/xGBuildup data...")
    us_res = fetch_understat_leagues(["2024", "2025"])
    for item in us_res:
        print(f"  Understat: {item}")
    manifest["sources"]["understat"] = us_res

    print("[5/5] Checking FBref Super Lig stats (polite rate-limited)...")
    sl_res = fetch_fbref_super_lig()
    for item in sl_res:
        print(f"  FBref-SL: {item}")
    manifest["sources"]["fbref_super_lig"] = sl_res

    manifest_path = RAW_DIR / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Provenance manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
