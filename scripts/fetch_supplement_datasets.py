"""
Supplemental Real Open-Source Football Dataset Fetcher:
  1. FBref Big-5 European Leagues 2024-2025 full player stats CSV (xG, xA, PrgP, PrgC, KP, Tkl, Int, GK stats)
  2. EA Sports FC 25 full player attributes CSV (including Goalkeepers, Potential, Wages)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FBREF_DIR = RAW_DIR / "fbref"
SOFIFA_DIR = RAW_DIR / "sofifa"
FBREF_DIR.mkdir(parents=True, exist_ok=True)
SOFIFA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=120, stream=True)
    r.raise_for_status()
    with dest.open("wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    return {"status": "downloaded", "url": url, "path": str(dest.relative_to(PROJECT_ROOT)), "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}


def fetch_repo_csvs(repo: str, out_dir: Path, prefix: str) -> list[dict]:
    out = []
    r = requests.get(f"https://api.github.com/repos/{repo}", headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return [{"repo": repo, "status": f"http_{r.status_code}"}]
    branch = r.json().get("default_branch", "main")
    tr = requests.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1", headers=HEADERS, timeout=30)
    if tr.status_code != 200:
        return [{"repo": repo, "status": f"tree_http_{tr.status_code}"}]
    for item in tr.json().get("tree", []):
        p = item.get("path", "")
        if item.get("type") == "blob" and p.lower().endswith((".csv", ".csv.gz", ".parquet")):
            raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{p}"
            dest = out_dir / f"{prefix}__{p.replace('/', '__')}"
            try:
                info = download(raw_url, dest)
                info["repo"] = repo
                info["repo_path"] = p
                out.append(info)
                print(f"  OK {repo}/{p}: {info['bytes']:,} bytes")
            except Exception as exc:
                out.append({"repo": repo, "repo_path": p, "status": "error", "error": str(exc)})
                print(f"  FAIL {repo}/{p}: {exc}")
    return out


def main() -> None:
    report = {}
    print("[1/3] Fetching FBref Big-5 2024-2025 full dataset...")
    try:
        info = download(
            "https://raw.githubusercontent.com/Gnordh1/TCC_ML_Precificacao_Jogadores/main/players_data-2024_2025.csv",
            FBREF_DIR / "fbref_big5_2024_2025.csv",
        )
        print(f"  OK fbref_big5_2024_2025.csv: {info['bytes']:,} bytes")
        report["fbref_big5_2024_2025"] = info
    except Exception as exc:
        print(f"  FAIL fbref_big5_2024_2025.csv: {exc}")
        report["fbref_big5_2024_2025"] = {"status": "error", "error": str(exc)}

    print("[2/3] Fetching full EA FC 25 dataset (with Goalkeepers + Potential + Wages)...")
    report["sofifa_prashant"] = fetch_repo_csvs("prashantghimire/sofifa-web-scraper", SOFIFA_DIR, "sofifa_full")

    print("[3/3] Fetching backup EA FC 25 attributes dataset...")
    report["sofifa_inboxpraveen"] = fetch_repo_csvs("inboxpraveen/FIFA-Player-Recomendation", SOFIFA_DIR, "fc25_rec")

    (RAW_DIR / "supplement_manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done!")


if __name__ == "__main__":
    main()
