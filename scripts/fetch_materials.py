#!/usr/bin/env python3
"""Download 8 CC0 2K photogrammetry PBR material sets from Poly Haven into assets/materials/."""

import json
import os
import urllib.request
from pathlib import Path

API_BASE = "https://api.polyhaven.com/files"
USER_AGENT = "verugeng-material-fetcher/1.0"
RESOLUTION = "2k"
ROOT = Path("assets/materials")

LAYER_ASSETS = {
    "0_granite": "rock_face_03",
    "1_tundra": "aerial_grass_rock",
    "2_scree": "rocks_ground_02",
    "3_bark": "pine_bark",
    "4_forest_floor": "forrest_ground_01",
    "5_snow": "snow_02",
    "6_slate": "coast_sand_rocks_02",
    "7_heather": "brown_mud_leaves_01",
}

MAP_SLOTS = [
    ("Diffuse", "diff"),
    ("nor_gl", "nor_gl"),
    ("Rough", "rough"),
    ("AO", "ao"),
    ("Displacement", "disp"),
]


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def main() -> None:
    for layer_dir, asset_id in LAYER_ASSETS.items():
        out_dir = ROOT / layer_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{layer_dir}] fetching metadata for '{asset_id}'...")
        data = fetch_json(f"{API_BASE}/{asset_id}")
        for api_key, slot_name in MAP_SLOTS:
            res_dict = data.get(api_key, {}).get(RESOLUTION, {})
            fmt = "jpg" if "jpg" in res_dict else ("png" if "png" in res_dict else None)
            if fmt is None:
                print(f"  WARN: {asset_id} missing {api_key} @ {RESOLUTION}")
                continue
            dest = out_dir / f"{slot_name}.{fmt}"
            if dest.exists() and dest.stat().st_size > 0:
                print(f"  skip {dest} (already exists)")
                continue
            url = res_dict[fmt]["url"]
            size_kb = res_dict[fmt].get("size", 0) // 1024
            print(f"  downloading {dest} ({size_kb} KiB)...")
            download_file(url, dest)
    print("Done.")


if __name__ == "__main__":
    main()
