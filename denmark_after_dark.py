"""DENMARK AFTER DARK — static lighthouse map.

Creates a dark, minimalist portrait map of Denmark with glowing OSM lighthouse
and navigational-light locations. This is a visual map, not a navigation chart.

Install (in your environment):
    pip install requests pandas geopandas matplotlib shapely pyproj

Run:
    python denmark_after_dark.py

Outputs are written to ./denmark_after_dark/:
    denmark_after_dark.png
    denmark_after_dark.pdf
    osm_lighthouse_features.csv
"""

from pathlib import Path
import json
import time
import zipfile

import requests
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import patheffects
from shapely.geometry import Point, box

# ---------------- SETTINGS ----------------

OUT = Path("denmark_after_dark")
OUT.mkdir(exist_ok=True)

# Denmark proper, including Bornholm; not Greenland or the Faroe Islands.
BBOX = (7.8, 54.35, 15.25, 58.15)  # west, south, east, north

# ETRS89 / UTM zone 32N. This is much more suitable for Denmark than Web
# Mercator and keeps distances/shapes locally well behaved.
CRS = "EPSG:25832"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

COUNTRIES_URL = (
    "https://naciscdn.org/naturalearth/10m/cultural/"
    "ne_10m_admin_0_countries.zip"
)

# Near-black palette inspired by the supplied reference.
BACKGROUND = "#03080a"
LAND = "#101719"
COAST = "#354247"
LIGHT = "#fff7df"
TEXT = "#d9dedb"
SUBTEXT = "#78858a"


def say(message):
    print(f"[denmark-after-dark] {message}", flush=True)


def download_file(url, path):
    if path.exists() and path.stat().st_size > 1000:
        return path
    say(f"Downloading {url}")
    response = requests.get(
        url, timeout=180, headers={"User-Agent": "DenmarkAfterDark/1.0"}
    )
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


# ---------------- 1. LIGHTHOUSE / NAVIGATION LIGHT DATA ----------------


def _clean_light_dataframe(df):
    """Normalize, deduplicate and validate cached or freshly fetched OSM rows."""
    required = {"longitude", "latitude"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"Lighthouse CSV is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df = df.dropna(subset=["longitude", "latitude"])
    df = df[
        df.longitude.between(BBOX[0] - 0.2, BBOX[2] + 0.2)
        & df.latitude.between(BBOX[1] - 0.2, BBOX[3] + 0.2)
    ].copy()
    if df.empty:
        raise RuntimeError("The lighthouse CSV contains no valid coordinates in the Denmark map extent.")
    for col in ["osm_type", "osm_id", "name", "seamark_type", "man_made", "tags_json",
                "character", "colour", "group", "period", "sequence", "range",
                "height", "sector_start", "sector_end", "orientation", "category"]:
        if col not in df.columns:
            df[col] = ""
    if df["osm_id"].astype(str).ne("").any():
        df = df.drop_duplicates(["osm_type", "osm_id"], keep="first")
    df["_lon"] = df.longitude.round(5)
    df["_lat"] = df.latitude.round(5)
    df = df.drop_duplicates(["_lon", "_lat"], keep="first").drop(columns=["_lon", "_lat"])
    return df.reset_index(drop=True)


def _parse_overpass_elements(elements):
    records = []
    for element in elements:
        tags = element.get("tags", {})
        if "lon" in element and "lat" in element:
            lon, lat = element["lon"], element["lat"]
        elif "center" in element:
            lon, lat = element["center"]["lon"], element["center"]["lat"]
        else:
            continue
        record = {
            "osm_type": element.get("type"), "osm_id": element.get("id"),
            "name": tags.get("name") or tags.get("seamark:name") or "Unnamed light",
            "longitude": float(lon), "latitude": float(lat),
            "seamark_type": tags.get("seamark:type", ""),
            "man_made": tags.get("man_made", ""),
            "tags_json": json.dumps(tags, ensure_ascii=False),
        }
        for field in ["character", "colour", "group", "period", "sequence", "range",
                      "height", "sector_start", "sector_end", "orientation", "category"]:
            record[field] = (tags.get(f"seamark:light:1:{field}")
                             or tags.get(f"seamark:light:{field}") or "")
        records.append(record)
    return records


def fetch_osm_lights():
    """Use a saved CSV first; otherwise query Overpass in smaller tiles.

    A tiled query is substantially less demanding than one large Denmark-wide
    request. Successful tiles are saved immediately so an interrupted run can
    resume without discarding already downloaded features.
    """
    csv_path = OUT / "osm_lighthouse_features.csv"
    cache_candidates = [csv_path, Path.cwd() / "osm_lighthouse_features.csv"]
    for cache in cache_candidates:
        if cache.exists() and cache.stat().st_size > 100:
            say(f"Using existing lighthouse data: {cache}")
            return _clean_light_dataframe(pd.read_csv(cache))

    say("No cached lighthouse CSV found; querying Overpass in smaller map tiles...")
    headers = {
        "User-Agent": "DenmarkAfterDark/1.1 (static educational mapping project)",
        "Accept": "application/json",
    }
    west, south, east, north = BBOX
    # 4 x 4 small tiles, including Bornholm. Smaller requests reduce server load.
    nx, ny = 4, 4
    lon_edges = [west + (east - west) * i / nx for i in range(nx + 1)]
    lat_edges = [south + (north - south) * j / ny for j in range(ny + 1)]
    all_records = {}
    failed_tiles = []
    partial_path = OUT / "osm_lighthouse_partial.csv"

    for iy in range(ny):
        for ix in range(nx):
            tile = (lon_edges[ix], lat_edges[iy], lon_edges[ix + 1], lat_edges[iy + 1])
            w, s, e, n = tile
            query = f"""
            [out:json][timeout:90];
            (
              nwr["man_made"~"^(lighthouse|beacon)$"]({s},{w},{n},{e});
              nwr["seamark:type"~"^(light|light_major|light_minor|beacon)$"]({s},{w},{n},{e});
              nwr["seamark:light:character"]({s},{w},{n},{e});
            );
            out center tags;
            """
            tile_ok = False
            last_error = None
            # Rotate endpoints and limit retries; avoid spending 20+ minutes on one tile.
            for attempt in range(2):
                endpoint = OVERPASS_URLS[(iy * nx + ix + attempt) % len(OVERPASS_URLS)]
                try:
                    say(f"Tile {iy * nx + ix + 1}/{nx * ny}: {endpoint} (attempt {attempt + 1}/2)")
                    response = requests.post(endpoint, data={"data": query}, timeout=(20, 130), headers=headers)
                    response.raise_for_status()
                    for record in _parse_overpass_elements(response.json().get("elements", [])):
                        key = (record["osm_type"], record["osm_id"])
                        all_records[key] = record
                    tile_ok = True
                    # Persist partial progress after each successful tile.
                    if all_records:
                        pd.DataFrame(all_records.values()).to_csv(partial_path, index=False)
                    break
                except (requests.RequestException, ValueError) as exc:
                    last_error = exc
                    say(f"Tile request failed: {exc}")
                    time.sleep(3)
            if not tile_ok:
                failed_tiles.append((ix + 1, iy + 1, str(last_error)))

    if not all_records:
        # If a previous interrupted tiled run left partial data, make use of it.
        if partial_path.exists() and partial_path.stat().st_size > 100:
            say(f"Using previously saved partial download: {partial_path}")
            return _clean_light_dataframe(pd.read_csv(partial_path))
        raise RuntimeError(
            "Overpass is currently unavailable and no cached lighthouse CSV exists. "
            "Please wait and rerun; the map rendering itself is not the problem."
        )

    df = _clean_light_dataframe(pd.DataFrame(all_records.values()))
    df.to_csv(csv_path, index=False)
    say(f"Saved {len(df)} unique OSM light features to {csv_path}")
    if failed_tiles:
        say(f"WARNING: {len(failed_tiles)} of {nx * ny} tiles could not be downloaded. "
            f"The map may have gaps; rerun later to fill them.")
        say("Failed tile indices (column, row): " + ", ".join(f"({x},{y})" for x, y, _ in failed_tiles))
    else:
        say("All geographic tiles downloaded successfully.")
    return df


# ---------------- 2. DENMARK-ONLY LAND SHAPE ----------------


def load_denmark():
    """Load the Denmark country polygon, not every land area in the bbox.

    The previous Natural Earth land-mask approach clipped all land inside the
    rectangle, which included parts of Sweden and Germany. Selecting the
    Denmark admin polygon fixes that visual/geographic problem.
    """
    zip_path = OUT / "ne_10m_admin_0_countries.zip"
    download_file(COUNTRIES_URL, zip_path)

    extract_dir = OUT / "natural_earth_countries"
    extract_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    shp_path = next(extract_dir.glob("*.shp"))
    countries = gpd.read_file(shp_path).to_crs("EPSG:4326")

    name_column = "ADMIN" if "ADMIN" in countries.columns else "NAME"
    denmark = countries[countries[name_column] == "Denmark"].copy()
    if denmark.empty:
        raise RuntimeError("Could not find Denmark in the Natural Earth country data.")

    clip_frame = gpd.GeoDataFrame(geometry=[box(*BBOX)], crs="EPSG:4326")
    denmark = gpd.clip(denmark, clip_frame)
    denmark = denmark.to_crs(CRS)
    return denmark


# ---------------- 3. STATIC CARTOGRAPHIC RENDER ----------------


def render_map(denmark, lights):
    # Project all light coordinates into the same local metric CRS as the land.
    light_gdf = gpd.GeoDataFrame(
        lights.copy(),
        geometry=[Point(xy) for xy in zip(lights.longitude, lights.latitude)],
        crs="EPSG:4326",
    ).to_crs(CRS)

    # Keep only points within/very near the Danish polygon. A small buffer
    # retains mapped offshore lights just beyond the coastline.
    country_area = denmark.geometry.union_all()
    near_coast = country_area.buffer(18000)
    light_gdf = light_gdf[light_gdf.geometry.intersects(near_coast)].copy()
    if light_gdf.empty:
        raise RuntimeError("No OSM light features fall within the Denmark map extent.")

    minx, miny, maxx, maxy = denmark.total_bounds
    pad_x = (maxx - minx) * 0.08
    pad_y = (maxy - miny) * 0.06

    # Portrait composition, with the map on the left and restrained heading
    # on the right, similar to the supplied visual reference.
    fig = plt.figure(figsize=(8.2, 9.4), facecolor=BACKGROUND)
    ax = fig.add_axes([0.025, 0.045, 0.72, 0.91])
    ax.set_facecolor(BACKGROUND)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.axis("off")

    # Subtle land silhouette and crisp but understated coastline.
    denmark.plot(
        ax=ax, color=LAND, edgecolor=COAST, linewidth=0.48,
        antialiased=True, zorder=1,
    )

    x = light_gdf.geometry.x.to_numpy()
    y = light_gdf.geometry.y.to_numpy()

    # Multiple soft scatter layers create a luminous point rather than a ray.
    ax.scatter(x, y, s=100, c="#d9eff0", alpha=0.045, linewidths=0, zorder=4)
    ax.scatter(x, y, s=48, c="#e9f5f2", alpha=0.10, linewidths=0, zorder=5)
    ax.scatter(x, y, s=18, c="#f5fbf5", alpha=0.34, linewidths=0, zorder=6)
    ax.scatter(
        x, y, s=4.2, c=LIGHT, alpha=0.98, linewidths=0,
        edgecolors="none", zorder=7,
    )

    # Tiny variation in glow intensity makes the lights feel less mechanical.
    # Every mapped feature remains a visible point.

    title = fig.text(
        0.765, 0.565, "DENMARK",
        color=TEXT, fontsize=10, family="DejaVu Sans Mono",
        weight="normal", ha="left", va="center",
    )
    title.set_path_effects([patheffects.withStroke(linewidth=0.5, foreground=TEXT)])
    fig.text(
        0.768, 0.535, "L I G H T H O U S E S",
        color=SUBTEXT, fontsize=5.8, family="DejaVu Sans Mono",
        ha="left", va="center",
    )
    fig.text(
        0.765, 0.035, "OPENSTREETMAP DATA",
        color="#59666b", fontsize=4.8, family="DejaVu Sans Mono",
        ha="left", va="bottom",
    )

    png_path = OUT / "denmark_after_dark.png"
    pdf_path = OUT / "denmark_after_dark.pdf"
    fig.savefig(png_path, dpi=320, facecolor=BACKGROUND, bbox_inches=None, pad_inches=0)
    fig.savefig(pdf_path, facecolor=BACKGROUND, bbox_inches=None, pad_inches=0)
    plt.close(fig)

    say(f"Saved static map: {png_path}")
    say(f"Saved print-ready map: {pdf_path}")
    say(f"Features plotted: {len(light_gdf)}")
    say("Note: OSM coverage is community-mapped and may omit real-world lights.")


def main():
    say("Starting static Denmark After Dark map")
    lights = fetch_osm_lights()
    denmark = load_denmark()
    render_map(denmark, lights)
    say("Finished. No video or DEM download is required.")


if __name__ == "__main__":
    main()
