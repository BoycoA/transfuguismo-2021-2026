#!/usr/bin/env python3
"""
Peruvian congressional attendance extractor.

Reads PDF attendance sheets (scanned images, two formats) using macOS Vision OCR
and produces a congress_member × session_date CSV where each cell is the
parliamentary group of that member on that date.

Format 1: Three-column layout — GROUP LAST, FIRST STATUS per entry.
Format 2: Two-half table — each half has GROUP | NAME | STATUS columns.
          Parsed by column-strip OCR to avoid missing STATUS cells.
"""
from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

import unicodedata

import pandas as pd
import pypdfium2 as pdfium
from Foundation import NSData
from rapidfuzz import fuzz, process
import Vision

# ── Constants ────────────────────────────────────────────────────────────────

MONTH_MAP = {
    "enero": "01", "febrero": "02", "marzo": "03", "abril": "04",
    "mayo": "05", "junio": "06", "julio": "07", "agosto": "08",
    "septiembre": "09", "octubre": "10", "noviembre": "11", "diciembre": "12",
}

STATUS_CODES = {"PRE", "P", "AUS", "LO", "LE", "LP", "PKD"}

BASE_GROUPS = {
    "AP", "APP", "DD", "FA", "FP", "FREPAP",
    "NA", "NC", "PM", "PP", "SP", "UPP",
}

# Vision y=0 is bottom.  Ignore observations below this (footer/stamps area).
Y_MIN = 0.12

OCR_DPI = 250


# ── Input loading ─────────────────────────────────────────────────────────────

def _normalize_str(s: str) -> str:
    """Uppercase, strip accents, remove punctuation for robust fuzzy matching."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^A-Z0-9 ]", " ", s.upper())
    return re.sub(r" +", " ", s).strip()


def load_inputs(path: Path) -> tuple[list[str], list[str], set[str]]:
    """
    Return (member_names_original, member_names_normalized, group_acronyms).

    Handles two CSV layouts:
      - 'member,,group'  (first_trial/inputs.csv — group in column 2)
      - 'member,group'   (2021-2026/Book2.csv — group in column 1)

    Tries UTF-8 first, falls back to mac_roman (handles ñ, ü etc. from
    Excel/Numbers exports on macOS).
    """
    members_orig: list[str] = []
    groups: set[str] = set()

    for enc in ("utf-8", "mac_roman", "latin-1"):
        try:
            rows = []
            with open(path, newline="", encoding=enc) as f:
                rows = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue

    if not rows:
        raise ValueError(f"Could not decode {path}")

    header, data = rows[0], rows[1:]

    # Detect group column: column 1 if it looks like acronyms, else column 2
    sample_col1 = [r[1].strip() for r in data if len(r) > 1 and r[1].strip()]
    group_col = 1 if sample_col1 and all(len(g) <= 10 and g == g.upper() for g in sample_col1[:5]) else 2

    for row in data:
        if row and row[0].strip():
            members_orig.append(row[0].strip())
        if len(row) > group_col and row[group_col].strip():
            groups.add(row[group_col].strip())

    members_norm = [_normalize_str(m) for m in members_orig]
    return members_orig, members_norm, groups


# ── Date helpers ──────────────────────────────────────────────────────────────

def _date_from_text(text: str) -> str | None:
    m = re.search(r"(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})", text, re.IGNORECASE)
    if not m:
        return None
    day, month_str, year = m.group(1), m.group(2).lower(), m.group(3)
    month = MONTH_MAP.get(month_str)
    return f"{year}-{month}-{int(day):02d}" if month else None


def _date_from_filename(path: Path) -> str | None:
    m = re.search(r"(\d{2})-(\d{2})-(\d{2,4})", path.stem)
    if not m:
        return None
    day, month, year = m.groups()
    if len(year) == 2:
        year = "20" + year
    return f"{year}-{month}-{day}"


# ── OCR helpers ───────────────────────────────────────────────────────────────

def _render_page(pdf_path: Path, page_num: int = 0, dpi: int = OCR_DPI):
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[page_num]
    return page.render(scale=dpi / 72, rotation=0).to_pil()


def _ocr_image(img, lang: str = "es-ES") -> list[tuple[str, float, float]]:
    """
    OCR a PIL image with macOS Vision.
    Returns (text, x_center, y_center) in normalised [0,1] coords.
    Vision: x=0 left, y=0 bottom.
    """
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    nsdata = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(True)
    req.setRecognitionLanguages_([lang])
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(nsdata, {})
    handler.performRequests_error_([req], None)
    items = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        text = cands[0].string()
        bbox = obs.boundingBox()
        x = bbox.origin.x + bbox.size.width / 2
        y = bbox.origin.y + bbox.size.height / 2
        items.append((text, x, y))
    return items


def ocr_full_page(pdf_path: Path, page_num: int = 0) -> list[tuple[str, float, float]]:
    """OCR entire page; returns sorted (top→bottom, left→right)."""
    img = _render_page(pdf_path, page_num)
    items = _ocr_image(img)
    return sorted(items, key=lambda t: (-t[2], t[1]))


def ocr_strip(
    img,
    x0f: float,
    x1f: float,
    y0f: float = 0.14,
    y1f: float = 0.86,
) -> list[tuple[str, float, float]]:
    """
    OCR a fractional column-strip of `img` (fractions from top-left).
    Returns (text, full_page_x, full_page_y_vision) mapped back to page coords.
    """
    w, h = img.size
    crop = img.crop((int(x0f * w), int(y0f * h), int(x1f * w), int(y1f * h)))
    items_local = _ocr_image(crop)
    # Map local Vision coords → full-page coords
    result = []
    for text, lx, ly in items_local:
        px = x0f + lx * (x1f - x0f)
        # ly: Vision y=0 bottom of crop → convert to image-top-origin, then to page, then back to Vision
        ly_img_top = 1 - ly                        # 0=top within crop
        py_img_top = y0f + ly_img_top * (y1f - y0f)  # 0=top within page
        py = 1 - py_img_top                        # Vision y (0=bottom of page)
        result.append((text, px, py))
    return result


# ── Row clustering ────────────────────────────────────────────────────────────

def cluster_into_rows(
    items: list[tuple[str, float, float]],
    y_tol: float = 0.010,
    y_min: float = Y_MIN,
) -> list[list[tuple[str, float, float]]]:
    """
    Group OCR observations into visual rows (similar y), sorted left→right.
    Discards observations below y_min (footer/stamps).
    """
    filtered = [(t, x, y) for t, x, y in items if y >= y_min]
    if not filtered:
        return []
    by_y = sorted(filtered, key=lambda t: -t[2])
    rows = []
    current = [by_y[0]]
    row_y = by_y[0][2]
    for item in by_y[1:]:
        y = item[2]
        if abs(y - row_y) <= y_tol:
            current.append(item)
            row_y = sum(i[2] for i in current) / len(current)
        else:
            rows.append(sorted(current, key=lambda t: t[1]))
            current = [item]
            row_y = y
    if current:
        rows.append(sorted(current, key=lambda t: t[1]))
    return rows


# ── Text classification helpers ───────────────────────────────────────────────

def _fuzzy_group(text: str, known_groups: set[str]) -> str | None:
    if len(text) > 8 or " " in text:
        return None
    result = process.extractOne(text, known_groups, scorer=fuzz.ratio)
    return result[0] if result and result[1] >= 85 else None


def _clean(text: str) -> str:
    return re.sub(r"^[|\[\]\s]+", "", text).strip()


_GROUP_PATTERN = re.compile(r"^[A-ZÁÉÍÓÚÜÑ]{1,6}(?:-[A-ZÁÉÍÓÚÜÑ0-9]{1,5}){0,2}$")


def _looks_like_group(text: str) -> bool:
    """
    Heuristic for unknown group acronyms: short uppercase-only token,
    optionally with a hyphen (e.g. 'HYD', 'BDP', 'AP-PIS', 'L25A').
    Anything with a space is a name fragment, not a group.
    """
    return bool(_GROUP_PATTERN.match(text)) and 2 <= len(text) <= 10


def classify(text: str, known_groups: set[str]) -> tuple[str, str]:
    """
    Returns (kind, value): 'group', 'status', 'name', or 'skip'.
    Also returns 'group+name' when an observation merges both.
    """
    text = text.strip()
    clean = _clean(text)
    if not clean or clean.isdigit():
        return "skip", ""
    upper = clean.upper()
    if upper in STATUS_CODES:
        return "status", upper
    if upper in known_groups:
        return "group", upper
    for g in sorted(known_groups, key=len, reverse=True):
        if upper.startswith(g + " "):
            return "group+name", (g, clean[len(g):].strip())
    fuzzy = _fuzzy_group(upper, known_groups)
    if fuzzy:
        return "group", fuzzy
    # Unknown acronym that structurally looks like a parliamentary group
    if _looks_like_group(upper):
        return "group", upper
    return "name", clean


# ── Name normalisation ────────────────────────────────────────────────────────

def normalize_name(
    raw: str,
    members_norm: list[str],
    members_orig: list[str],
    threshold: int = 72,
) -> str | None:
    """Return canonical member name or None if no match above threshold."""
    result = process.extractOne(
        _normalize_str(raw), members_norm, scorer=fuzz.token_set_ratio
    )
    if result and result[1] >= threshold:
        return members_orig[members_norm.index(result[0])]
    return None


# ── Format detection & dynamic column discovery ───────────────────────────────

def is_format2(full_page_items: list[tuple[str, float, float]], known_groups: set[str]) -> bool:
    """
    Format 2 (numbered table) always has a column header row near the top of the
    data area containing 'GRUPO' or 'PARLAMENTARIO' at y > 0.82.
    Format 1 (three-column text) never does — its only 'GRUPO' is in the summary
    legend near the bottom of the page (y ≈ 0.30).
    """
    return any(
        "GRUPO" in t.upper() or "PARLAMENTARIO" in t.upper()
        for t, x, y in full_page_items
        if y > 0.82
    )


def detect_columns(full_page_items: list[tuple[str, float, float]]) -> dict:
    """
    Detect Format 2 column x-positions by locating the column-header row
    (the row containing 'GRUPO'/'PARLAMENTARIO' near the top of the page).

    Anchors to that row's y-level so spurious 'ASISTENCIA' observations
    in the session-info header (which sit higher on the page) are ignored.

    Returns {'left': {group_x, name_x, status_x}, 'right': {...}}.
    Falls back to sensible defaults if detection fails.
    """
    DEFAULTS = {
        "left":  {"group_x": 0.22, "name_x": 0.31, "status_x": 0.47},
        "right": {"group_x": 0.56, "name_x": 0.67, "status_x": 0.79},
    }

    # Find the column-header row: highest GRUPO/PARLAMENTARIO in the data-header zone
    grupo_items = [
        (t, x, y) for t, x, y in full_page_items
        if y > 0.82 and ("GRUPO" in t.upper() or "PARLAMENTARIO" in t.upper())
    ]
    if not grupo_items:
        return DEFAULTS

    # Anchor y = highest such observation (closest to top)
    anchor_y = max(y for _, _, y in grupo_items)

    # Collect ALL column-header observations within ±0.025 of the anchor y
    header_zone = [
        (t, x, y) for t, x, y in full_page_items
        if abs(y - anchor_y) <= 0.025
        and any(k in t.upper() for k in ("GRUPO", "PARLAMENTARIO", "CONGRESISTA", "ASISTENCIA"))
    ]

    def xs_for(keyword, half):
        side = (lambda x: x < 0.5) if half == "left" else (lambda x: x >= 0.5)
        return [x for t, x, y in header_zone if keyword in t.upper() and side(x)]

    cols = {}
    for half in ("left", "right"):
        gxs = xs_for("GRUPO", half) or xs_for("PARLAMENTARIO", half)
        nxs = xs_for("CONGRESISTA", half)
        axs = xs_for("ASISTENCIA", half)
        if gxs and nxs:
            cols[half] = {
                "group_x":  sum(gxs) / len(gxs),
                "name_x":   sum(nxs) / len(nxs),
                "status_x": sum(axs) / len(axs) if axs else DEFAULTS[half]["status_x"],
            }
        else:
            cols[half] = DEFAULTS[half]

    return cols


def _col_strips(cols: dict) -> list[tuple[float, float]]:
    """
    Build four OCR strip (x0, x1) definitions from detected column positions.
    Returns: [left_group_strip, left_name_strip, right_group_strip, right_name_strip]
    """
    strips = []
    for half in ("left", "right"):
        c = cols[half]
        gx, sx = c["group_x"], c["status_x"]
        # Narrow strip centred on group column — keeps Vision from merging group+name
        strips.append((max(0.0, gx - 0.05), min(1.0, gx + 0.07)))
        # Wide strip from just past group column through status column
        strips.append((max(0.0, gx + 0.03), min(1.0, sx + 0.05)))
    return strips


def _col_bands(cols: dict) -> tuple[tuple, tuple, tuple, tuple]:
    """
    Return (l_group_band, l_name_band, r_group_band, r_name_band) as (x_lo, x_hi) tuples.
    Name band extends from just past the group column to just past the status column,
    so names are captured regardless of their exact x position.
    """
    bands = []
    for half in ("left", "right"):
        c = cols[half]
        gx, sx = c["group_x"], c["status_x"]
        bands.append((max(0.0, gx - 0.05), min(1.0, gx + 0.08)))   # group band
        bands.append((max(0.0, gx + 0.04), min(1.0, sx + 0.02)))   # name band
    return tuple(bands)


# ── Format 1 parser: state machine on full-page OCR ──────────────────────────

def _extract_entries_state_machine(
    items: list[tuple[str, float, float]],
    known_groups: set[str],
) -> list[tuple[str, str]]:
    rows = cluster_into_rows(items)
    entries: list[tuple[str, str]] = []
    current_group: str | None = None
    name_parts: list[str] = []

    def flush():
        nonlocal current_group, name_parts
        if current_group and name_parts:
            entries.append((current_group, " ".join(name_parts)))
        current_group = None
        name_parts = []

    for row in rows:
        for text, x, y in row:
            kind, value = classify(text, known_groups)
            if kind == "group":
                flush()
                current_group = value
            elif kind == "group+name":
                flush()
                g, name_part = value
                current_group = g
                if name_part:
                    name_parts.append(name_part)
            elif kind == "status":
                flush()
            elif kind == "name" and current_group is not None:
                name_parts.append(value)

    flush()
    return entries


def parse_format1(
    path: Path,
    members_norm: list[str],
    members_orig: list[str],
    known_groups: set[str],
) -> list[dict]:
    all_items: list[tuple[str, float, float]] = []
    all_texts: list[str] = []
    doc = pdfium.PdfDocument(str(path))
    for p in range(len(doc)):
        items = ocr_full_page(path, p)
        all_items.extend(items)
        all_texts.extend(t for t, _, _ in items)

    date_str = _date_from_text("\n".join(all_texts)) or _date_from_filename(path)
    raw_entries = _extract_entries_state_machine(all_items, known_groups)

    records = []
    for g, name in raw_entries:
        canonical = normalize_name(name, members_norm, members_orig)
        if canonical:
            records.append({"name": canonical, "group": g, "date": date_str})
    return records


# ── Format 2 parser: column-strip OCR ────────────────────────────────────────

def _group_from_band(
    row: list[tuple[str, float, float]],
    x_lo: float,
    x_hi: float,
    known_groups: set[str],
) -> str | None:
    for text, x, y in sorted(row, key=lambda i: i[1]):
        if not (x_lo <= x <= x_hi):
            continue
        clean = _clean(text).upper()
        if clean in known_groups:
            return clean
        # Handle 'GROUP NAME' merged in group column
        for g in sorted(known_groups, key=len, reverse=True):
            if clean.startswith(g + " ") or clean.startswith(g + "\n"):
                return g
        fuzzy = _fuzzy_group(clean, known_groups)
        if fuzzy:
            return fuzzy
    return None


def _name_from_band(
    row: list[tuple[str, float, float]],
    x_lo: float,
    x_hi: float,
    known_groups: set[str],
) -> str | None:
    parts = []
    for text, x, y in sorted(row, key=lambda i: i[1]):
        if not (x_lo <= x <= x_hi):
            continue
        clean = _clean(text).strip()
        upper = clean.upper()
        if not clean or clean.isdigit() or upper in STATUS_CODES or upper in known_groups:
            continue
        # Strip a leading group acronym if merged
        for g in sorted(known_groups, key=len, reverse=True):
            if upper.startswith(g + " "):
                clean = clean[len(g):].strip()
                break
        if clean:
            parts.append(clean)
    return " ".join(parts) if parts else None


def parse_format2(
    path: Path,
    members_norm: list[str],
    members_orig: list[str],
    known_groups: set[str],
    full_items: list[tuple[str, float, float]] | None = None,
) -> list[dict]:
    img = _render_page(path)

    if full_items is None:
        full_items = ocr_full_page(path, 0)
    date_str = (
        _date_from_text(" ".join(t for t, _, _ in full_items))
        or _date_from_filename(path)
    )

    # Detect column positions dynamically from each PDF's header row
    cols = detect_columns(full_items)
    strip_defs = _col_strips(cols)
    lg_band, ln_band, rg_band, rn_band = _col_bands(cols)

    Y0, Y1 = 0.14, 0.86
    all_strip_items: list[tuple[str, float, float]] = []
    for x0, x1 in strip_defs:
        all_strip_items.extend(ocr_strip(img, x0, x1, Y0, Y1))

    data_items = [(t, x, y) for t, x, y in all_strip_items if Y_MIN < y < 0.84]
    rows = cluster_into_rows(data_items, y_tol=0.007)

    records: list[dict] = []
    for row in rows:
        l_group = _group_from_band(row, *lg_band, known_groups)
        l_name  = _name_from_band(row,  *ln_band, known_groups)
        r_group = _group_from_band(row, *rg_band, known_groups)
        r_name  = _name_from_band(row,  *rn_band, known_groups)

        for group, name in [(l_group, l_name), (r_group, r_name)]:
            if not name:
                continue
            canonical = normalize_name(name, members_norm, members_orig)
            if canonical:
                records.append({
                    "name": canonical,
                    "group": group if group else "no_group",
                    "date": date_str,
                })

    return records


# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_pdf(
    pdf_path: Path,
    members_norm: list[str],
    members_orig: list[str],
    known_groups: set[str],
) -> list[dict]:
    full_items = ocr_full_page(pdf_path, 0)
    fmt = 2 if is_format2(full_items, known_groups) else 1
    if fmt == 1:
        return parse_format1(pdf_path, members_norm, members_orig, known_groups)
    else:
        return parse_format2(pdf_path, members_norm, members_orig, known_groups, full_items)


def build_pivot(records: list[dict], all_members: list[str]) -> pd.DataFrame:
    """
    Build a complete member × date matrix.

    Cell values:
      <group code>  — group was read successfully (e.g. "APP", "FP")
      "no_group"          — member detected on this date but group could not be read
      "not_found"          — member not detected on this date (absent or OCR failure)
    """
    df = pd.DataFrame(records)
    dates = sorted(df["date"].dropna().unique())

    # Start fully populated with NF
    pivot = pd.DataFrame("not_found", index=all_members, columns=dates)
    pivot.index.name = "congress_member"
    pivot.columns.name = None

    for _, row in df.iterrows():
        name, date, group = row["name"], row["date"], row["group"]
        if name not in pivot.index or date not in pivot.columns:
            continue
        current = pivot.at[name, date]
        # Real group beats NG; NG beats NF; never downgrade a real group
        if current == "not_found" or (current == "no_group" and group != "no_group"):
            pivot.at[name, date] = group

    return pivot


def run(pdf_dir: Path, inputs_csv: Path, output_path: Path) -> None:
    members_orig, members_norm, extra_groups = load_inputs(inputs_csv)
    known_groups = BASE_GROUPS | extra_groups
    print(f"Reference data: {len(members_orig)} members, {len(known_groups)} groups\n")

    all_records: list[dict] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        print(f"Processing: {pdf_path.name}")
        records = process_pdf(pdf_path, members_norm, members_orig, known_groups)
        date = records[0]["date"] if records else "unknown"
        print(f"  date={date}, records={len(records)}")
        all_records.extend(records)

    if not all_records:
        print("No records extracted.")
        sys.exit(1)

    pivot = build_pivot(all_records, members_orig)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(output_path)

    nf = (pivot == "not_found").sum().sum()
    ng = (pivot == "no_group").sum().sum()
    total = pivot.size
    found = total - nf - ng
    print(f"\nSaved: {pivot.shape[0]} members x {pivot.shape[1]} sessions -> {output_path}")
    print(f"  Group read:  {found}/{total} cells ({100*found//total}%)")
    print(f"  NG (no group read): {ng}")
    print(f"  NF (not found):     {nf}")


if __name__ == "__main__":
    import argparse

    BASE = Path(__file__).parent

    parser = argparse.ArgumentParser(description="Extract congressional attendance from PDFs.")
    parser.add_argument("--pdf-dir",  default=str(BASE / "pdf_files/first_trial"))
    parser.add_argument("--inputs",   default=str(BASE / "pdf_files/first_trial/inputs.csv"))
    parser.add_argument("--output",   default=str(BASE / "output/period_2020-2021.csv"))
    args = parser.parse_args()

    run(
        pdf_dir=Path(args.pdf_dir),
        inputs_csv=Path(args.inputs),
        output_path=Path(args.output),
    )
