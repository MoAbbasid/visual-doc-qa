"""Built-in collections: the WHO Malaysia COVID-19 situation reports (the benchmark corpus) and the example reports.
The fetch, the link finder and the layout fingerprint are copied from the notebook files sitreps_fetch.py and
common.py, with httpx in place of requests."""
import hashlib
import logging
import re
import time
from collections import Counter
from pathlib import Path

import httpx
import pymupdf

from vdqa.ingest.run import DocSpec

log = logging.getLogger("vdqa.ingest")

BUILTINS = {
    "who-sitreps": "WHO Malaysia COVID-19 situation reports",
    "examples": "Example reports (World Bank, DOSM)",
}
LOCAL_SUBDIRS = {"who-sitreps": "sitreps", "examples": "examples"}  # sub-folders of a VDQA_BUILTIN_DIR
FIRST, LAST = 60, 98
EXAMPLE_URLS = {
    "worldbank-malaysia-economic-monitor-oct-2025.pdf": "https://openknowledge.worldbank.org/server/api/core/bitstreams/39e33781-ca7f-4f11-90e9-462364f00077/content",
    "dosm-malaysia-economic-statistics-review-oct-2025.pdf": "https://www.dosm.gov.my/uploads/release-content/file_20260331095028.pdf",
}
BROWSER_HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/124.0 Safari/537.36", "Accept": "application/pdf,*/*;q=0.8"}


def http_get(url: str, headers: dict, timeout: float) -> httpx.Response:
    return httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)


# URLs may contain parentheses, e.g. ".../coronavirus-disease-(covid-19)-situation-reports-in-malaysia/..."
PDF_URL_RE = re.compile(r"""(?:https?:)?/[^"'\s<>]*?\.pdf(?:\?[^"'\s<>]*)?""", re.I)


def find_pdf_href(html):
    """First .pdf link on a WHO sitrep page. Tolerates quotes, escaping and relative paths."""
    import html as _html
    from urllib.parse import unquote
    text = unquote(_html.unescape(html).replace("\\/", "/"))
    cands = []
    for m in PDF_URL_RE.finditer(text):
        url = m.group(0)
        if url.startswith("//"):
            url = "https:" + url
        elif url.startswith("/"):
            url = "https://www.who.int" + url
        elif not url.startswith("http"):
            continue
        low = url.lower()
        if "sitrep" in low or "situation" in low:
            # prefer Malaysia-specific links over other situation reports linked from the page
            cands.append((0 if ("mys" in low or "malaysia" in low) else 1, len(cands), url))
    return min(cands)[2] if cands else None


PAGE = "https://www.who.int/malaysia/internal-publications-detail/covid-19-in-malaysia-situation-report-{n}"
HDR = {"User-Agent": "Mozilla/5.0 (research; portfolio project)"}
_B = ("https://www.who.int/docs/default-source/wpro---documents/countries/malaysia/"
      "coronavirus-disease-(covid-19)-situation-reports-in-malaysia/")
KNOWN = {  # verified by hand on 2026-11-12; used only if the page scrape finds no link
    87: _B + "covid19_sitrep_mys_w36and37.pdf?sfvrsn=befa8faa_3&download=true",
    91: _B + "covid19_sitrep_mys_w-44--45.pdf?sfvrsn=41f01bae_3&download=true",
    92: _B + "covid19_sitrep_mys_w-46--47.pdf?sfvrsn=ee3c5fd7_3&download=true",
}

# States in Table 2 of report 92 (checked by hand). Used to test layout identity.
STATES = ["Malaysia", "Johor", "FT Kuala Lumpur", "Selangor", "FT Putrajaya", "Negeri Sembilan",
          "Pahang", "Perak", "Kedah", "Kelantan", "Melaka", "Perlis", "Pulau Pinang", "Sabah",
          "Sarawak", "Terengganu", "FT Labuan"]


def fingerprint(path):
    doc = pymupdf.open(path)
    pages = []
    for i, page in enumerate(doc):
        t = page.get_text()
        pages.append({
            "page": i + 1,
            "chars": len(t),
            "table1": "Table 1" in t,
            "table2": "Table 2" in t,
            "figure": bool(re.search(r"\bFig(ure)?\.?\s*\d", t)),
            "situational_updates": "Situational updates" in t,
            "epi_summary": "Epidemiological summary" in t,
            "references": "Related references" in t,
            "states_found": sum(s in t for s in STATES) if "Table 2" in t else None,
        })
    first = doc[0].get_text() if len(doc) else ""
    m_end = re.search(r"week ending\s+(\d{1,2}\s+\w+\s+\d{4})", first)
    m_wk = re.search(r"Week\s+(\d+)\s+and\s+(\d+)", first)
    sig = tuple(
        (p["table1"], p["table2"], p["figure"], p["situational_updates"], p["epi_summary"], p["references"])
        for p in pages
    )
    return {
        "n_pages": len(doc),
        "week_ending": m_end.group(1) if m_end else None,
        "weeks": [int(m_wk.group(1)), int(m_wk.group(2))] if m_wk else None,
        "pages": pages,
        "signature": str(sig),
    }


def main_layout(manifest: list[dict]) -> list[dict]:
    """Reports whose layout fingerprint is the most common one, sorted by report number."""
    got = [m for m in manifest if m.get("signature")]
    if not got:
        return []
    main_sig = Counter(m["signature"] for m in got).most_common(1)[0][0]
    return sorted((m for m in got if m["signature"] == main_sig), key=lambda m: m["report"])


def sitrep_label(report: int, week_ending: str | None, page: int) -> str:
    return f"WHO Malaysia COVID-19 Situation Report {report}, week ending {week_ending or 'unknown'} (page {page})"


def _is_pdf(r: httpx.Response) -> bool:
    return r.status_code == 200 and r.content[:4] == b"%PDF"


def _download_sitrep(n: int, path: Path, get) -> str | None:
    try:
        r = get(PAGE.format(n=n), HDR, 30)
        href = find_pdf_href(r.text) if r.status_code == 200 else None
        href = href or KNOWN.get(n)
        if not href:
            return "no PDF link"
        pdf = get(href, HDR, 60)
        if not _is_pdf(pdf):
            return f"HTTP {pdf.status_code}"
        path.write_bytes(pdf.content)
        return None
    except Exception as e:  # record and continue, as in the notebook
        return repr(e)


def sitrep_docs(dest: Path, local_dir: Path | None, get=http_get, progress=None) -> list[DocSpec]:
    """Local PDFs (local_dir/sitreps/sitrep_NNN.pdf) if there are any; else earlier downloads in dest; else who.int."""
    local = sorted((local_dir / "sitreps").glob("sitrep_*.pdf")) if local_dir else []
    files: dict[int, Path] = {int(re.findall(r"\d+", p.stem)[0]): p for p in local}
    if not files:
        dest.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(range(FIRST, LAST + 1)):
            if progress:
                progress.stage("downloading", i + 1, LAST - FIRST + 1)
            path = dest / f"sitrep_{n:03d}.pdf"
            if not path.exists():
                err = _download_sitrep(n, path, get)
                time.sleep(1.0 if get is http_get else 0)  # be polite to who.int
                if err:
                    log.info("sitrep %d: %s", n, err)
                    continue
            files[n] = path
    manifest = [{"report": n, "file": p, **fingerprint(p)} for n, p in sorted(files.items())]
    keep = main_layout(manifest)
    log.info("sitreps: %d files, %d with the main layout", len(manifest), len(keep))
    return [DocSpec(m["file"], f"sit:{m['report']:03d}", f"WHO Malaysia COVID-19 Situation Report {m['report']}",
                    report=m["report"], week_ending=m.get("week_ending")) for m in keep]


def example_docs(dest: Path, local_dir: Path | None, get=http_get, progress=None) -> list[DocSpec]:
    local = sorted((local_dir / "examples").glob("*.pdf")) if local_dir else []
    files = local
    if not files:
        dest.mkdir(parents=True, exist_ok=True)
        for i, (name, url) in enumerate(EXAMPLE_URLS.items()):
            if progress:
                progress.stage("downloading", i + 1, len(EXAMPLE_URLS))
            path = dest / name
            if not path.exists():
                try:
                    r = get(url, BROWSER_HDR, 180)
                    if not _is_pdf(r):
                        log.info("could not download %s: HTTP %s", name, r.status_code)
                        continue
                    path.write_bytes(r.content)
                except Exception as e:
                    log.info("could not download %s: %s", name, type(e).__name__)
                    continue
            files.append(path)
    return [DocSpec(p, f"doc:{i:03d}", p.name) for i, p in enumerate(sorted(files, key=lambda p: p.name))]


def content_version(docs: list[DocSpec]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.pid_prefix):
        h.update(Path(d.pdf_path).read_bytes())
    return h.hexdigest()[:12]
