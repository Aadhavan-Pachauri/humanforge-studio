"""Citation metadata lookup through OpenAlex (explicit user request only)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request


def lookup_doi(doi: str) -> dict:
    value = doi.strip()
    if value.lower().startswith("https://doi.org/"):
        value = value[16:]
    elif value.lower().startswith("http://doi.org/"):
        value = value[15:]
    if not value or len(value) > 300 or any(c.isspace() for c in value):
        raise ValueError("Enter a valid DOI, for example 10.48550/arXiv.1706.03762")
    url = "https://api.openalex.org/works/" + urllib.parse.quote("https://doi.org/" + value, safe="")
    request = urllib.request.Request(url, headers={"User-Agent": "HumanForge/1.0 (citation lookup)"})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            work = json.load(response)
    except OSError as exc:
        raise ValueError(f"Could not retrieve DOI metadata: {exc}") from exc
    authors = []
    for authorship in work.get("authorships", []):
        name = (authorship.get("author") or {}).get("display_name")
        if name:
            authors.append(name)
    source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
    return {
        "authors": authors,
        "year": str(work.get("publication_year") or "n.d."),
        "title": work.get("display_name") or "",
        "source": source,
        "doi_or_url": work.get("doi") or ("https://doi.org/" + value),
    }
