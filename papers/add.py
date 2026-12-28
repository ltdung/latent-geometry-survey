"""Add a paper to papers.bib and rebuild the reading list.

    python papers/add.py 2405.07987 --topic alignment --note "Why it matters."
    python papers/add.py 10.1109/TPAMI.2013.50 --topic surveys

Takes an arXiv identifier or a DOI. Only that identifier is sent to arxiv.org or doi.org.
"""
import argparse, re, subprocess, sys, urllib.request, xml.etree.ElementTree as ET
from bibtools import BIB, HERE, dump_entry, load, parse, plain
from build import TOPICS, arxiv_id

def get(url, accept=None):
    headers = {"User-Agent": "paper-list-updater"}
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        return r.read().decode("utf8")

def from_arxiv(ident):
    a = "{http://www.w3.org/2005/Atom}"
    item = ET.fromstring(get("https://export.arxiv.org/api/query?id_list=" + ident)).find(a + "entry")
    if item is None or item.find(a + "published") is None:
        sys.exit("arXiv has no record for " + ident)
    authors = [n.findtext(a + "name") for n in item.findall(a + "author")]
    year = item.findtext(a + "published")[:4]
    title = " ".join(item.findtext(a + "title").split())
    word = re.sub(r"[^a-z]", "", title.split()[0].lower())
    key = re.sub(r"[^a-z]", "", authors[0].split()[-1].lower()) + year + word
    return {"type": "misc", "key": key, "author": " and ".join(authors), "title": title,
            "howpublished": "arXiv:" + ident, "year": year}

def from_doi(doi):
    found = parse(get("https://doi.org/" + doi, accept="application/x-bibtex"))
    if not found:
        sys.exit("No BibTeX record for " + doi)
    entry = found[0]
    entry["doi"] = doi
    entry.pop("url", None)
    return entry

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("identifier")
    p.add_argument("--topic", default="unsorted", choices=[t for t, _ in TOPICS])
    p.add_argument("--note", help="one line on why the paper matters here")
    args = p.parse_args()
    ident = re.sub(r"^(https?://(arxiv\.org/(abs|pdf)/|doi\.org/)|arXiv:)", "", args.identifier.strip())
    is_doi = ident.startswith("10.")
    ident = ident if is_doi else re.sub(r"(v\d+)?(\.pdf)?$", "", ident)
    entry = (from_doi if is_doi else from_arxiv)(ident)
    title = lambda e: re.sub(r"[^a-z0-9]", "", plain(e.get("title", "")).lower())
    for old in load():
        if title(old) == title(entry) or (not is_doi and arxiv_id(old) == ident):
            sys.exit(f"Already listed as {old['key']}")
    keys = {e["key"] for e in load()}
    while entry["key"] in keys:
        entry["key"] += "x"
    entry["keywords"] = args.topic
    if args.note:
        entry["annote"] = args.note
    with BIB.open("a", encoding="utf8", newline="\n") as f:
        f.write("\n" + dump_entry(entry))
    subprocess.run([sys.executable, str(HERE / "build.py")], check=True)
    print("added", entry["key"], "- please check the record in papers.bib")

if __name__ == "__main__":
    main()
