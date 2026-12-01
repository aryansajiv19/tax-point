"""Step 1: fetch ITEPA 2003 sections from legislation.gov.uk, chunk by subsection, save chunks.json."""
import json
import ssl
import time
import urllib.request
import xml.etree.ElementTree as ET

import certifi  # python.org builds ship without CA certs

NS = {"l": "http://www.legislation.gov.uk/namespaces/legislation",
      "dct": "http://purl.org/dc/terms/"}
L = "{%s}" % NS["l"]
SSL = ssl.create_default_context(cafile=certifi.where())
BASE = "https://www.legislation.gov.uk/ukpga/2003/1/section/{}/data.xml"

# Core employment-income sections: charge, earnings, expenses, cars, deductions, termination payments.
SECTIONS = [*range(1, 8), *range(62, 73), *range(114, 121), *range(336, 342), *range(401, 404), 406, 413]


def text_of(el):
    """Plain text of an element, skipping footnote markers and amendment annotations."""
    skip = {L + "CommentaryRef", L + "Commentaries", L + "Pnumber"}
    out = []

    def walk(e):
        if e.tag in skip:
            if e.tail:
                out.append(e.tail)
            return
        if e.tag == L + "P3" or e.tag == L + "P4":  # keep (a), (b) labels inline
            out.append(f" ({e.findtext(L + 'Pnumber', '')}) ")
        if e.text:
            out.append(e.text)
        for c in e:
            walk(c)
        if e.tail:
            out.append(e.tail)

    walk(el)
    return " ".join("".join(out).split())


def chunks_for(num):
    url = f"https://www.legislation.gov.uk/ukpga/2003/1/section/{num}"
    with urllib.request.urlopen(BASE.format(num), timeout=30, context=SSL) as r:
        root = ET.fromstring(r.read())
    date = root.findtext(".//dct:valid", "", NS)
    group = root.find(f".//{L}P1group")
    title = text_of(group.find(f"{L}Title")) if group is not None else ""
    p1 = root.find(f".//{L}P1")
    if p1 is None:  # repealed sections have no body
        return []
    subs = p1.findall(f"{L}P1para/{L}P2")
    if not subs:  # section with no numbered subsections: one chunk
        return [dict(citation=f"ITEPA s.{num}", title=title, text=text_of(p1), url=url, date=date)]
    out = []
    for p2 in subs:
        n = "".join(p2.find(L + "Pnumber").itertext()).strip()  # itertext: amended numbers are wrapped in tags
        out.append(dict(citation=f"ITEPA s.{num}({n})", title=title, text=text_of(p2), url=f"{url}/{n}", date=date))
    return out


if __name__ == "__main__":
    chunks = []
    for n in SECTIONS:
        try:
            got = [c for c in chunks_for(n) if c["text"]]
        except Exception as e:  # one bad section shouldn't kill the run
            print(f"s.{n}: FAILED {e}")
            continue
        chunks += got
        print(f"s.{n} {got[0]['title'] if got else '(repealed)'}: {len(got)} chunks")
        time.sleep(0.3)  # be polite to the API
    json.dump(chunks, open("chunks.json", "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(chunks)} chunks from {len(SECTIONS)} sections -> chunks.json")
    assert any(c["citation"] == "ITEPA s.62(2)" for c in chunks), "s.62(2) missing"
    ids = [c["citation"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate citations"
