"""Polite link-discovery crawler: find the sub-pages and PDFs behind each portal homepage.

Government homepages are mostly language-selection splash screens; the citizen guidance
(death registration steps, forms B33/CR2/B18, W&OP pensions, fees) lives on sub-pages and PDFs.
This walks each seed site (same host only, robots.txt respected, 1 request/sec, capped pages),
scores every link by civic keywords in English, Sinhala and Tamil, and writes a ranked
candidate list for human review before anything is added to data/sources.csv.

Usage:
  python -m pipeline.discover_links                       # all active seeds in data/sources.csv
  python -m pipeline.discover_links --only REF-07 REF-08  # selected seeds
  python -m pipeline.discover_links --max-pages 60 --out data/discovered_links.csv
"""

import argparse
import csv
from dataclasses import dataclass, field
import heapq
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
import httpx

from pipeline.ingest import USER_AGENT, html_to_clean_markdown, ssl_verify_context

# (pattern, weight) - matched case-insensitively against URL + anchor text
KEYWORDS: List[Tuple[str, float]] = [
    (r"death|deceased|මරණ|இறப்பு|மரண", 3.0),
    (r"sudden death|inquirer|b\s?-?33|b\s?-?18|cr\s?-?2|b\s?-?63", 3.0),
    (r"certificate|සහතික|சான்றிதழ்", 2.0),
    (r"regist|ලියාපදිංචි|பதிவு", 2.0),
    (r"pension|w\s?&\s?op|widow|orphan|විශ්‍රාම|වැන්දඹු|ஓய்வூதிய|விதவை", 2.0),
    (r"form|application|පෝරම|අයදුම්|படிவ|விண்ணப்ப", 2.0),
    (r"citizen.?charter|පුරවැසි ප්‍රඥප්ති|பிரஜைகள் பட்டயம்", 2.0),
    (r"fee|charges|ගාස්තු|கட்டண", 1.5),
    (r"procedure|process|how to|steps|guideline|instruction|ක්‍රියා පටිපාටි|நடைமுறை", 1.5),
    (r"birth|marriage|උප්පැන්න|විවාහ|பிறப்பு|திருமண", 1.0),
    (r"identity card|\bnic\b|හැඳුනුම්පත|அடையாள அட்டை", 1.0),
    (r"service|සේවා|சேவை|download|downloads|circular", 1.0),
    (r"divisional secretar|grama niladhari|ප්‍රාදේශීය ලේකම්|பிரதேச செயலக", 1.0),
]
NEGATIVE = re.compile(
    r"news|gallery|photo|video|tender|procurement|vacanc|career|recruit|event|login|sign-?in|"
    r"facebook|twitter|youtube|instagram|linkedin|whatsapp|mailto:|tel:|javascript:|"
    r"sitemap|privacy|cookie|\.(?:jpg|jpeg|png|gif|svg|zip|docx?|xlsx?|pptx?|mp4|mp3)$",
    re.I,
)
# Language-selection links on splash pages: follow these even without civic keywords
LANG_LINK = re.compile(r"/(?:en|english|si|sinhala|ta|tamil)(?:/|$|\b)|lang=|^(?:english|සිංහල|தமிழ்)$", re.I)
_COMPILED = [(re.compile(p, re.I), w) for p, w in KEYWORDS]


def score_link(url: str, anchor: str) -> Tuple[float, List[str]]:
    hay = f"{url} {anchor}"
    if NEGATIVE.search(hay):
        return -1.0, []
    total, hits = 0.0, []
    for rx, w in _COMPILED:
        m = rx.search(hay)
        if m:
            total += w
            hits.append(m.group(0).lower())
    return total, hits


def detect_language(text: str) -> str:
    si = len(re.findall(r"[඀-෿]", text))
    ta = len(re.findall(r"[஀-௿]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    best = max((si, "si"), (ta, "ta"), (latin, "en"))
    return best[1]


@dataclass
class Candidate:
    seed_id: str
    url: str
    anchor: str
    score: float
    keywords: List[str]
    kind: str  # html | pdf
    depth: int
    found_on: str
    content_chars: Optional[int] = None
    language: str = ""
    title: str = ""


@dataclass(order=True)
class _QueueItem:
    priority: float
    url: str = field(compare=False)
    depth: int = field(compare=False)


class PoliteCrawler:
    def __init__(self, delay_s: float = 1.0):
        self.client = httpx.Client(
            follow_redirects=True,
            timeout=25.0,
            verify=ssl_verify_context(),
            headers={"User-Agent": USER_AGENT},
        )
        self.delay_s = delay_s
        self._robots: Dict[str, Optional[RobotFileParser]] = {}
        self._last_hit: Dict[str, float] = {}

    def allowed(self, url: str) -> bool:
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp: Optional[RobotFileParser] = RobotFileParser()
            try:
                resp = self.client.get(f"{origin}/robots.txt")
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                elif resp.status_code in (401, 403):
                    rp.disallow_all = True
                else:
                    rp = None  # no robots.txt -> allowed
            except httpx.HTTPError:
                rp = None
            self._robots[origin] = rp
        rp = self._robots[origin]
        return rp is None or rp.can_fetch(USER_AGENT, url)

    def get(self, url: str) -> Optional[httpx.Response]:
        host = urlparse(url).netloc
        wait = self.delay_s - (time.monotonic() - self._last_hit.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()
        try:
            return self.client.get(url)
        except httpx.HTTPError as exc:
            print(f"    ! {url}: {type(exc).__name__}")
            return None


def _same_site(url: str, seed_host: str) -> bool:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    return host == seed_host or host.endswith("." + seed_host)


def crawl_seed(crawler: PoliteCrawler, seed_id: str, seed_url: str, max_pages: int, max_depth: int) -> List[Candidate]:
    seed_host = urlparse(seed_url).netloc.lower().removeprefix("www.")
    queue: List[_QueueItem] = [_QueueItem(-100.0, seed_url, 0)]
    queued: Set[str] = {seed_url}
    candidates: Dict[str, Candidate] = {}
    fetched = 0

    while queue and fetched < max_pages:
        item = heapq.heappop(queue)
        url, depth = item.url, item.depth
        if not crawler.allowed(url):
            print(f"    robots.txt disallows {url}")
            continue
        resp = crawler.get(url)
        fetched += 1
        if resp is None or resp.status_code != 200:
            continue
        ctype = resp.headers.get("content-type", "").lower()
        if "html" not in ctype:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        md = html_to_clean_markdown(resp.text)
        if url in candidates:
            candidates[url].content_chars = len(md)
            candidates[url].language = detect_language(md)
            candidates[url].title = (soup.title.get_text(strip=True) if soup.title else "")[:150]

        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(str(resp.url), a["href"].strip()))[0]
            if not link.startswith(("http://", "https://")) or not _same_site(link, seed_host):
                continue
            anchor = " ".join(a.get_text(" ", strip=True).split())[:120]
            score, hits = score_link(link, anchor)
            if score < 0:
                continue
            is_pdf = link.lower().split("?")[0].endswith(".pdf")
            is_lang = bool(LANG_LINK.search(link) or LANG_LINK.search(anchor))
            if score > 0 and link not in candidates:
                candidates[link] = Candidate(
                    seed_id, link, anchor, score, hits, "pdf" if is_pdf else "html", depth + 1, str(resp.url)
                )
            # Follow HTML links that look civic, plus language-selection links off splash pages
            if not is_pdf and link not in queued and depth + 1 <= max_depth and (score > 0 or is_lang):
                queued.add(link)
                heapq.heappush(queue, _QueueItem(-(score + (5 if is_lang and depth == 0 else 0)), link, depth + 1))

    print(f"  {seed_id}: fetched {fetched} pages, {len(candidates)} candidate links")
    return list(candidates.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", default="data/sources.csv")
    parser.add_argument("--only", nargs="*", help="seed ids to crawl (default: all active)")
    parser.add_argument("--max-pages", type=int, default=40, help="max pages fetched per seed site")
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--out", default="data/discovered_links.csv")
    args = parser.parse_args()

    with open(args.sources, encoding="utf-8") as f:
        seeds = [r for r in csv.DictReader(f) if r.get("status", "active") == "active" and r.get("url")]
    if args.only:
        seeds = [r for r in seeds if r["id"] in set(args.only)]

    crawler = PoliteCrawler()
    all_candidates: List[Candidate] = []
    for row in seeds:
        print(f"[DISCOVER] {row['id']} {row['url']}")
        all_candidates.extend(crawl_seed(crawler, row["id"], row["url"], args.max_pages, args.max_depth))

    all_candidates.sort(key=lambda c: (c.seed_id, -c.score))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed_id", "score", "kind", "language", "content_chars", "depth", "keywords", "anchor", "title", "url", "found_on"])
        for c in all_candidates:
            w.writerow([c.seed_id, f"{c.score:.1f}", c.kind, c.language, c.content_chars or "", c.depth,
                        "|".join(c.keywords), c.anchor, c.title, c.url, c.found_on])
    print(f"\nWrote {len(all_candidates)} candidates to {out}")


if __name__ == "__main__":
    main()
