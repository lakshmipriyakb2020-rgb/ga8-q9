"""
TDS Video Finder — Q9 service.
Finds the moment in TDS course videos where a topic is discussed and returns
YouTube links that start at that second.

Endpoints:
  GET /              -> the skill text (this is the URL you submit on the exam)
  GET /search?q=...  -> {"links": ["https://youtu.be/VIDEO_ID?t=SECONDS", ...]}
  GET /health        -> small status object (used by the keep-alive pinger)

Ranking uses Okapi BM25 over the transcript windows loaded from q9_segments.json.
"""

import gzip
import json
import math
import re
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

app = FastAPI()

# Words too common to help matching; dropped before scoring.
IGNORE_WORDS = set(
    """
    the a an of to in on at for and or but if is are was were be been being this that
    these those with from by as it its into about over under how where when what which
    who whom whose do does did done doing have has had having will would shall should
    can could may might must not no yes there here then than so such very more most some
    any all each both few many our we you your they them their he she his her i me my us
    show shows showing explain explained explains tell told talk talks talking video
    videos lecture lectures session sessions class classes course use used using need
    want like get got make made see seen watch want please thanks okay just only also
    one two first second next part go going lets let im ive weve dont cant whats hows
    """.split()
)


def tokenize(text):
    """Lowercase words of 3+ characters, with stopwords removed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) >= 3 and w not in IGNORE_WORDS]


# ---------------------------------------------------------------------------
# Load the transcript windows once at startup and build a BM25 index.
# Each window looks like: {"v": "<youtube id>", "t": <start second>, "x": "<text>"}
# ---------------------------------------------------------------------------
with gzip.open("q9_segments.json.gz", "rt", encoding="utf-8") as handle:
    WINDOWS = json.load(handle)

number_of_windows = max(1, len(WINDOWS))
window_tokens = []                        # token list per window
document_frequency = defaultdict(int)     # how many windows contain each word
inverted_index = defaultdict(list)        # word -> [(window_index, term_count), ...]
total_length = 0

for window_index, window in enumerate(WINDOWS):
    tokens = tokenize(window.get("x", ""))
    window_tokens.append(tokens)
    total_length += len(tokens)
    term_counts = defaultdict(int)
    for word in tokens:
        term_counts[word] += 1
    for word, count in term_counts.items():
        document_frequency[word] += 1
        inverted_index[word].append((window_index, count))

average_length = total_length / number_of_windows

# Pre-compute the BM25 inverse-document-frequency weight for every word.
inverse_document_frequency = {}
for word, df in document_frequency.items():
    inverse_document_frequency[word] = math.log(1 + (number_of_windows - df + 0.5) / (df + 0.5))

# Standard BM25 tuning constants.
BM25_K1 = 1.5
BM25_B = 0.75


def search(query, how_many=5):
    """Return up to `how_many` YouTube links, best match first, one per video."""
    query_words = [w for w in tokenize(query) if w in inverse_document_frequency]
    if not query_words:
        return []

    # Score every window that contains at least one query word (BM25).
    scores = defaultdict(float)
    for word in set(query_words):
        idf = inverse_document_frequency[word]
        for window_index, term_count in inverted_index[word]:
            doc_length = len(window_tokens[window_index])
            denominator = term_count + BM25_K1 * (1 - BM25_B + BM25_B * doc_length / average_length)
            scores[window_index] += idf * (term_count * (BM25_K1 + 1)) / denominator

    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], WINDOWS[pair[0]]["t"]))

    links = []
    seen_videos = set()
    for window_index, _score in ranked:
        video_id = WINDOWS[window_index]["v"]
        if video_id in seen_videos:
            continue
        seen_videos.add(video_id)
        start_second = int(WINDOWS[window_index]["t"])
        links.append("https://youtu.be/" + video_id + "?t=" + str(start_second) + "s")
        if len(links) >= how_many:
            break
    return links


SKILL_TEXT = """# Finding the right moment in TDS lecture videos

Your job: given a student's doubt, point them to the exact spot in the TDS
(Tools in Data Science) course videos where that topic is discussed, as
YouTube links that already start at the right second.

You cannot open or watch videos. A search service does that for you — it has
the transcripts indexed. You only turn the doubt into good keywords, call the
service once, and format the reply.

## Do this for every doubt

1. Pull the 2-4 words that carry the real meaning of the doubt — the tool,
   library, platform, or concept being asked about. Drop filler like "where",
   "how do they", "in the lecture".
   Example doubt: "Where do they show deploying an app to Google Cloud?"
   -> keywords: deploy google cloud

2. Call the search service exactly once. Join the keywords with + :

       curl -s "{base}/search?q=deploy+google+cloud"

3. It returns JSON, already ordered best match first:

       {{"links": ["https://youtu.be/VIDEO_ID?t=1234s", "https://youtu.be/OTHER?t=95s"]}}

4. Reply with ONLY this JSON object and nothing else — no explanation around it:

       {{"question": "<the doubt, word for word>", "links": ["https://youtu.be/VIDEO_ID?t=1234s"]}}

## Keep in mind
- Use at most 5 links, best first, straight from the service's reply.
- If the service returns fewer than 5, just use what it gives.
- The entire reply must be valid JSON. Nothing before or after it.
"""


@app.get("/", response_class=PlainTextResponse)
def serve_skill(request: Request):
    base = str(request.base_url).rstrip("/")
    return SKILL_TEXT.format(base=base)


@app.get("/search")
def run_search(q: str = ""):
    return JSONResponse({"links": search(q)})


@app.get("/health")
def health():
    return {"ok": True, "windows": len(WINDOWS), "vocabulary": len(inverse_document_frequency)}
