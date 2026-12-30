"""PDF text extraction: layout mode, two-column order, header/footer removal."""
import re
from collections import Counter
from math import ceil


def _margin_key(line):
    # Ignore digits only where page numbers sit; "within 30 days" must stay distinct.
    line = re.sub(r"\bpage \d+( of \d+)?\b", "page #", line.casefold().strip())
    line = re.sub(r"^\d+\b|\b\d+$", "#", line)
    return re.sub(r"\s+", " ", re.sub(r"[^\w# ]", "", line)).strip()


def remove_repeated_marginals(pages):
    if len(pages) < 2:
        return pages
    lines_by_page = [page.splitlines() for page in pages]
    margin_keys = []
    for lines in lines_by_page:
        visible = [line.strip() for line in lines if line.strip()]
        margin_keys.append({
            _margin_key(line)
            for line in visible[:2] + visible[-2:]
            if _margin_key(line)
        })
    counts = Counter(key for keys in margin_keys for key in keys)
    repeated = {
        key for key, count in counts.items()
        if count >= max(2, ceil(len(pages) / 2))
    }
    return [
        "\n".join(line for line in lines if _margin_key(line) not in repeated)
        for lines in lines_by_page
    ]


def columns_in_reading_order(text):
    lines = text.splitlines()
    starts = []
    for line in lines:
        match = re.search(r" {4,}\S", line)
        if match:
            starts.append(match.start() + len(match.group()) - len(match.group().lstrip()))
    if len(starts) < 3:
        return text

    clusters = [
        [start for start in starts if abs(start - candidate) <= 2]
        for candidate in starts
    ]
    cluster = max(clusters, key=len)
    if len(cluster) < 3:
        return text
    split_at = round(sum(cluster) / len(cluster))

    left, right = [], []
    for line in lines:
        match = re.search(r" {4,}\S", line)
        if match and abs(match.start() + len(match.group()) - len(match.group().lstrip()) - split_at) <= 2:
            left.append(line[:match.start()].rstrip())
            right.append(line[match.end() - 1:].strip())
        elif line.strip() and len(line) - len(line.lstrip()) >= split_at:
            right.append(line.strip())
        else:
            left.append(line.rstrip())
    return "\n".join(left).rstrip() + "\n\n" + "\n".join(right).strip()


def extract_pages(reader):
    pages = [
        columns_in_reading_order(page.extract_text(extraction_mode="layout") or "")
        for page in reader.pages
    ]
    return remove_repeated_marginals(pages)
