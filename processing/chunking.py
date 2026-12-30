"""Chunking. `chunk` is used by the tutor; `segment` by the Drive pipeline."""
import re


def chunk(pages, size=180, overlap=40):
    out = []
    for n, text in enumerate(pages, 1):
        w = text.split()
        for i in range(0, len(w), size - overlap):
            out.append({"page": n, "text": " ".join(w[i:i + size])})
            if i + size >= len(w): break
    return out



LIST_ITEM = re.compile(r"^(?:[-*•▪◦]|\d{1,3}[.)]|[a-z][.)])\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def _is_heading(line, previous, following):
    if line.startswith("#"):
        return True
    words = line.split()
    if not words or len(words) > 8 or LIST_ITEM.match(line) and not re.match(r"\d", line):
        return False
    if line[-1] in ".,;!?" or not (line[0].isupper() or line[0].isdigit()):
        return False
    starts_new = not previous or previous[-1] in ".!?:"
    return starts_new and (not following or not following[0].islower())


def _units(text):
    """Yield (is_heading, sentence_or_list_item) in document order."""
    for paragraph in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        buffer = []

        def flush():
            joined = " ".join(buffer)
            buffer.clear()
            return [(False, s) for s in SENTENCE_END.split(joined) if s]

        for i, line in enumerate(lines):
            previous = lines[i - 1] if i else ""
            following = lines[i + 1] if i + 1 < len(lines) else ""
            if _is_heading(line, previous, following):
                yield from flush()
                yield True, line.lstrip("# ")
            else:
                if LIST_ITEM.match(line):
                    yield from flush()
                buffer.append(line)
        yield from flush()


def segment(pages, size=180, overlap=40, min_size=60):
    """Pack whole sentences into chunks of up to `size` words.

    A heading starts a new chunk once the current one has `min_size` words.
    Chunks split for length repeat up to `overlap` words of trailing sentences.
    Returns [{"page", "section", "text"}].
    """
    out = []
    for number, page in enumerate(pages, 1):
        current, section, chunk_section, fresh = [], "", "", False

        def count(units):
            return sum(len(u.split()) for u in units)

        def emit():
            out.append({"page": number, "section": chunk_section, "text": "\n".join(current)})

        for heading, unit in _units(page):
            words = unit.split()
            # A "sentence" longer than a whole chunk (tables, unpunctuated text) is cut by words.
            pieces = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
            if heading:
                if fresh and count(current) >= min_size:
                    emit()
                    current, fresh = [], False
                section = unit
            for piece in pieces:
                if current and count(current) + len(piece.split()) > size:
                    if fresh:
                        emit()
                    tail = []
                    for previous in reversed(current):
                        if count([previous, *tail, piece]) > size or count([previous, *tail]) > overlap:
                            break
                        tail.insert(0, previous)
                    current, fresh = tail, False
                if not fresh:
                    chunk_section = section
                current.append(piece)
                fresh = True
        if fresh:
            emit()
    return out
