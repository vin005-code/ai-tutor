"""Turn downloaded bytes into clean, normalised pages of text."""
import io
import re
import unicodedata

from pypdf import PdfReader

from processing.pdf import extract_pages

PDF = "application/pdf"
GDOC = "application/vnd.google-apps.document"
TXT = "text/plain"


def decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ufeff\u00ad\u200b]", "", text)
    text = re.sub(r"(?<=[a-z])-\n[ \t]*(?=[a-z])", "", text)  # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(data, mime_type):
    """Return a list of page strings. Google Docs arrive already exported as text."""
    if mime_type == PDF:
        pages = extract_pages(PdfReader(io.BytesIO(data)))
    elif mime_type in (GDOC, TXT):
        pages = [decode(data)]
    else:
        raise ValueError(f"Unsupported type: {mime_type}")
    return [clean(page) for page in pages]
