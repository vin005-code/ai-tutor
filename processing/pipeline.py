"""Incremental Drive sync: list, diff, download and parse concurrently, embed in one batch."""
import asyncio
import re

from embedding import model
from processing import text
from processing.chunking import segment

PIPELINE_VERSION = f"1:{model.MODEL_NAME}"
MAX_BYTES = 25 * 1024 * 1024
CONCURRENCY = 4
SUFFIX = {text.PDF: ".pdf", text.GDOC: ".txt", text.TXT: ".txt"}


def _fingerprint(file):
    return [PIPELINE_VERSION, file["name"], file["mimeType"],
            file.get("modifiedTime"), file.get("md5Checksum")]


def _raw_path(store, doc_id, mime_type):
    if not re.fullmatch(r"[\w-]+", doc_id):
        raise ValueError("Unexpected Drive file ID")
    return store.files / f"{doc_id}{SUFFIX[mime_type]}"


async def sync(drive, store, force=False):
    listed, complete = await asyncio.to_thread(drive.list_files)
    old = store.docs()
    docs = dict(old)
    report = {"added": [], "updated": [], "removed": [], "unchanged": 0, "no_text": [], "failed": []}
    semaphore = asyncio.Semaphore(CONCURRENCY)

    def fetch(file):
        if int(file.get("size", 0)) > MAX_BYTES:
            raise ValueError("File is larger than 25 MB")
        data = drive.download(file)
        if len(data) > MAX_BYTES:
            raise ValueError("File is larger than 25 MB")
        return data, segment(text.extract(data, file["mimeType"]))

    async def process(file):
        async with semaphore:
            try:
                return file, await asyncio.to_thread(fetch, file), None
            except Exception as error:  # one bad file must not stop the sync
                return file, None, f"{type(error).__name__}: {error}"[:200]

    pending = []
    for file in listed:
        previous = old.get(file["id"])
        if not force and previous and previous["fingerprint"] == _fingerprint(file):
            report["unchanged"] += 1
        else:
            pending.append(file)
    results = await asyncio.gather(*(process(f) for f in pending))

    ready = []
    for file, result, error in results:
        if error:  # keep the last good copy and retry on the next sync
            report["failed"].append({"file_name": file["name"], "error": error})
        else:
            ready.append((file, *result))

    inputs = [f'{file["name"]}\n{c["text"]}' for file, _, chunks in ready for c in chunks]
    vectors = iter(await asyncio.to_thread(model.embed, inputs) if inputs else [])

    for file, data, chunks in ready:
        doc_id = file["id"]
        store.files.mkdir(parents=True, exist_ok=True)
        _raw_path(store, doc_id, file["mimeType"]).write_bytes(data)
        docs[doc_id] = {
            "file_name": file["name"], "mime_type": file["mimeType"],
            "modified_time": file.get("modifiedTime"), "url": file.get("webViewLink"),
            "source": "gdrive", "fingerprint": _fingerprint(file),
            "chunks": [{"doc_id": doc_id, "file_name": file["name"], "source": "gdrive",
                        "page": c["page"], "section": c["section"], "chunk_text": c["text"],
                        "embedding": next(vectors).tolist()} for c in chunks],
        }
        report["updated" if doc_id in old else "added"].append(file["name"])
        if not chunks:
            report["no_text"].append(file["name"])

    removed = []
    if complete:  # never delete on the strength of a partial listing
        for doc_id in set(old) - {f["id"] for f in listed}:
            removed.append((doc_id, docs.pop(doc_id)))
            report["removed"].append(removed[-1][1]["file_name"])

    if ready or removed:
        store.save(docs)
    for doc_id, doc in removed:
        _raw_path(store, doc_id, doc["mime_type"]).unlink(missing_ok=True)
    report["listing_complete"] = complete
    report["total_documents"] = len(docs)
    return report
