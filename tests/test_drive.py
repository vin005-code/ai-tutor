import asyncio
import os
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import main
from api import routes
from connectors.gdrive import FOLDER, DriveClient, DriveConfigError
from embedding import model
from processing import pipeline, text
from processing.chunking import segment
from processing.pdf import remove_repeated_marginals
from search.store import Store

WORDS = ["refund", "compliance", "training", "holiday"]


def fake_embed(texts):
    v = np.array([[float(w in t.lower()) for w in WORDS] + [0.1] for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def file(doc_id, name, modified="2026-01-01T00:00:00Z", mime=text.TXT):
    return {"id": doc_id, "name": name, "mimeType": mime, "modifiedTime": modified}


class FakeDrive:
    def __init__(self):
        self.files = [file("a", "refund.txt"), file("b", "compliance.txt", mime=text.GDOC)]
        self.content = {"a": b"Refund requests are accepted for 30 days.",
                        "b": b"\xef\xbb\xbfCompliance training is yearly."}
        self.complete, self.downloads = True, []

    def list_files(self):
        return list(self.files), self.complete

    def download(self, f):
        self.downloads.append(f["id"])
        if isinstance(self.content[f["id"]], Exception):
            raise self.content[f["id"]]
        return self.content[f["id"]]


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store, self.drive = Store(directory.name), FakeDrive()
        for p in (patch.object(model, "embed", side_effect=fake_embed),
                  patch.object(routes, "store", self.store),
                  patch.dict(os.environ, {"API_KEY": ""})):
            p.start()
            self.addCleanup(p.stop)
        model.embed_query.cache_clear()
        routes._answers.clear()

    def sync(self, **kwargs):
        return asyncio.run(pipeline.sync(self.drive, self.store, **kwargs))


class SyncTests(Base):
    def test_incremental_add_skip_update_remove(self):
        self.assertEqual(len(self.sync()["added"]), 2)
        self.drive.downloads.clear()
        version = self.store.version()
        self.assertEqual(self.sync()["unchanged"], 2)
        self.assertEqual((self.drive.downloads, self.store.version()), ([], version))

        self.drive.files = [file("a", "refund.txt", "2026-02-01T00:00:00Z")]
        report = self.sync()
        self.assertEqual((report["updated"], report["removed"]), (["refund.txt"], ["compliance.txt"]))
        self.assertEqual(list(self.store.docs()), ["a"])
        self.assertFalse((self.store.files / "b.txt").exists())

    def test_failed_update_keeps_old_copy_and_retries(self):
        self.sync()
        self.drive.files[0] = file("a", "refund.txt", "2026-02-01T00:00:00Z")
        self.drive.content["a"] = OSError("network")
        self.assertEqual(len(self.sync()["failed"]), 1)
        self.assertIn("30 days", self.store.docs()["a"]["chunks"][0]["chunk_text"])
        self.drive.content["a"] = b"Refunds now take 14 days."
        self.assertEqual(self.sync()["updated"], ["refund.txt"])

    def test_partial_listing_never_deletes(self):
        self.sync()
        self.drive.files, self.drive.complete = [], False
        self.assertEqual(self.sync()["removed"], [])
        self.assertEqual(len(self.store.docs()), 2)

    def test_chunk_metadata(self):
        self.sync()
        chunk = self.store.docs()["b"]["chunks"][0]
        self.assertEqual((chunk["doc_id"], chunk["file_name"], chunk["source"]), ("b", "compliance.txt", "gdrive"))
        self.assertEqual(chunk["chunk_text"], "Compliance training is yearly.")


class ApiTests(Base):
    def setUp(self):
        super().setUp()
        self.client = TestClient(main.app)

    def ask(self, **body):
        return self.client.post("/ask", json=body)

    def test_ask_sources_cache_and_invalidation(self):
        self.assertEqual(self.ask(query="refund?").status_code, 409)
        self.sync()
        with patch.object(routes.llm, "complete", return_value="Within 30 days [1].") as llm:
            first = self.ask(query="What is the refund window?")
            second = self.ask(query="What is the refund window?")
            self.assertEqual(first.json(), {"answer": "Within 30 days.", "sources": ["refund.txt"]})
            self.assertEqual((second.headers["X-Cache"], llm.call_count), ("HIT", 1))
            self.drive.files[0] = file("a", "refund.txt", "2026-03-01T00:00:00Z")
            self.sync()
            self.assertEqual(self.ask(query="What is the refund window?").headers["X-Cache"], "MISS")

    @patch.dict(os.environ, {"MIN_SIMILARITY": "0"})
    def test_metadata_filters(self):
        self.sync()
        with patch.object(routes.llm, "complete", return_value="Yearly [1].") as llm:
            r = self.ask(query="refund", top_k=1, filters={"file_names": ["compliance.txt"]})
            self.assertEqual(r.json()["sources"], ["compliance.txt"])
            none = self.ask(query="refund", filters={"modified_after": "2027-01-01T00:00:00Z"})
            self.assertEqual(none.json()["sources"], [])
            self.assertEqual(llm.call_count, 1)
        self.assertEqual(self.ask(query="x", filters={"filename": ["a"]}).status_code, 422)

    def test_api_key_and_unconfigured_drive(self):
        with patch.dict(os.environ, {"API_KEY": "secret"}):
            self.assertEqual(self.client.get("/documents").status_code, 401)
            self.assertEqual(self.client.get("/documents", headers={"X-API-Key": "secret"}).status_code, 200)
        with patch.dict(os.environ, {"GOOGLE_SERVICE_ACCOUNT_FILE": "", "GOOGLE_TOKEN_FILE": "/nonexistent",
                                     "GOOGLE_DRIVE_FOLDER_ID": ""}):
            self.assertEqual(self.client.post("/sync-drive").status_code, 400)


class ProcessingTests(unittest.TestCase):
    def test_segments_respect_size_sentences_and_headings(self):
        page = "Refunds\n" + " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))
        chunks = segment([page + "\n\nSecurity\nBadges are required."])
        self.assertTrue(all(len(c["text"].split()) <= 180 for c in chunks))
        self.assertTrue(all(c["text"].endswith(".") for c in chunks))
        self.assertEqual(chunks[-1]["section"], "Security")
        self.assertIn("Badges are required.", chunks[-1]["text"])

    def test_numbers_in_body_lines_are_not_mistaken_for_headers(self):
        pages = [f"ACME Handbook {n}\nRefunds are allowed within {n}0 days.\nPage {n}" for n in (3, 6)]
        self.assertEqual(remove_repeated_marginals(pages),
                         ["Refunds are allowed within 30 days.", "Refunds are allowed within 60 days."])

    def test_cleaning(self):
        self.assertEqual(text.clean("ﬁnal  poli-\ncy\r\n\r\n\r\n\x00end"), "final policy\n\nend")

    def test_drive_walks_subfolders_and_pages(self):
        class Request:
            def __init__(self, value):
                self.value = value

            def execute(self, **_):
                return self.value

        class Service:
            def files(self):
                return self

            def get(self, **_):
                return Request({"mimeType": FOLDER})

            def list(self, q, pageToken, **_):
                parent = re.match(r"'([\w-]+)'", q).group(1)
                if parent == "sub":
                    return Request({"files": [file("2", "two.txt")]})
                if pageToken is None:
                    return Request({"files": [{"id": "sub", "mimeType": FOLDER}], "nextPageToken": "n"})
                return Request({"files": [file("1", "one.txt")]})

        files, complete = DriveClient("root", service=Service()).list_files()
        self.assertEqual(({f["id"] for f in files}, complete), ({"1", "2"}, True))
        with self.assertRaises(DriveConfigError):
            DriveClient("https://drive.google.com/x", service=Service())
