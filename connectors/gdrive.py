"""Read-only Google Drive connector (service account or OAuth user token)."""
import io
import os
import re
import threading
from pathlib import Path

from processing.text import GDOC, PDF, TXT

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER = "application/vnd.google-apps.folder"
SUPPORTED = (PDF, GDOC, TXT)
FIELDS = "id,name,mimeType,modifiedTime,md5Checksum,size,webViewLink,trashed"


class DriveConfigError(Exception):
    pass


def token_path():
    return Path(os.getenv("GOOGLE_TOKEN_FILE", "token.json"))


def load_credentials():
    service_account_file = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
    if service_account_file:
        from google.oauth2 import service_account
        if not Path(service_account_file).is_file():
            raise DriveConfigError("GOOGLE_SERVICE_ACCOUNT_FILE does not point to a file.")
        return service_account.Credentials.from_service_account_file(service_account_file, scopes=SCOPES)
    if token_path().is_file():
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        creds = Credentials.from_authorized_user_file(str(token_path()), SCOPES)
        if not creds.valid:
            creds.refresh(Request())
        return creds
    raise DriveConfigError(
        "Google Drive is not configured. Set GOOGLE_SERVICE_ACCOUNT_FILE, "
        "or run `python -m connectors.auth` to sign in with OAuth.")


class DriveClient:
    def __init__(self, folder_id=None, service=None):
        self.folder_id = folder_id if folder_id is not None else os.getenv("GOOGLE_DRIVE_FOLDER_ID", "")
        if self.folder_id and not re.fullmatch(r"[\w-]+", self.folder_id):
            raise DriveConfigError("GOOGLE_DRIVE_FOLDER_ID must be the ID only, not a URL.")
        self._service = service
        self._creds = None if service else load_credentials()
        self._local = threading.local()

    @property
    def service(self):
        """The Google client is not thread-safe, so each worker thread builds its own."""
        if self._service:
            return self._service
        if not hasattr(self._local, "service"):
            from googleapiclient.discovery import build
            self._local.service = build("drive", "v3", credentials=self._creds, cache_discovery=False)
        return self._local.service

    def _query(self, q):
        token, complete = None, True
        files = []
        while True:
            response = self.service.files().list(
                q=q, pageSize=1000, pageToken=token,
                fields=f"nextPageToken,incompleteSearch,files({FIELDS})",
                supportsAllDrives=True, includeItemsFromAllDrives=True,
            ).execute(num_retries=3)
            files.extend(response.get("files", []))
            complete = complete and not response.get("incompleteSearch", False)
            token = response.get("nextPageToken")
            if not token:
                return files, complete

    def list_files(self):
        """Return (files, complete). `complete` is False if Drive skipped some results."""
        types = " or ".join(f"mimeType='{t}'" for t in SUPPORTED)
        if not self.folder_id:
            return self._query(f"trashed=false and ({types})")
        # A wrong or unshared folder ID lists as empty; fail loudly so nothing gets deleted.
        root = self.service.files().get(
            fileId=self.folder_id, fields=FIELDS, supportsAllDrives=True).execute(num_retries=3)
        if root.get("mimeType") != FOLDER or root.get("trashed"):
            raise DriveConfigError("GOOGLE_DRIVE_FOLDER_ID is not an active folder.")
        found, complete = {}, True
        pending, seen = [self.folder_id], set()
        while pending:
            folder = pending.pop()
            if folder in seen:
                continue
            seen.add(folder)
            children, ok = self._query(f"'{folder}' in parents and trashed=false and ({types} or mimeType='{FOLDER}')")
            complete = complete and ok
            for child in children:
                if child["mimeType"] == FOLDER:
                    pending.append(child["id"])
                else:
                    found[child["id"]] = child
        return list(found.values()), complete

    def download(self, file):
        from googleapiclient.http import MediaIoBaseDownload
        files = self.service.files()
        if file["mimeType"] == GDOC:
            request = files.export_media(fileId=file["id"], mimeType=TXT)
        else:
            request = files.get_media(fileId=file["id"], supportsAllDrives=True)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=3)
        return buffer.getvalue()
