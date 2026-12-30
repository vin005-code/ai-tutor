"""One-time OAuth sign-in: `python -m connectors.auth` writes token.json."""
import os

from dotenv import load_dotenv

from connectors.gdrive import SCOPES, token_path


def main():
    load_dotenv()
    from google_auth_oauthlib.flow import InstalledAppFlow
    client_file = os.getenv("GOOGLE_OAUTH_CLIENT_FILE", "credentials.json")
    creds = InstalledAppFlow.from_client_secrets_file(client_file, SCOPES).run_local_server(port=0)
    path = token_path()
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
        handle.write(creds.to_json())
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
