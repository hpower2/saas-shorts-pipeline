#!/usr/bin/env python3
"""
Hands-free YouTube Shorts uploader via official YouTube Data API v3.

Credentials:
  - Client secrets: ~/.iafri-youtube-client.json (chmod 600)
  - OAuth token:    ~/.iafri-youtube-token.json  (chmod 600, auto-refreshed)
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
DEFAULT_CLIENT_SECRET = str(Path.home() / ".iafri-youtube-client.json")
DEFAULT_TOKEN_FILE = str(Path.home() / ".iafri-youtube-token.json")


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_credentials(client_secret_path: str, token_path: str, port: int = 8765) -> Credentials:
    creds = None
    if os.path.exists(token_path):
        log(f"Loading cached OAuth token from {token_path}")
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if creds and creds.valid:
        log("Cached OAuth token is valid.")
        return creds

    if creds and creds.expired and creds.refresh_token:
        log("Refreshing expired OAuth token...")
        creds.refresh(Request())
        _save_token(creds, token_path)
        log("OAuth token refreshed and saved.")
        return creds

    if not os.path.exists(client_secret_path):
        raise FileNotFoundError(f"Client secrets file not found: {client_secret_path}")

    log(f"Starting 1-time Desktop OAuth flow on http://localhost:{port}/ ...")
    flow = InstalledAppFlow.from_client_secrets_file(client_secret_path, SCOPES)
    creds = flow.run_local_server(
        host="localhost",
        port=port,
        open_browser=True,
        authorization_prompt_message="[{ts}] Open this URL to authorize YouTube uploads:\n{url}\n".replace(
            "{ts}", datetime.datetime.now().strftime("%H:%M:%S")
        ),
        success_message="YouTube Shorts uploader authorized! You can close this tab.",
    )
    _save_token(creds, token_path)
    log(f"OAuth authorization complete! Refreshable token saved to {token_path} (mode 0600).")
    return creds


def _save_token(creds: Credentials, token_path: str) -> None:
    with open(token_path, "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    os.chmod(token_path, 0o600)


def upload_video(
    creds: Credentials,
    video_path: str,
    title: str,
    description: str,
    tags: list[str],
    privacy: str = "public",
    category_id: str = "28",  # 28 = Science & Technology
    made_for_kids: bool = False,
) -> dict:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    size_bytes = os.path.getsize(video_path)
    log(f"Preparing upload: {video_path} ({size_bytes:,} bytes)")
    log(f"Title ({len(title)} chars): {title}")
    log(f"Privacy: {privacy} | Category: {category_id} | Tags: {len(tags)}")

    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": tags,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": made_for_kids,
        },
    }

    media = MediaFileUpload(
        video_path,
        mimetype="video/mp4",
        chunksize=2 * 1024 * 1024,  # 2 MB resumable chunks
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    retries = 0
    t0 = time.time()
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                pct = status.progress() * 100.0
                elapsed = time.time() - t0
                log(f"Upload progress: {pct:5.1f}% ({elapsed:.1f}s elapsed)")
        except HttpError as e:
            if e.resp.status in (500, 502, 503, 504) and retries < 5:
                retries += 1
                wait = 2 ** retries
                log(f"Transient HTTP {e.resp.status}; retrying ({retries}/5) in {wait}s...")
                time.sleep(wait)
            else:
                raise

    video_id = response.get("id", "")
    elapsed = time.time() - t0
    shorts_url = f"https://youtube.com/shorts/{video_id}"
    watch_url = f"https://youtu.be/{video_id}"
    log(f"UPLOAD COMPLETE in {elapsed:.1f}s! video_id={video_id}")
    log(f"Shorts URL: {shorts_url}")
    log(f"Watch URL:  {watch_url}")
    return {"id": video_id, "shorts_url": shorts_url, "watch_url": watch_url, "privacy": privacy}


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload YouTube Shorts via YouTube Data API v3")
    parser.add_argument("--client-secret", default=DEFAULT_CLIENT_SECRET)
    parser.add_argument("--token", default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--auth-only", action="store_true", help="Only run OAuth consent and save token")
    parser.add_argument("--file", help="Path to MP4 file")
    parser.add_argument("--title", help="Video title (max 100 chars)")
    parser.add_argument("--description", default="", help="Video description")
    parser.add_argument("--description-file", help="Read description from UTF-8 file")
    parser.add_argument("--tags", default="", help="Comma-separated tags")
    parser.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    parser.add_argument("--category", default="28")
    args = parser.parse_args()

    creds = get_credentials(args.client_secret, args.token, port=args.port)
    if args.auth_only:
        log("Auth-only mode complete.")
        return 0

    if not args.file or not args.title:
        parser.error("--file and --title are required unless --auth-only is set")

    description = args.description
    if args.description_file:
        with open(args.description_file, "r", encoding="utf-8") as f:
            description = f.read().strip()

    tags = [t.strip().lstrip("#") for t in args.tags.split(",") if t.strip()]
    result = upload_video(
        creds=creds,
        video_path=args.file,
        title=args.title,
        description=description,
        tags=tags,
        privacy=args.privacy,
        category_id=args.category,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
