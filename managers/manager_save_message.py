import asyncio
import html
import json
from datetime import datetime
from pathlib import Path

import requests

from message_history import IMAGE_ATTACHMENT_DIR, load_image_limits


LOG_DIR = Path(__file__).resolve().parent


def _sniff_image_type(image_bytes):
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", ".gif"
    if (
        len(image_bytes) >= 12
        and image_bytes.startswith(b"RIFF")
        and image_bytes[8:12] == b"WEBP"
    ):
        return "image/webp", ".webp"
    return None


def _download_image_bytes(url, max_file_bytes):
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError("图片没有可下载的 HTTP 地址")

    with requests.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=(5, 20),
        headers={"User-Agent": "nyabot/1.0"},
    ) as response:
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                content_length_bytes = int(content_length)
            except (TypeError, ValueError):
                content_length_bytes = None
            if (
                content_length_bytes is not None
                and content_length_bytes > max_file_bytes
            ):
                raise ValueError("图片超过单文件大小限制")

        chunks = []
        downloaded_bytes = 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            downloaded_bytes += len(chunk)
            if downloaded_bytes > max_file_bytes:
                raise ValueError("图片超过单文件大小限制")
            chunks.append(chunk)

    image_bytes = b"".join(chunks)
    image_type = _sniff_image_type(image_bytes)
    if image_type is None:
        raise ValueError("图片格式不受支持")
    return image_bytes, image_type[0], image_type[1]


class manager_save_message:
    def __init__(self):
        self.patterns = [r"(?s)^.*$"]
        self.collectionheaders = []
        self.groups = []
        self.collections = {}

    async def process(self, event):
        group_id = event.get("group_id")
        if group_id not in self.groups:
            return None

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        attachments = await asyncio.to_thread(
            self._save_image_attachments,
            event,
        )

        log_path = LOG_DIR / f"群聊记录_{group_id}.jsonl"
        record_event = dict(event)
        record_event.pop("_attachments", None)
        record = {
            "received_at": timestamp,
            "event": record_event,
        }
        if attachments:
            record["attachments"] = attachments
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        event["_attachments"] = attachments
        return None

    def _save_image_attachments(self, event):
        message = event.get("message")
        if not isinstance(message, list):
            return []

        image_segments = [
            segment
            for segment in message
            if isinstance(segment, dict) and segment.get("type") == "image"
        ]
        if not image_segments:
            return []

        limits = load_image_limits()
        group_id = str(event.get("group_id", "unknown"))
        message_id = str(event.get("message_id", "unknown"))
        target_dir = IMAGE_ATTACHMENT_DIR / group_id
        attachments = []

        for image_index, segment in enumerate(image_segments):
            data = segment.get("data") or {}
            original_file = data.get("file", "")
            summary = data.get("summary", "")
            url = html.unescape(str(data.get("url") or ""))
            attachment = {
                "type": "image",
                "original_file": original_file,
                "summary": summary,
            }

            try:
                image_bytes, mime_type, extension = _download_image_bytes(
                    url,
                    limits["max_file_bytes"],
                )
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = target_dir / (
                    f"{message_id}_{image_index}{extension}"
                )
                temporary_path = target_path.with_suffix(
                    target_path.suffix + ".part"
                )
                temporary_path.write_bytes(image_bytes)
                temporary_path.replace(target_path)

                attachment.update(
                    {
                        "status": "saved",
                        "path": target_path.relative_to(LOG_DIR).as_posix(),
                        "mime_type": mime_type,
                        "size_bytes": len(image_bytes),
                    }
                )
            except Exception as error:
                attachment.update(
                    {
                        "status": "failed",
                        "error": str(error),
                    }
                )

            attachments.append(attachment)

        return attachments

    def record_outgoing(self, source, request, response):
        if response.get("status") != "ok" or response.get("retcode") != 0:
            print(f"发送失败：source={source}, response={response}")
            return

        params = request.get("params") or {}
        group_id = params.get("group_id")
        if group_id not in self.groups:
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        log_path = LOG_DIR / f"群聊记录_{group_id}.jsonl"
        record = {
            "recorded_at": timestamp,
            "direction": "outgoing",
            "source": source,
            "request": request,
            "response": response,
        }
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
