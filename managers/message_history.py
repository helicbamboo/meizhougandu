import base64
import json
import re
from collections import deque
from pathlib import Path

import yaml


LOG_DIR = Path(__file__).resolve().parent
AI_CONFIG_PATH = LOG_DIR.parent / "ai_config.yaml"
IMAGE_ATTACHMENT_DIR = LOG_DIR / "image_attachments"
DEFAULT_HISTORY_LIMIT = 20
DEFAULT_IMAGE_MAX_COUNT = 8
DEFAULT_IMAGE_MAX_FILE_BYTES = 5 * 1024 * 1024
DEFAULT_IMAGE_MAX_TOTAL_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
}
CQ_IMAGE_PATTERN = re.compile(r"\[CQ:image,[^\]]*\]")


def _configured_positive_integer(config, key, default):
    value = config.get(key, default)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        print(f"配置项 {key} 无效，使用默认值 {default}")
        return default
    return value


def load_image_limits():
    try:
        with AI_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
    except (OSError, yaml.YAMLError) as error:
        print(f"读取图片限制配置失败：{AI_CONFIG_PATH}：{error}")
        config = {}

    return {
        "max_count": _configured_positive_integer(
            config,
            "history_image_max_count",
            DEFAULT_IMAGE_MAX_COUNT,
        ),
        "max_file_bytes": _configured_positive_integer(
            config,
            "history_image_max_file_bytes",
            DEFAULT_IMAGE_MAX_FILE_BYTES,
        ),
        "max_total_bytes": _configured_positive_integer(
            config,
            "history_image_max_total_bytes",
            DEFAULT_IMAGE_MAX_TOTAL_BYTES,
        ),
    }


class ImageBudget:
    def __init__(self, max_count, max_file_bytes, max_total_bytes):
        self.max_count = max_count
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.image_count = 0
        self.total_bytes = 0

    @classmethod
    def from_config(cls):
        limits = load_image_limits()
        return cls(
            max_count=limits["max_count"],
            max_file_bytes=limits["max_file_bytes"],
            max_total_bytes=limits["max_total_bytes"],
        )

    def add(self, attachment):
        if not isinstance(attachment, dict):
            return None

        mime_type = attachment.get("mime_type")
        relative_path = attachment.get("path")
        if (
            mime_type not in SUPPORTED_IMAGE_MIME_TYPES
            or not isinstance(relative_path, str)
            or not relative_path
            or self.image_count >= self.max_count
        ):
            return None

        image_path = (LOG_DIR / relative_path).resolve()
        try:
            image_path.relative_to(IMAGE_ATTACHMENT_DIR.resolve())
        except ValueError:
            return None

        try:
            image_size = image_path.stat().st_size
            if (
                image_size <= 0
                or image_size > self.max_file_bytes
                or self.total_bytes + image_size > self.max_total_bytes
            ):
                return None
            image_bytes = image_path.read_bytes()
        except OSError:
            return None

        self.image_count += 1
        self.total_bytes += image_size
        encoded_image = base64.b64encode(image_bytes).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{encoded_image}",
            },
        }


def _format_incoming_text(event):
    raw_message = event.get("raw_message", "")
    if not isinstance(raw_message, str):
        raw_message = str(raw_message or "")

    message = event.get("message")
    has_image = isinstance(message, list) and any(
        isinstance(segment, dict) and segment.get("type") == "image"
        for segment in message
    )
    if has_image:
        return CQ_IMAGE_PATTERN.sub("[图片]", raw_message)
    return raw_message


def _message_attachments(record, event):
    attachments = record.get("attachments")
    if not isinstance(attachments, list):
        attachments = event.get("_attachments")
    if not isinstance(attachments, list):
        return []
    return attachments


def build_event_content(event, include_images=False, image_budget=None):
    sender = event.get("sender") or {}
    sender_name = sender.get("card") or sender.get("nickname") or ""
    sender_account = sender.get("user_id", "")
    text = (
        f"【{sender_account}】【{sender_name}】说："
        f"{_format_incoming_text(event)}"
    )
    if not include_images:
        return text

    if image_budget is None:
        image_budget = ImageBudget.from_config()

    attachments = _message_attachments({}, event)
    image_parts = []
    for attachment in attachments:
        image_part = image_budget.add(attachment)
        if image_part is not None:
            image_parts.append(image_part)

    if attachments and len(image_parts) < len(attachments):
        text += "\n[部分图片因大小或数量限制未随消息发送]"
    if not image_parts:
        return text
    return [{"type": "text", "text": text}, *image_parts]


def _format_message(message):
    if isinstance(message, str):
        return message
    if not isinstance(message, list):
        return str(message or "")

    parts = []
    for segment in message:
        if not isinstance(segment, dict):
            continue

        segment_type = segment.get("type", "")
        data = segment.get("data") or {}
        if segment_type == "text":
            parts.append(str(data.get("text", "")))
        elif segment_type == "at":
            parts.append(f"[CQ:at,qq={data.get('qq', '')}]")
        elif segment_type == "reply":
            parts.append(f"[CQ:reply,id={data.get('id', '')}]")
        elif segment_type:
            parts.append(f"[{segment_type}]")
    return "".join(parts)


def _record_to_context(record):
    if record.get("direction") == "outgoing":
        params = (record.get("request") or {}).get("params") or {}
        content = _format_message(params.get("message"))
        if content:
            return {"role": "assistant", "content": content}
        return None

    event = record.get("event") or {}
    raw_message = event.get("raw_message", "")
    if raw_message == "":
        return None

    return {
        "role": "user",
        "content": build_event_content(event),
    }


def load_recent_history(
    group_id,
    exclude_message_id=None,
    limit=DEFAULT_HISTORY_LIMIT,
    include_images=False,
    image_budget=None,
):
    log_path = LOG_DIR / f"群聊记录_{group_id}.jsonl"
    if not log_path.exists():
        return []

    recent_records = deque(maxlen=limit + 1)
    with log_path.open("r", encoding="utf-8") as log_file:
        for line in log_file:
            if not line.strip():
                continue
            try:
                recent_records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    excluded_id = (
        str(exclude_message_id)
        if exclude_message_id is not None
        else None
    )
    selected_records = []
    for record in recent_records:
        event = record.get("event") or {}
        message_id = event.get("message_id")
        if excluded_id is not None and str(message_id) == excluded_id:
            continue
        selected_records.append(record)

    selected_records = selected_records[-limit:]
    if include_images and image_budget is None:
        image_budget = ImageBudget.from_config()

    contexts = []
    context_attachments = []
    for record in selected_records:
        context = _record_to_context(record)
        if context:
            contexts.append(context)
            event = record.get("event") or {}
            context_attachments.append(
                _message_attachments(record, event)
                if context["role"] == "user"
                else []
            )

    if include_images:
        selected_images = {}
        for context_index in range(len(contexts) - 1, -1, -1):
            image_parts = []
            for attachment in context_attachments[context_index]:
                image_part = image_budget.add(attachment)
                if image_part is not None:
                    image_parts.append(image_part)
            if image_parts:
                selected_images[context_index] = image_parts

        for context_index, image_parts in selected_images.items():
            context = contexts[context_index]
            context["content"] = [
                {"type": "text", "text": context["content"]},
                *image_parts,
            ]

    return contexts[-limit:]


def _content_as_text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    text_parts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        text = part.get("text")
        if isinstance(text, str):
            text_parts.append(text)
    return "".join(text_parts)


def history_as_text(history, assistant_prefix="assistant: "):
    lines = []
    for message in history:
        content = _content_as_text(message["content"])
        if message["role"] == "assistant":
            lines.append(assistant_prefix + content)
        else:
            lines.append(content)
    return "\n".join(lines) + ("\n" if lines else "")
