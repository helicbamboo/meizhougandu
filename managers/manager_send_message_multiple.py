import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path
from threading import Lock

import yaml

from ai_client import MODEL, client, load_reasoning_effort
from manager_send_message_single import prompt_历史消息如下
from manager_send_message_single import prompt_单条消息如下
from message_history import (
    ImageBudget,
    build_event_content,
    history_as_text,
    load_recent_history,
)


DIALOGUE_PROMPTS_PATH = Path(__file__).with_name("dialogue_prompts.yaml")
MESSAGE_CONFIG_PATH = Path(__file__).with_name("message_config.yaml")
JIYU_PATH = Path(__file__).with_name("机语.md")
KNOWLEDGE_PATH = Path(__file__).with_name("knowledge.jsonl")

INITIAL_HISTORY_LIMIT = 20
HISTORY_STEP = 10
MAX_PREPARATION_ROUNDS = 10
DEFAULT_KNOWLEDGE_SEARCH_LIMIT = 10
MAX_KNOWLEDGE_SEARCH_LIMIT = 20
MAX_IMPORTANCE_WORKERS = 2
MAX_KNOWLEDGE_WORKERS = 2
CQ_AT_PATTERN = re.compile(r"\[CQ:at,qq=(\d+)\]")

_IMPORTANCE_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_IMPORTANCE_WORKERS,
    thread_name_prefix="importance",
)
_KNOWLEDGE_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_KNOWLEDGE_WORKERS,
    thread_name_prefix="knowledge",
)
_KNOWLEDGE_FILE_LOCK = Lock()

AVAILABLE_INSTRUCTIONS = {
    "history_more",
    "jiyu",
    "knowledge_search",
    "knowledge_load",
    "end",
}

FINAL_ANSWER_PROMPT = """
现在进入正式通信的最终回答阶段。
请根据前面提供的群聊历史、当前触发消息、程序状态和指令执行结果，直接回答当前消息。
只输出要发送到群里的最终回答，不要输出 JSON、分析过程、指令或 Markdown 代码块。
"""


def _create_completion(
    group_id,
    reasoning_config_key="chat_reasoning_effort",
    **kwargs
):
    session_id = "ses_" + sha256(
        f"nyabot-main:manager_send_message_multiple:{group_id}".encode("utf-8")
    ).hexdigest()
    return client.chat.completions.create(
        model=MODEL,
        reasoning_effort=load_reasoning_effort(
            reasoning_config_key,
            "none",
        ),
        extra_headers={
            "User-Agent": "nyabot/1.0",
            "x-opencode-session": session_id,
        },
        **kwargs
    )


def _build_trigger_message_content(prefix, content, suffix):
    if isinstance(content, list):
        return [
            {"type": "text", "text": prefix},
            *content,
            {"type": "text", "text": suffix},
        ]
    return prefix + content + suffix


def _load_dialogue_prompt(prompt_key):
    try:
        config = yaml.safe_load(
            DIALOGUE_PROMPTS_PATH.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        print(f"对话提示词配置文件不存在：{DIALOGUE_PROMPTS_PATH}")
        return None
    except (OSError, yaml.YAMLError) as error:
        print(f"读取对话提示词配置失败：{DIALOGUE_PROMPTS_PATH}：{error}")
        return None

    if not isinstance(config, dict):
        print(f"对话提示词配置格式无效：{DIALOGUE_PROMPTS_PATH}")
        return None

    prompt = config.get(prompt_key)
    if not isinstance(prompt, str) or not prompt.strip():
        print(
            "对话提示词配置无效或为空："
            f"{DIALOGUE_PROMPTS_PATH}，键名：{prompt_key}"
        )
        return None
    return prompt


def _load_relevance_thresholds():
    defaults = {
        "relevance_threshold": 6,
        "deferred_relevance_threshold": 7,
    }
    try:
        config = yaml.safe_load(
            MESSAGE_CONFIG_PATH.read_text(encoding="utf-8")
        ) or {}
    except FileNotFoundError:
        print(f"消息配置文件不存在：{MESSAGE_CONFIG_PATH}")
        return defaults
    except (OSError, yaml.YAMLError) as error:
        print(f"读取消息配置文件失败：{MESSAGE_CONFIG_PATH}：{error}")
        return defaults

    thresholds = {}
    for key, default in defaults.items():
        threshold = config.get(key, default)
        if (
            not isinstance(threshold, int)
            or isinstance(threshold, bool)
            or threshold < 0
            or threshold > 10
        ):
            print(
                f"{key} 必须是 0 到 10 的整数，"
                f"当前改用默认值 {default}"
            )
            threshold = default
        thresholds[key] = threshold
    return thresholds


def _load_knowledge_importance_threshold():
    default = 5
    try:
        config = yaml.safe_load(
            MESSAGE_CONFIG_PATH.read_text(encoding="utf-8")
        ) or {}
    except FileNotFoundError:
        print(f"消息配置文件不存在：{MESSAGE_CONFIG_PATH}")
        return default
    except (OSError, yaml.YAMLError) as error:
        print(f"读取消息配置文件失败：{MESSAGE_CONFIG_PATH}：{error}")
        return default

    threshold = config.get("knowledge_importance_threshold", default)
    if (
        not isinstance(threshold, int)
        or isinstance(threshold, bool)
        or threshold < 0
        or threshold > 10
    ):
        print(
            "knowledge_importance_threshold 必须是 0 到 10 的整数，"
            f"当前改用默认值 {default}"
        )
        return default
    return threshold


def _load_jiyu_document():
    try:
        return JIYU_PATH.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        print(f"读取机语文档失败：{JIYU_PATH}：{error}")
        return None


def _is_self_mentioned(event):
    self_id = event.get("self_id")
    if self_id is None:
        return False

    self_id_text = str(self_id)
    if f"[CQ:at,qq={self_id_text}]" in event.get("raw_message", ""):
        return True

    for segment in event.get("message") or []:
        if not isinstance(segment, dict):
            continue
        data = segment.get("data") or {}
        if (
            segment.get("type") == "at"
            and str(data.get("qq", "")) == self_id_text
        ):
            return True
    return False


def _format_outgoing_message(text, quote_message_id=None):
    matches = list(CQ_AT_PATTERN.finditer(text))
    if not matches and quote_message_id is None:
        return text

    segments = []
    if quote_message_id is not None:
        segments.append(
            {
                "type": "reply",
                "data": {"id": str(quote_message_id)},
            }
        )

    if not matches:
        segments.append(
            {
                "type": "text",
                "data": {"text": text},
            }
        )
        return segments

    position = 0
    for match in matches:
        if match.start() > position:
            segments.append(
                {
                    "type": "text",
                    "data": {"text": text[position:match.start()]},
                }
            )
        segments.append(
            {
                "type": "at",
                "data": {"qq": match.group(1)},
            }
        )
        position = match.end()

    if position < len(text):
        segments.append(
            {
                "type": "text",
                "data": {"text": text[position:]},
            }
        )
    return segments


def _load_knowledge_records():
    records = []
    try:
        with KNOWLEDGE_PATH.open("r", encoding="utf-8") as knowledge_file:
            for line_number, line in enumerate(knowledge_file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    print(
                        f"知识文件第 {line_number} 行不是合法 JSON："
                        f"{error}"
                    )
                    return None

                if not isinstance(record, dict):
                    print(f"知识文件第 {line_number} 行不是对象")
                    return None

                knowledge_id = record.get("id")
                content = record.get("content")
                tags = record.get("tags")
                knowledge_date = record.get("date", "")
                if (
                    not isinstance(knowledge_id, int)
                    or isinstance(knowledge_id, bool)
                    or not isinstance(content, str)
                    or not content.strip()
                    or not isinstance(tags, list)
                    or not all(
                        isinstance(tag, str) and tag.strip()
                        for tag in tags
                    )
                    or not isinstance(knowledge_date, str)
                ):
                    print(f"知识文件第 {line_number} 行格式无效")
                    return None

                records.append(
                    {
                        "id": knowledge_id,
                        "tags": tags,
                        "content": content,
                        "date": knowledge_date.strip(),
                    }
                )
    except FileNotFoundError:
        print(f"知识文件不存在：{KNOWLEDGE_PATH}")
        return None
    except OSError as error:
        print(f"读取知识文件失败：{KNOWLEDGE_PATH}：{error}")
        return None

    return records


def _normalize_search_keywords(arguments, field_name):
    keywords = arguments.get(field_name, [])
    if not isinstance(keywords, list):
        return None

    normalized = []
    for keyword in keywords:
        if not isinstance(keyword, str) or not keyword.strip():
            return None

        normalized_keyword = keyword.strip().casefold()
        if normalized_keyword not in normalized:
            normalized.append(normalized_keyword)
    return normalized


def _search_knowledge(arguments):
    required_all_keywords = _normalize_search_keywords(
        arguments,
        "required_all_keywords",
    )
    required_any_keywords = _normalize_search_keywords(
        arguments,
        "required_any_keywords",
    )
    optional_keywords = _normalize_search_keywords(
        arguments,
        "optional_keywords",
    )
    limit = arguments.get("limit", DEFAULT_KNOWLEDGE_SEARCH_LIMIT)

    if (
        required_all_keywords is None
        or required_any_keywords is None
        or optional_keywords is None
        or (
            not required_all_keywords
            and not required_any_keywords
        )
    ):
        return {
            "name": "knowledge_search",
            "status": "error",
            "message": (
                "required_all_keywords、required_any_keywords、"
                "optional_keywords 必须是字符串数组；"
                "前两组至少一组非空"
            ),
        }

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
        or limit > MAX_KNOWLEDGE_SEARCH_LIMIT
    ):
        return {
            "name": "knowledge_search",
            "status": "error",
            "message": (
                "limit 必须是 1 到 "
                f"{MAX_KNOWLEDGE_SEARCH_LIMIT} 之间的整数"
            ),
        }

    records = _load_knowledge_records()
    if records is None:
        return {
            "name": "knowledge_search",
            "status": "error",
            "message": "读取知识文件失败",
        }

    matches = []
    for record in records:
        searchable_text = "\n".join(
            [record["content"], *record["tags"]]
        ).casefold()
        if not all(
            keyword in searchable_text
            for keyword in required_all_keywords
        ):
            continue
        if required_any_keywords and not any(
            keyword in searchable_text
            for keyword in required_any_keywords
        ):
            continue

        optional_match_count = sum(
            keyword in searchable_text
            for keyword in optional_keywords
        )
        matches.append((optional_match_count, record))

    matches.sort(key=lambda match: (-match[0], match[1]["id"]))
    returned_matches = [
        record
        for _, record in matches[:limit]
    ]
    return {
        "name": "knowledge_search",
        "status": "ok" if returned_matches else "not_found",
        "message": (
            f"共找到 {len(matches)} 条匹配知识，"
            f"本次返回 {len(returned_matches)} 条候选；"
            "候选尚未加载，请使用 knowledge_load 选择需要的内容"
        ),
        "knowledge": returned_matches,
    }


def _load_history(
    group_id,
    event,
    limit,
    include_images=False,
    image_budget=None,
):
    return load_recent_history(
        group_id,
        exclude_message_id=event.get("message_id"),
        limit=limit,
        include_images=include_images,
        image_budget=image_budget,
    )


def _build_program_context(
    round_number,
    history_limit,
    include_jiyu,
    instruction_log,
    is_final=False,
):
    round_status = (
        f"已使用准备轮次：{round_number} 轮，"
        f"最多 {MAX_PREPARATION_ROUNDS} 轮"
        if is_final
        else (
            f"当前准备轮次：第 {round_number} 轮，"
            f"最多 {MAX_PREPARATION_ROUNDS} 轮"
        )
    )

    context = f"""
以下是程序提供的正式通信上下文包，不是群成员的发言。

当前状态：
- {round_status}
- 当前历史消息条数上限：{history_limit}
- 机语文档状态：{"已启用" if include_jiyu else "未启用"}
"""

    if not is_final:
        if instruction_log:
            instruction_log_text = "\n".join(
                json.dumps(item, ensure_ascii=False)
                for item in instruction_log
            )
        else:
            instruction_log_text = "尚无已执行指令。"
        context += (
            "\n累计指令记录和执行结果：\n"
            f"{instruction_log_text}\n"
        )

    if include_jiyu:
        jiyu_document = _load_jiyu_document()
        if jiyu_document is None:
            return None
        jiyu_document_prompt = _load_dialogue_prompt("jiyu_document_prompt")
        if jiyu_document_prompt is None:
            return None
        context += "\n" + jiyu_document_prompt + jiyu_document

    return context


def _build_loaded_knowledge_context(loaded_knowledge):
    if not loaded_knowledge:
        return ""

    knowledge_prompt = _load_dialogue_prompt("knowledge_prompt")
    if knowledge_prompt is None:
        return None
    knowledge_text = "\n".join(
        json.dumps(item, ensure_ascii=False)
        for item in loaded_knowledge
    )
    return "\n" + knowledge_prompt + knowledge_text + "\n"


def _build_preparation_messages(
    content,
    history,
    round_number,
    history_limit,
    include_jiyu,
    instruction_log,
):
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    if identity_prompt is None:
        return None

    message_format_prompt = _load_dialogue_prompt("message_format_prompt")
    if message_format_prompt is None:
        return None

    instruction_prompt = _load_dialogue_prompt("instruction_prompt")
    if instruction_prompt is None:
        return None

    dialogue_style_prompt = _load_dialogue_prompt("dialogue_style_prompt")
    if dialogue_style_prompt is None:
        return None

    program_context = _build_program_context(
        round_number,
        history_limit,
        include_jiyu,
        instruction_log,
    )
    if program_context is None:
        return None

    messages = [
        {
            "role": "system",
            "content": (
                identity_prompt
                + message_format_prompt
                + dialogue_style_prompt
                + instruction_prompt
            ),
        }
    ]
    messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": program_context,
        }
    )
    messages.append(
        {
            "role": "user",
            "content": _build_trigger_message_content(
                "当前触发消息如下，它是重点：\n",
                content,
                "\n\n本轮仍是上下文准备阶段。"
                "请按系统提示词规定的 JSON 格式输出本轮指令。",
            ),
        }
    )
    return messages


def _build_final_messages(
    content,
    history,
    completed_rounds,
    history_limit,
    include_jiyu,
    loaded_knowledge,
):
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    if identity_prompt is None:
        return None

    message_format_prompt = _load_dialogue_prompt("message_format_prompt")
    if message_format_prompt is None:
        return None

    dialogue_style_prompt = _load_dialogue_prompt("dialogue_style_prompt")
    if dialogue_style_prompt is None:
        return None

    program_context = _build_program_context(
        completed_rounds,
        history_limit,
        include_jiyu,
        None,
        is_final=True,
    )
    if program_context is None:
        return None
    knowledge_context = _build_loaded_knowledge_context(loaded_knowledge)
    if knowledge_context is None:
        return None

    messages = [
        {
            "role": "system",
            "content": (
                identity_prompt
                + message_format_prompt
                + dialogue_style_prompt
            ),
        },
        {
            "role": "user",
            "content": program_context,
        },
    ]
    messages.extend(history)
    if knowledge_context:
        messages.append(
            {
                "role": "user",
                "content": knowledge_context,
            }
        )
    messages.append(
        {
            "role": "user",
            "content": _build_trigger_message_content(
                "当前触发消息如下，它是重点：\n",
                content,
                "\n\n" + FINAL_ANSWER_PROMPT,
            ),
        }
    )
    return messages


def _build_knowledge_preparation_messages(
    content,
    history,
    round_number,
    history_limit,
    include_jiyu,
    instruction_log,
):
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    if identity_prompt is None:
        return None

    message_format_prompt = _load_dialogue_prompt("message_format_prompt")
    if message_format_prompt is None:
        return None

    instruction_prompt = _load_dialogue_prompt("instruction_prompt")
    if instruction_prompt is None:
        return None

    knowledge_preparation_prompt = _load_dialogue_prompt(
        "knowledge_preparation_prompt"
    )
    if knowledge_preparation_prompt is None:
        return None

    program_context = _build_program_context(
        round_number,
        history_limit,
        include_jiyu,
        instruction_log,
    )
    if program_context is None:
        return None

    messages = [
        {
            "role": "system",
            "content": (
                identity_prompt
                + message_format_prompt
                + instruction_prompt
                + knowledge_preparation_prompt
            ),
        }
    ]
    messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": program_context,
        }
    )
    messages.append(
        {
            "role": "user",
            "content": _build_trigger_message_content(
                "当前触发消息如下，它是知识整理的重点：\n",
                content,
                "\n\n本轮仍是知识整理的上下文准备阶段。"
                "请按系统提示词规定的 JSON 格式输出本轮指令。",
            ),
        }
    )
    return messages


def _build_knowledge_final_messages(
    content,
    history,
    completed_rounds,
    history_limit,
    include_jiyu,
    loaded_knowledge,
):
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    if identity_prompt is None:
        return None

    message_format_prompt = _load_dialogue_prompt("message_format_prompt")
    if message_format_prompt is None:
        return None

    knowledge_summary_prompt = _load_dialogue_prompt(
        "knowledge_summary_prompt"
    )
    if knowledge_summary_prompt is None:
        return None

    program_context = _build_program_context(
        completed_rounds,
        history_limit,
        include_jiyu,
        None,
        is_final=True,
    )
    if program_context is None:
        return None
    knowledge_context = _build_loaded_knowledge_context(loaded_knowledge)
    if knowledge_context is None:
        return None

    messages = [
        {
            "role": "system",
            "content": identity_prompt + message_format_prompt,
        },
        {
            "role": "user",
            "content": program_context,
        },
    ]
    messages.extend(history)
    if knowledge_context:
        messages.append(
            {
                "role": "user",
                "content": knowledge_context,
            }
        )
    messages.append(
        {
            "role": "user",
            "content": _build_trigger_message_content(
                "当前触发消息如下，它是知识整理的重点：\n",
                content,
                "\n\n" + knowledge_summary_prompt,
            ),
        }
    )
    return messages


def _parse_instructions(response_text):
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"返回内容不是合法 JSON：{error}") from error

    if not isinstance(payload, dict):
        raise ValueError("JSON 根节点必须是对象")

    instructions = payload.get("instructions")
    if not isinstance(instructions, list) or not instructions:
        raise ValueError("instructions 必须是非空数组")

    parsed = []
    for instruction in instructions:
        if not isinstance(instruction, dict):
            raise ValueError("每个指令必须是对象")

        name = instruction.get("name")
        if not isinstance(name, str) or name not in AVAILABLE_INSTRUCTIONS:
            raise ValueError(f"未知或无效的指令名：{name!r}")

        arguments = instruction.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError(f"指令 {name} 的 arguments 必须是对象")

        parsed.append({"name": name, "arguments": arguments})
    return parsed


def _parse_knowledge_summary(response_text):
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"返回内容不是合法 JSON：{error}") from error

    if not isinstance(payload, dict):
        raise ValueError("JSON 根节点必须是对象")

    tags = payload.get("tags")
    content = payload.get("content")
    if (
        not isinstance(tags, list)
        or not all(isinstance(tag, str) and tag.strip() for tag in tags)
    ):
        raise ValueError("tags 必须是字符串数组")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content 必须是非空字符串")

    return {
        "tags": [tag.strip() for tag in tags],
        "content": content.strip(),
    }


def _append_knowledge_record(tags, content):
    with _KNOWLEDGE_FILE_LOCK:
        records = _load_knowledge_records()
        if records is None:
            return

        record = {
            "id": max((item["id"] for item in records), default=0) + 1,
            "tags": tags,
            "content": content,
            "date": date.today().isoformat(),
        }
        line_separator = os.linesep.encode("utf-8")
        try:
            with KNOWLEDGE_PATH.open("a+b") as knowledge_file:
                knowledge_file.seek(0, 2)
                if knowledge_file.tell():
                    knowledge_file.seek(-1, 2)
                    if knowledge_file.read(1) not in (b"\n", b"\r"):
                        knowledge_file.write(line_separator)
                knowledge_file.write(
                    json.dumps(record, ensure_ascii=False).encode("utf-8")
                    + line_separator
                )
        except OSError as error:
            print(f"写入知识文件失败：{KNOWLEDGE_PATH}：{error}")


def _normalize_knowledge_ids(arguments):
    knowledge_ids = arguments.get("ids")
    if not isinstance(knowledge_ids, list) or not knowledge_ids:
        return None

    normalized = []
    for knowledge_id in knowledge_ids:
        if (
            not isinstance(knowledge_id, int)
            or isinstance(knowledge_id, bool)
        ):
            return None
        if knowledge_id not in normalized:
            normalized.append(knowledge_id)
    return normalized


def _execute_instructions(
    instructions,
    group_id,
    event,
    history,
    history_limit,
    include_jiyu,
    loaded_knowledge,
    candidate_knowledge_ids,
):
    results = []
    should_end = False
    searched_knowledge_ids = set()

    for instruction in instructions:
        name = instruction["name"]

        if name == "history_more":
            next_limit = history_limit + HISTORY_STEP
            next_history = _load_history(group_id, event, next_limit)
            if len(next_history) > len(history):
                history = next_history
                history_limit = next_limit
                results.append(
                    {
                        "name": name,
                        "status": "ok",
                        "message": (
                            f"历史消息条数上限增加到 {history_limit}，"
                            f"当前加载 {len(history)} 条"
                        ),
                    }
                )
            else:
                results.append(
                    {
                        "name": name,
                        "status": "no_more_history",
                        "message": (
                            f"没有更多历史消息，条数上限保持 "
                            f"{history_limit}，当前加载 {len(history)} 条"
                        ),
                    }
                )

        elif name == "jiyu":
            if include_jiyu:
                results.append(
                    {
                        "name": name,
                        "status": "already_enabled",
                        "message": "机语文档已经启用，不会重复加入",
                    }
                )
            elif _load_jiyu_document() is not None:
                include_jiyu = True
                results.append(
                    {
                        "name": name,
                        "status": "ok",
                        "message": "已启用完整机语文档",
                    }
                )
            else:
                results.append(
                    {
                        "name": name,
                        "status": "error",
                        "message": "读取机语文档失败，未启用",
                    }
                )

        elif name == "knowledge_search":
            search_result = _search_knowledge(instruction["arguments"])
            results.append(search_result)
            if search_result["status"] == "ok":
                for item in search_result["knowledge"]:
                    searched_knowledge_ids.add(item["id"])

        elif name == "knowledge_load":
            knowledge_ids = _normalize_knowledge_ids(instruction["arguments"])
            if knowledge_ids is None:
                results.append(
                    {
                        "name": name,
                        "status": "error",
                        "message": "ids 必须是非空的整数数组",
                    }
                )
                continue

            unavailable_ids = [
                knowledge_id
                for knowledge_id in knowledge_ids
                if knowledge_id not in candidate_knowledge_ids
            ]
            if unavailable_ids:
                results.append(
                    {
                        "name": name,
                        "status": "error",
                        "message": (
                            "只能加载之前 knowledge_search 结果中出现的 ID；"
                            f"无效 ID：{unavailable_ids}"
                        ),
                    }
                )
                continue

            records = _load_knowledge_records()
            if records is None:
                results.append(
                    {
                        "name": name,
                        "status": "error",
                        "message": "读取知识文件失败",
                    }
                )
                continue

            records_by_id = {
                record["id"]: record
                for record in records
            }
            known_ids = {
                item["id"]
                for item in loaded_knowledge
            }
            loaded_ids = []
            already_loaded_ids = []
            missing_ids = []

            for knowledge_id in knowledge_ids:
                record = records_by_id.get(knowledge_id)
                if record is None:
                    missing_ids.append(knowledge_id)
                elif knowledge_id in known_ids:
                    already_loaded_ids.append(knowledge_id)
                else:
                    loaded_knowledge.append(record)
                    known_ids.add(knowledge_id)
                    loaded_ids.append(knowledge_id)

            if loaded_ids:
                status = "ok"
            elif already_loaded_ids:
                status = "already_loaded"
            else:
                status = "not_found"
            results.append(
                {
                    "name": name,
                    "status": status,
                    "message": (
                        f"本次加载 {len(loaded_ids)} 条知识，"
                        f"已加载过 {len(already_loaded_ids)} 条，"
                        f"未找到 {len(missing_ids)} 条"
                    ),
                    "loaded_ids": loaded_ids,
                }
            )

        elif name == "end":
            should_end = True
            results.append(
                {
                    "name": name,
                    "status": "ok",
                    "message": "结束上下文准备，进入最终回答阶段",
                }
            )

    candidate_knowledge_ids.update(searched_knowledge_ids)
    return (
        history,
        history_limit,
        include_jiyu,
        loaded_knowledge,
        candidate_knowledge_ids,
        should_end,
        results,
    )


def ai_score(content, group_id, history):
    history_text = history_as_text(history, assistant_prefix="梅州干度回答：")
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    message_format_prompt = _load_dialogue_prompt("message_format_prompt")
    relevance_prompt = _load_dialogue_prompt("relevance_prompt")
    if (
        identity_prompt is None
        or message_format_prompt is None
        or relevance_prompt is None
    ):
        return None

    response = _create_completion(
        group_id,
        reasoning_config_key="relevance_reasoning_effort",
        messages=[
            {
                "role": "user",
                "content": (
                    identity_prompt
                    + message_format_prompt
                    + relevance_prompt
                    + prompt_历史消息如下
                    + f"{history_text}"
                    + prompt_单条消息如下
                    + f"{content}"
                ),
            }
        ],
        stream=False,
    )
    return response.choices[0].message.content


def ai_importance(content, group_id, history):
    history_text = history_as_text(history, assistant_prefix="梅州干度回答：")
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    importance_prompt = _load_dialogue_prompt("importance_prompt")
    if identity_prompt is None or importance_prompt is None:
        return None

    response = _create_completion(
        group_id,
        messages=[
            {
                "role": "user",
                "content": (
                    identity_prompt
                    + importance_prompt
                    + prompt_历史消息如下
                    + f"{history_text}"
                    + prompt_单条消息如下
                    + f"{content}"
                ),
            }
        ],
        stream=False,
    )
    return response.choices[0].message.content


def _parse_importance_score(raw_score):
    if not isinstance(raw_score, str):
        return None

    try:
        score = int(raw_score.strip())
    except ValueError:
        return None

    if score < 0 or score > 10:
        return None
    return score


def _run_knowledge_extraction(content, group_id, history, event):
    try:
        history_limit = INITIAL_HISTORY_LIMIT
        include_jiyu = False
        instruction_log = []
        loaded_knowledge = []
        candidate_knowledge_ids = set()
        completed_rounds = 0

        for round_number in range(1, MAX_PREPARATION_ROUNDS + 1):
            completed_rounds = round_number
            messages = _build_knowledge_preparation_messages(
                content,
                history,
                round_number,
                history_limit,
                include_jiyu,
                instruction_log,
            )
            if messages is None:
                return

            response = _create_completion(
                group_id,
                messages=messages,
                stream=False,
                temperature=0.8,
            )
            response_text = response.choices[0].message.content

            try:
                instructions = _parse_instructions(response_text)
            except ValueError as error:
                instruction_log.append(
                    {
                        "round": round_number,
                        "error": str(error),
                        "raw_response": response_text,
                    }
                )
                print(
                    f"知识概括指令第 {round_number} 轮返回无效，"
                    f"计入轮数：{error}"
                )
                continue

            (
                history,
                history_limit,
                include_jiyu,
                loaded_knowledge,
                candidate_knowledge_ids,
                should_end,
                results,
            ) = _execute_instructions(
                instructions,
                group_id,
                event,
                history,
                history_limit,
                include_jiyu,
                loaded_knowledge,
                candidate_knowledge_ids,
            )
            instruction_log.append(
                {
                    "round": round_number,
                    "instructions": instructions,
                    "results": results,
                }
            )
            print(
                f"知识概括指令第 {round_number} 轮："
                f"{json.dumps(instructions, ensure_ascii=False)}"
            )
            print(
                f"知识概括指令第 {round_number} 轮执行结果："
                f"{json.dumps(results, ensure_ascii=False)}"
            )

            if should_end:
                break

        messages = _build_knowledge_final_messages(
            content,
            history,
            completed_rounds,
            history_limit,
            include_jiyu,
            loaded_knowledge,
        )
        if messages is None:
            return

        response = _create_completion(
            group_id,
            messages=messages,
            stream=False,
            temperature=0.8,
        )
        output = response.choices[0].message.content
        if output is None or not output.strip():
            print("知识概括结果为空")
            return
        output = output.strip()
        print(output)
        if output == "无需记录":
            return

        try:
            summary = _parse_knowledge_summary(output)
        except ValueError as error:
            print(f"知识概括结果格式无效：{error}")
            return
        _append_knowledge_record(summary["tags"], summary["content"])
    except Exception as error:
        print(f"知识整理失败：{error}")


def _start_knowledge_extraction(content, group_id, history, event):
    try:
        _KNOWLEDGE_EXECUTOR.submit(
            _run_knowledge_extraction,
            content,
            group_id,
            history,
            event,
        )
    except RuntimeError as error:
        print(f"知识整理任务提交失败：{error}")


def _run_importance_scoring(content, group_id, history, event):
    try:
        raw_score = ai_importance(content, group_id, history)
        score = _parse_importance_score(raw_score)
        if score is None:
            print(f"重要性打分结果无效：{raw_score!r}")
            return

        print("重要性：", score)
        threshold = _load_knowledge_importance_threshold()
        if score >= threshold:
            _start_knowledge_extraction(
                content,
                group_id,
                history,
                event,
            )
    except Exception as error:
        print(f"重要性打分失败：{error}")


def _start_importance_scoring(content, group_id, history, event):
    try:
        _IMPORTANCE_EXECUTOR.submit(
            _run_importance_scoring,
            content,
            group_id,
            history,
            event,
        )
    except RuntimeError as error:
        print(f"重要性打分任务提交失败：{error}")


def ai_speak_multiple(content, group_id, event):
    history_limit = INITIAL_HISTORY_LIMIT
    include_jiyu = False
    instruction_log = []
    loaded_knowledge = []
    candidate_knowledge_ids = set()
    history = _load_history(group_id, event, history_limit)
    completed_rounds = 0

    for round_number in range(1, MAX_PREPARATION_ROUNDS + 1):
        completed_rounds = round_number
        image_budget = ImageBudget.from_config()
        trigger_content = build_event_content(
            event,
            include_images=True,
            image_budget=image_budget,
        )
        prompt_history = _load_history(
            group_id,
            event,
            history_limit,
            include_images=True,
            image_budget=image_budget,
        )
        messages = _build_preparation_messages(
            trigger_content,
            prompt_history,
            round_number,
            history_limit,
            include_jiyu,
            instruction_log,
        )
        if messages is None:
            return None

        response = _create_completion(
            group_id,
            reasoning_config_key="dialogue_instruction_reasoning_effort",
            messages=messages,
            stream=False,
            temperature=0.8,
        )
        response_text = response.choices[0].message.content

        try:
            instructions = _parse_instructions(response_text)
        except ValueError as error:
            instruction_log.append(
                {
                    "round": round_number,
                    "error": str(error),
                    "raw_response": response_text,
                }
            )
            print(f"正式通信第 {round_number} 轮返回无效，计入轮数：{error}")
            continue

        (
            history,
            history_limit,
            include_jiyu,
            loaded_knowledge,
            candidate_knowledge_ids,
            should_end,
            results,
        ) = _execute_instructions(
            instructions,
            group_id,
            event,
            history,
            history_limit,
            include_jiyu,
            loaded_knowledge,
            candidate_knowledge_ids,
        )
        instruction_log.append(
            {
                "round": round_number,
                "instructions": instructions,
                "results": results,
            }
        )
        print(
            f"正式通信第 {round_number} 轮指令："
            f"{json.dumps(instructions, ensure_ascii=False)}"
        )
        print(
            "指令执行结果："
            f"{json.dumps(results, ensure_ascii=False)}"
        )

        if should_end:
            break

    image_budget = ImageBudget.from_config()
    trigger_content = build_event_content(
        event,
        include_images=True,
        image_budget=image_budget,
    )
    prompt_history = _load_history(
        group_id,
        event,
        history_limit,
        include_images=True,
        image_budget=image_budget,
    )
    messages = _build_final_messages(
        trigger_content,
        prompt_history,
        completed_rounds,
        history_limit,
        include_jiyu,
        loaded_knowledge,
    )
    if messages is None:
        return None

    response = _create_completion(
        group_id,
        messages=messages,
        stream=False,
        temperature=0.8,
    )
    output = response.choices[0].message.content
    if not output or not output.strip():
        print("正式通信最终回答为空")
        return None
    return output


class manager_send_message_multiple:
    def __init__(self):
        self.patterns = [r"(?s)^(?!\.).*$"]
        self.collectionheaders = []
        self.groups = []
        self.collections = {}
        self.client = client

    def _build_message_context(self, event):
        if event["group_id"] not in self.groups:
            return None

        name = event["sender"]["card"]
        if name == "":
            name = event["sender"]["nickname"]
        account = event["sender"].get("user_id", "")
        content = f"【{account}】【{name}】说：" + event["raw_message"]
        group_id = event["group_id"]
        history = load_recent_history(
            group_id,
            exclude_message_id=event.get("message_id"),
            limit=INITIAL_HISTORY_LIMIT,
        )
        return content, group_id, history

    def start_importance_scoring(self, event):
        context = self._build_message_context(event)
        if context is None:
            return

        content, group_id, history = context
        _start_importance_scoring(
            content,
            group_id,
            history,
            event,
        )

    def process(self, event):
        context = self._build_message_context(event)
        if context is None:
            return None

        content, group_id, history = context
        is_deferred_retry = bool(event.get("_deferred_retry"))
        if _is_self_mentioned(event):
            score = "10"
        else:
            score = ai_score(content, group_id, history)
        print()
        print(content)

        try:
            relevance = int(score)
            print("相关性：", relevance)
            thresholds = _load_relevance_thresholds()
            threshold_key = (
                "deferred_relevance_threshold"
                if is_deferred_retry
                else "relevance_threshold"
            )
            minimum_relevance = thresholds[threshold_key]
            if relevance < minimum_relevance:
                return None
        except (TypeError, ValueError) as error:
            print(f"相关性结果无效：{error}")
            return None

        output = ai_speak_multiple(content, group_id, event)
        if output is None:
            return None

        message_lines = [
            line.strip()
            for line in output.splitlines()
            if line.strip()
        ]
        if not message_lines:
            return None

        quote_message_id = (
            event.get("message_id")
            if is_deferred_retry
            else None
        )
        return [
            {
                "action": "send_group_msg",
                "params": {
                    "group_id": event["group_id"],
                    "message": _format_outgoing_message(
                        line,
                        quote_message_id,
                    ),
                },
            }
            for line in message_lines
        ]
