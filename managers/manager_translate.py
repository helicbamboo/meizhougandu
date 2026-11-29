import json
from bson import json_util
from datetime import datetime
from hashlib import sha256
import re
from pathlib import Path
import yaml
from ai_client import (
    MODEL,
    TRANSLATION_REQUEST_TIMEOUT_SECONDS,
    client,
    load_reasoning_effort,
)

message_list = []

TRANSLATION_COMMAND_RE = re.compile(
    r"(?s)^\.翻译(注释翻回|翻回注释|注释|翻回)?(?: |\r\n|\r|\n)(.+)$",
)
TRANSLATION_MODES = {
    None: "translate",
    "注释": "annotation",
    "翻回": "back",
    "注释翻回": "annotation_back",
    "翻回注释": "back_annotation",
}


def message_list_string():
    string_message_list = ""
    for i in message_list:
        string_message_list += i + "\n"
    return string_message_list


class manager_translate:
    def __init__(self):
        self.patterns = [TRANSLATION_COMMAND_RE.pattern]
        self.collectionheaders = []
        self.groups = [] 
        self.collections = {}
        self.client = client

    def process(self, event):
        print()

        if event['group_id'] not in self.groups:
            return None
        print("收到翻译要求！")
        print(event)

        name=event['sender']['card']
        if name=="":
            name=event['sender']['nickname']

        command_match = TRANSLATION_COMMAND_RE.match(event["raw_message"])
        if command_match is None:
            return None
        mode = TRANSLATION_MODES[command_match.group(1)]
        messages = command_match.group(2)
        print(messages)

        if mode == "annotation":
            output = ai_translate_annotation(messages, event["group_id"])
        elif mode == "back":
            output = ai_translate_back(messages, event["group_id"])
        elif mode == "annotation_back":
            output = ai_translate_annotation_back(messages, event["group_id"])
        elif mode == "back_annotation":
            output = ai_translate_back_annotation(messages, event["group_id"])
        else:
            output = _translate_to_jiyu(messages, event["group_id"])
        if output is None:
            return None

        message_id = event.get("message_id")
        if message_id:
            message = [
                {"type": "reply", "data": {"id": str(message_id)}},
                {"type": "text", "data": {"text": output}},
            ]
        else:
            message = output

        response = {
            "action": "send_group_msg",
            "params": {
                "group_id": event["group_id"],
                "message": message
            }
        }
        return response

PROMPT_PATH = Path(__file__).with_name("机语.md")
PROMPT_CONFIG_PATH = Path(__file__).with_name("translate_prompts.yaml")

def load_prompt_suffix(prompt_key):
    try:
        config = yaml.safe_load(
            PROMPT_CONFIG_PATH.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        print(f"翻译提示词配置文件不存在：{PROMPT_CONFIG_PATH}")
        return None
    except (OSError, yaml.YAMLError) as error:
        print(f"读取翻译提示词配置失败：{PROMPT_CONFIG_PATH}：{error}")
        return None

    if not isinstance(config, dict):
        print(f"翻译提示词配置格式无效：{PROMPT_CONFIG_PATH}")
        return None

    prompt_suffix = config.get(prompt_key)
    if not isinstance(prompt_suffix, str) or not prompt_suffix.strip():
        print(
            f"翻译提示词配置无效或为空："
            f"{PROMPT_CONFIG_PATH}，键名：{prompt_key}"
        )
        return None
    return prompt_suffix

def _join_translation_results(*results):
    return "\n\n".join(result.rstrip("\r\n") for result in results)


def _translate_to_jiyu(content, group_id):
    translate_suffix = load_prompt_suffix("translate_suffix")
    if translate_suffix is None:
        return None
    translated = ai_translate(
        content,
        group_id,
        translate_suffix,
        "manager_translate",
    )
    if translated is not None:
        print("第一轮翻译结果：")
        print(translated)
    return translated


def _apply_translation_prompt(
    content,
    group_id,
    prompt_key,
    session_name,
):
    prompt_suffix = load_prompt_suffix(prompt_key)
    if prompt_suffix is None:
        return None
    return ai_translate(
        content,
        group_id,
        prompt_suffix,
        session_name,
    )


def ai_translate_annotation(content, group_id):
    translated = _translate_to_jiyu(content, group_id)
    if translated is None:
        return None

    annotated = _apply_translation_prompt(
        translated,
        group_id,
        "annotation_suffix",
        "manager_translate_annotation",
    )
    if annotated is None:
        return None
    print("注释结果：")
    print(annotated)
    return _join_translation_results(translated, annotated)


def ai_translate_back(content, group_id):
    translated = _translate_to_jiyu(content, group_id)
    if translated is None:
        return None

    translated_back = _apply_translation_prompt(
        translated,
        group_id,
        "translate_back_suffix",
        "manager_translate_back",
    )
    if translated_back is None:
        return None
    print("翻回内容：")
    print(translated_back)
    return _join_translation_results(translated, translated_back)


def ai_translate_annotation_back(content, group_id):
    translated = _translate_to_jiyu(content, group_id)
    if translated is None:
        return None

    annotated = _apply_translation_prompt(
        translated,
        group_id,
        "annotation_suffix",
        "manager_translate_annotation",
    )
    translated_back = _apply_translation_prompt(
        translated,
        group_id,
        "translate_back_suffix",
        "manager_translate_back",
    )
    if annotated is None or translated_back is None:
        return None
    print("注释结果：")
    print(annotated)
    print("翻回内容：")
    print(translated_back)
    return _join_translation_results(translated, annotated, translated_back)


def ai_translate_back_annotation(content, group_id):
    translated = _translate_to_jiyu(content, group_id)
    if translated is None:
        return None

    translated_back = _apply_translation_prompt(
        translated,
        group_id,
        "translate_back_suffix",
        "manager_translate_back",
    )
    annotated = _apply_translation_prompt(
        translated,
        group_id,
        "annotation_suffix",
        "manager_translate_annotation",
    )
    if translated_back is None or annotated is None:
        return None
    print("翻回内容：")
    print(translated_back)
    print("注释结果：")
    print(annotated)
    return _join_translation_results(translated, translated_back, annotated)


def ai_translate(content, group_id, prompt_suffix, session_name):
    prompt01 = PROMPT_PATH.read_text(encoding="utf-8") + prompt_suffix
    session_id = "ses_" + sha256(
        f"nyabot-main:{session_name}:{group_id}".encode("utf-8")
    ).hexdigest()

    response = client.chat.completions.create(
        model=MODEL,
        reasoning_effort=load_reasoning_effort(
            "translation_reasoning_effort",
            "low",
        ),
        messages=[
            {
                "role": "user",
                "content": prompt01 + f"{content}"
            }
        ],
        stream=False,
        timeout=TRANSLATION_REQUEST_TIMEOUT_SECONDS,
        extra_headers={
            "User-Agent": "nyabot/1.0",
            "x-opencode-session": session_id,
        }
    )
    return response.choices[0].message.content
