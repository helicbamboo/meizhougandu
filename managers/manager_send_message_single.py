import json
from pathlib import Path
from bson import json_util
from datetime import datetime
import re
import yaml
from ai_client import MODEL, client
from message_history import history_as_text, load_recent_history


DIALOGUE_PROMPTS_PATH = Path(__file__).with_name("dialogue_prompts.yaml")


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

class manager_send_message_single:
    def __init__(self):
        #self.patterns = [r"^\.总结 (\d+)$"]
        self.patterns = [r"(?s)^(?!\.).*$"]
        self.collectionheaders = []
        self.groups = [] 
        self.collections = {}
        self.client = client

    def process(self, event):
        print()
        if event['group_id'] not in self.groups:
            return None
        print("收到消息！")
        #print(event)

        name=event['sender']['card']
        if name=="":
            name=event['sender']['nickname']
        messages = f'【{name}】说：'+event['raw_message']
        print(messages)

        group_id = event["group_id"]
        history = load_recent_history(
            group_id,
            exclude_message_id=event.get("message_id"),
        )
        score = ai_score(messages, group_id, history)
        output=score
        """"""
        信息量=ai_importance(messages, group_id, history)
        print('信息量：',信息量)
        是否不回答=False
        try:
            相关性=int(score)
            print("相关性：",相关性)
            if 相关性>=6:
                output=ai_speak(messages, group_id, history, name)
                print("回复：",output)
            else:
                是否不回答=True
            
            if 是否不回答:
                return None
        except Exception as e:
            print(e)
        
        response = {
            "action": "send_group_msg",
            "params": {
                "group_id": event["group_id"],
                "message": "单条版："+output
            }
        }
        return response

def ai_score(content, group_id, history):
    history_text = history_as_text(history, assistant_prefix="梅州干度回答：")
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    relevance_prompt = _load_dialogue_prompt("relevance_prompt")
    if identity_prompt is None or relevance_prompt is None:
        return None

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": identity_prompt+relevance_prompt+prompt_历史消息如下+f"{history_text}"+prompt_单条消息如下+f"{content}"
            }
        ],
        stream=False
    )
    return response.choices[0].message.content

def ai_speak(content, group_id, history, name="有人"):
    history_text = history_as_text(history, assistant_prefix="梅州干度回答：")
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    dialogue_style_prompt = _load_dialogue_prompt("dialogue_style_prompt")
    if identity_prompt is None or dialogue_style_prompt is None:
        return None

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": identity_prompt+dialogue_style_prompt+prompt_历史消息如下+f"{history_text}{prompt_单条消息如下}{content}"
            }
        ],
        stream=False,
        temperature=1
    )
    print(f"{history_text}")
    return response.choices[0].message.content

def ai_importance(content, group_id, history):
    history_text = history_as_text(history, assistant_prefix="梅州干度回答：")
    identity_prompt = _load_dialogue_prompt("identity_prompt")
    importance_prompt = _load_dialogue_prompt("importance_prompt")
    if identity_prompt is None or importance_prompt is None:
        return None

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": identity_prompt+importance_prompt+prompt_历史消息如下+f"{history_text}"+prompt_单条消息如下+f"{content}"
            }
        ],
        stream=False
    )
    return response.choices[0].message.content

prompt_历史消息如下 = """
群里的【消息记录】如下，仅供你参考：
"""

prompt_单条消息如下 = """

有人刚才对你发的这条消息内容如下，它是重点：
"""

