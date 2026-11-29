# meizhougandu

一个基于 OneBot v11 的 QQ 群聊机器人，支持多轮上下文对话、消息记录、机语翻译、知识检索和图片历史。

## 项目状态

消息保存和知识搜索目前仍是半成品，功能和数据结构可能继续调整，暂不适合视为完整、稳定的生产功能。

## 项目来源

本项目最初基于 [Milo-Dakota/nyabot](https://github.com/Milo-Dakota/nyabot)。

当前版本已对对话流程、消息存储、翻译、知识整理和配置系统进行了较大重构，功能与使用方式以本 README 为准。

## 功能概览

- 群聊对话：先进行相关性判断，再进入多轮上下文准备和最终回答。
- 上下文指令：AI 可以按需加载更多历史、机语文档和知识记录。
- 消息保存：按群保存收到的消息，以及机器人成功发送的消息。
- 图片历史：保存群聊图片，并在后续上下文中按限制作为附件发送给模型。
- 机语翻译：支持机语翻译、翻回、注释及组合模式。
- 知识库：根据消息重要性异步整理知识，按关键词搜索并按 ID 加载。
- 分组队列：每个群独立维护普通对话队列和延迟对话队列。
- 配置读取：大部分提示词、阈值和发送策略在每次使用时重新读取，可修改配置后直接生效。

## 运行环境

- Python 3.10+
- NapCat 或其他兼容 OneBot v11 的实现
- 一个兼容 OpenAI Chat Completions 格式的 AI 接口

当前启用的管理器不会向 MongoDB 写入业务数据，聊天记录、知识和图片都保存在本地文件中，因此运行时不需要启动 MongoDB 服务。

项目入口仍保留了旧版数据库兼容代码，所以 `requirements.txt` 中仍包含 `pymongo`。

## 安装

```powershell
python -m pip install -r requirements.txt
```

## 配置

复制示例配置：

```powershell
Copy-Item ai_config.example.yaml ai_config.yaml
Copy-Item config.example.yaml config.yaml
```

`ai_config.yaml` 用于配置 AI 接口：

- `api_key`：接口密钥
- `base_url`：兼容 OpenAI 的服务地址
- `model`：模型名称
- 各类请求的思考强度
- 对话与翻译超时时间
- 重试次数
- 历史图片数量和大小限制

修改 `api_key`、`base_url`、`model` 或客户端超时后，需要重启程序。

`config.yaml` 用于选择启用的管理器和目标群号：

```yaml
managers:
  manager_send_message_multiple:
    enabled: true
    groups: []

  manager_save_message:
    enabled: true
    groups: []

  manager_translate:
    enabled: true
    groups: []
```

每个管理器都需要在 `groups` 中填写允许工作的群号。

## 提示词与策略配置

- `managers/dialogue_prompts.yaml`：身份、对话风格、消息格式、指令说明，以及相关性、重要性和知识整理提示词。
- `managers/translate_prompts.yaml`：翻译、注释和翻回使用的追加提示词。
- `managers/message_config.yaml`：多条消息发送间隔、队列上限、相关性阈值和知识重要性阈值。
- `managers/机语.md`：机语文档。公开仓库中为空文件，本地使用时自行填写。

提示词、阈值和发送间隔会在每次使用时重新读取。修改这些文件通常不需要重启。

使用前请把 `dialogue_prompts.yaml` 中的机器人 QQ 号占位值替换为自己的账号。

## 启动

```powershell
python main.py
```

程序默认在以下地址提供 OneBot v11 WebSocket 服务：

```text
ws://127.0.0.1:40023
```

让 NapCat 或兼容 OneBot v11 的实现连接到该地址即可。

仓库中的 `docker-compose-server.yml` 是 NapCat 示例，使用前需要根据本机目录、端口和网络环境调整。

## 群聊对话流程

普通群消息会先经过相关性判断：

- 未达到阈值：不回复。
- 达到阈值：进入该群独立的对话队列。
- 队列已满：排队最久的消息会转入延迟队列，之后以更高阈值重新判断。

正式对话会先进入上下文准备阶段。AI 可以按需提出以下指令：

- `history_more`：继续向更早方向加载历史消息。
- `jiyu`：加载机语文档。
- `knowledge_search`：按关键词搜索知识候选。
- `knowledge_load`：从搜索结果中选择真正相关的知识。
- `end`：结束准备阶段并生成最终回答。

最终回答如果包含多行，会按行拆成多条消息发送。

## 机语翻译

翻译管理器支持以下触发方式：

```text
.翻译 内容
.翻译翻回 内容
.翻译注释 内容
.翻译注释翻回 内容
.翻译翻回注释 内容
```

命令后也可以使用换行代替空格。翻译会引用触发命令的原消息进行回复。

## 知识库

知识保存在：

```text
managers/knowledge.jsonl
```

每条知识包含正文、标签、日期和数字 ID。高重要性消息会在后台触发独立的多轮整理流程，将可长期保存的信息概括后写入知识文件。

知识搜索区分：

- 必须全部命中的关键词
- 命中任意一个即可的关键词
- 只用于结果排序的可选关键词

搜索只返回候选，AI 还需要通过 `knowledge_load` 明确选择要加载的条目。

## 运行数据

程序运行时会在 `managers/` 下生成：

- `群聊记录_<群号>.jsonl`：收到的消息和机器人成功发送的消息
- `knowledge.jsonl`：知识库
- `image_attachments/`：群聊图片附件

这些文件可能包含真实群号、账号、聊天内容和图片，不应上传到公开仓库。

## 配置热更新

以下内容在每次使用时读取，修改后通常立即生效：

- 对话和翻译提示词
- 机语文档
- 知识库
- 队列上限
- 相关性阈值
- 重要性阈值
- 多条消息发送间隔
- 各请求的思考强度

AI 客户端初始化参数和客户端超时仍然需要重启程序才能生效。

## 公开仓库注意事项

上传前请确认不包含以下本地内容：

- `ai_config.yaml`
- `config.yaml`
- `managers/机语.md` 中填写过的私有内容
- `managers/群聊记录_*.jsonl`
- `managers/knowledge.jsonl`
- `managers/image_attachments/`
- `managers/global_variable.py`
- `tarots/`

拖动上传时 GitHub 不会读取 `.gitignore`，请只选择公开源码、示例配置和空的 `managers/机语.md`。
