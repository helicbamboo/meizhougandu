import sys
import asyncio
import json
from collections import deque
from websockets import serve
from pymongo import MongoClient
import yaml
import importlib
import re
import uuid

TRANSLATION_CONCURRENCY_LIMIT = 3

sys.path.append("managers")

client = MongoClient("mongodb://localhost:27017")

db = client["Nyabot"]

with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

managers = {}
triggers = {}

for manager_name, manager_config in config['managers'].items():
    if manager_config.get('enabled', True):

            # 动态导入模块（假设文件在managers文件夹下）
            module = importlib.import_module(f'managers.{manager_name}')
            # 获取类（假设类名和文件名一样）
            manager_class = getattr(module, manager_name)
            # 创建实例
            instance = manager_class()
            managers[manager_name] = instance
            

            for pattern in instance.patterns:
                if pattern not in triggers:
                    triggers[pattern] = []
                triggers[pattern].append(manager_name)
            
            instance.groups = manager_config.get('groups', [])

            for group in instance.groups:
                instance.collections[group] = {}
                for header in instance.collectionheaders:
                    instance.collections[group][header] = db[f"{header}_{group}"]

            print(f"✓ 已加载: {manager_name}")



async def handle_websocket(websocket):
    pending_outgoing = {}
    processing_tasks = set()
    translation_semaphore = asyncio.Semaphore(
        TRANSLATION_CONCURRENCY_LIMIT
    )
    conversation_queues = {}
    deferred_conversation_queues = {}
    conversation_workers = {}
    send_lock = asyncio.Lock()

    def load_multi_message_interval_seconds():
        with open(
            'managers/message_config.yaml',
            'r',
            encoding='utf-8',
        ) as f:
            message_config = yaml.safe_load(f) or {}
        return float(
            message_config.get("multi_message_interval_seconds", 0.1)
        )

    def load_queue_limit(config_key):
        with open(
            'managers/message_config.yaml',
            'r',
            encoding='utf-8',
        ) as f:
            message_config = yaml.safe_load(f) or {}
        limit = message_config.get(config_key, 10)
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            print(
                f"{config_key} 必须是正整数，"
                "当前改用默认值 10"
            )
            return 10
        return limit

    async def send_action(response, source):
        if isinstance(response, list):
            for index, item in enumerate(response):
                if index:
                    await asyncio.sleep(
                        load_multi_message_interval_seconds()
                    )
                await send_action(item, source)
            return

        if not response or response.get("action") != "send_group_msg":
            async with send_lock:
                await websocket.send(json.dumps(response))
            return

        echo = f"nyabot-{uuid.uuid4().hex}"
        request = {**response, "echo": echo}
        pending_outgoing[echo] = {
            "request": request,
            "source": source,
        }
        try:
            async with send_lock:
                await websocket.send(json.dumps(request))
        except Exception:
            pending_outgoing.pop(echo, None)
            raise

    async def process_translation(manager_name, event):
        manager = managers[manager_name]
        async with translation_semaphore:
            response = await asyncio.to_thread(manager.process, event)
            await send_action(response, manager_name)

    def get_group_queues(group_id):
        return (
            conversation_queues.setdefault(group_id, deque()),
            deferred_conversation_queues.setdefault(group_id, deque()),
        )

    async def run_conversation_queue(group_id):
        conversation_queue, deferred_conversation_queue = get_group_queues(
            group_id
        )
        while conversation_queue or deferred_conversation_queue:
            if conversation_queue:
                manager_name, event = conversation_queue.popleft()
                queued_event = event
            else:
                manager_name, event = (
                    deferred_conversation_queue.popleft()
                )
                queued_event = {
                    **event,
                    "_deferred_retry": True,
                }
            manager = managers[manager_name]
            try:
                response = await asyncio.to_thread(
                    manager.process,
                    queued_event,
                )
                await send_action(response, manager_name)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                print(f"管理器任务执行失败：{error}")

    def manager_task_done(task):
        processing_tasks.discard(task)
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error:
            print(f"管理器任务执行失败：{error}")

    def conversation_worker_done(group_id, task):
        if conversation_workers.get(group_id) is task:
            conversation_workers.pop(group_id, None)
        if not conversation_queues.get(group_id):
            conversation_queues.pop(group_id, None)
        if not deferred_conversation_queues.get(group_id):
            deferred_conversation_queues.pop(group_id, None)
        manager_task_done(task)

    def ensure_conversation_worker(group_id):
        worker = conversation_workers.get(group_id)
        if worker is None or worker.done():
            worker = asyncio.create_task(
                run_conversation_queue(group_id)
            )
            conversation_workers[group_id] = worker
            processing_tasks.add(worker)
            worker.add_done_callback(
                lambda task: conversation_worker_done(group_id, task)
            )

    def enqueue_conversation(manager_name, event):
        manager = managers[manager_name]
        start_importance_scoring = getattr(
            manager,
            "start_importance_scoring",
            None,
        )
        if callable(start_importance_scoring):
            try:
                start_importance_scoring(event)
            except Exception as error:
                print(f"重要性打分任务启动失败：{error}")

        group_id = event["group_id"]
        conversation_queue, deferred_conversation_queue = get_group_queues(
            group_id
        )

        limit = load_queue_limit("conversation_queue_limit")
        if len(conversation_queue) >= limit:
            dropped_manager, dropped_event = conversation_queue.popleft()
            print(
                "普通对话队列已满，排队最久的触发转入延迟队列：\n"
                f"{dropped_manager}，群 {dropped_event.get('group_id')}，"
                f"消息内容：{dropped_event.get('raw_message', '')}"
            )
            deferred_limit = load_queue_limit(
                "deferred_conversation_queue_limit"
            )
            if len(deferred_conversation_queue) >= deferred_limit:
                expired_manager, expired_event = (
                    deferred_conversation_queue.popleft()
                )
                print(
                    "延迟对话队列已满，永久丢弃排队最久的触发：\n"
                    f"{expired_manager}，"
                    f"群 {expired_event.get('group_id')}，"
                    f"消息内容：{expired_event.get('raw_message', '')}"
                )
            deferred_conversation_queue.append(
                (dropped_manager, dropped_event)
            )
        conversation_queue.append((manager_name, event))
        ensure_conversation_worker(group_id)

    try:
        async for message in websocket:

            event = json.loads(message)

            echo = event.get("echo")
            if echo in pending_outgoing:
                pending = pending_outgoing.pop(echo)
                manager = managers.get("manager_save_message")
                if manager:
                    manager.record_outgoing(
                        pending["source"],
                        pending["request"],
                        event,
                    )
                continue

            if event.get("post_type") == "message" and event.get("message_type") == "group":
                raw_message = event["raw_message"]
                matching_managers = []
                for pattern, managernames in triggers.items():
                    if re.match(pattern, raw_message):
                        matching_managers.extend(managernames)

                save_manager = managers.get("manager_save_message")
                if save_manager and "manager_save_message" in matching_managers:
                    await save_manager.process(event)

                for manager_name in matching_managers:
                    if manager_name == "manager_save_message":
                        continue
                    if manager_name == "manager_translate":
                        task = asyncio.create_task(
                            process_translation(manager_name, event)
                        )
                        processing_tasks.add(task)
                        task.add_done_callback(manager_task_done)
                    else:
                        enqueue_conversation(manager_name, event)

            elif event.get("post_type") == "notice" and event.get("target_id") == event.get("self_id"):
                response = {
                    "action": "send_group_msg",
                    "params": {
                        "group_id": event["group_id"],
                        "message": "111"
                    }
                }
                await send_action(response, "main")
    finally:
        for task in processing_tasks:
            task.cancel()
        if processing_tasks:
            await asyncio.gather(*processing_tasks, return_exceptions=True)

async def main():
    async with serve(handle_websocket, "127.0.0.1", 40023):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
