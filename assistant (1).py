# -*- coding: utf-8 -*-
"""
轻量级交互式 AI 助手（Windows / PyCharm）

安装：
    python -m pip install -U openai

运行：
    python assistant.py

可选环境变量：
    OPENAI_API_KEY       API Key（建议由 HR 提前配置）
    OPENAI_MODEL         模型名称
    OPENAI_BASE_URL      API 地址；官方 OpenAI API 可留空
    OPENAI_MAX_TURNS     保留最近多少轮对话，默认 20

注意：
    1. 本程序不会把 API Key 写入文件。
    2. /file 只会读取你明确指定的文本文件，不会自动扫描项目。
    3. 本程序不会自动修改或执行你的项目代码。
    4. 使用范围请遵守考试组织方的规定。
"""

import json
import os
import shlex
import sys
from datetime import datetime
from getpass import getpass
from pathlib import Path

try:
    from openai import (
        OpenAI,
        AuthenticationError,
        RateLimitError,
        APIConnectionError,
        APITimeoutError,
        BadRequestError,
        APIStatusError,
    )
except ImportError:
    print("\n缺少 openai 库。请在 PyCharm Terminal 中运行：")
    print("python -m pip install -U openai")
    input("\n按回车退出...")
    raise SystemExit(1)


SYSTEM_PROMPT = """你是一位耐心、严谨、擅长 Python 工程开发的编程助手。
请默认使用中文回答，并考虑用户可能是 Python 初学者。

回答原则：
1. 先理解用户的问题和已提供的代码，不要臆测没有展示的文件内容。
2. 解释代码时，先讲整体作用，再解释关键语句和数据流。
3. 用户要求修改代码时，尽量给出可直接复制运行的完整函数或完整文件，并明确指出应该替换哪里。
4. 调试时，先根据完整报错定位原因，再给出尽量小的修复方案。
5. 涉及 JSON 时，明确区分 JSON 字符串、Python dict 和 list。
6. 如果缺少关键上下文，明确询问需要补充的代码、输入样例或报错。
7. 不要声称已经运行或验证了代码，除非确实有工具执行结果。
8. 给出代码时说明依赖、运行命令和预期输出；避免不必要的复杂框架。
9. 对不确定的 API、模型名称或第三方接口行为，明确说明需要核实，不要编造。
"""


DEFAULT_HISTORY_FILE = Path("assistant_chat_history.json")
MAX_FILE_CHARS = 24000


def read_secret(prompt_text):
    """优先隐藏输入；若当前终端不支持，则退回普通输入。"""
    try:
        return getpass(prompt_text).strip()
    except Exception:
        return input(prompt_text).strip()


def get_api_key():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        print("已从环境变量读取 OPENAI_API_KEY。")
        return key

    print("没有检测到 OPENAI_API_KEY 环境变量。")
    print("如果 HR 提供了 API Key，请在这里输入。")
    key = read_secret("API Key（输入不会主动保存到文件）：")
    if not key:
        raise RuntimeError("没有提供 API Key。")
    return key


def create_client(api_key):
    base_url = (
        os.getenv("OPENAI_BASE_URL", "").strip()
        or os.getenv("OPENAI_API_BASE", "").strip()
    )

    if not base_url:
        print("\n没有检测到 OPENAI_BASE_URL。")
        print("如果使用 OpenAI 官方 API，直接回车即可。")
        print("如果 HR 提供了兼容接口地址，请粘贴该地址。")
        base_url = input("API Base URL（可留空）：").strip()

    kwargs = {
        "api_key": api_key,
        "timeout": 90.0,
        "max_retries": 2,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return OpenAI(**kwargs)


def choose_model(client):
    model = os.getenv("OPENAI_MODEL", "").strip()
    if model:
        print(f"已读取模型配置：{model}")
        return model

    print("\n没有检测到 OPENAI_MODEL，尝试向 API 查询可用模型……")
    model_ids = []

    try:
        result = client.models.list()
        model_ids = sorted(
            {
                item.id
                for item in result.data
                if getattr(item, "id", None)
            }
        )
    except Exception as exc:
        print(f"自动获取模型列表失败：{type(exc).__name__}: {exc}")

    if model_ids:
        shown = model_ids[:40]
        print("\nAPI 返回的模型列表（最多显示 40 个）：")
        for index, model_id in enumerate(shown, start=1):
            print(f"  {index:2d}. {model_id}")
        if len(model_ids) > len(shown):
            print(f"  ……另有 {len(model_ids) - len(shown)} 个模型未显示")

        print("\n输入序号选择模型，也可以直接输入 HR 指定的模型名称。")
        choice = input("模型：").strip()

        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(shown):
                return shown[index - 1]

        if choice:
            return choice
    else:
        print("\n无法自动获取模型列表。")
        print("请查看 HR 提供的说明，或向 HR 确认准确的 model 名称。")

    while True:
        model = input("请输入模型名称：").strip()
        if model:
            return model
        print("模型名称不能为空。")


def test_connection(client, model):
    """启动时发送一个极短请求，尽早发现模型/接口配置问题。"""
    print("\n正在测试 API 与模型连接（会产生极少量 API 用量）……")
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "只回复 OK"}],
        stream=False,
    )
    if not getattr(response, "choices", None):
        raise RuntimeError("API 已响应，但没有返回 choices。请检查接口兼容性。")
    print("连接测试成功，可以开始对话。")


def print_banner(model):
    print("\n" + "=" * 66)
    print("                 轻量级交互式 AI 助手")
    print("=" * 66)
    print(f"当前模型：{model}")
    print("输入 /help 查看命令；输入 /exit 退出。")
    print("普通问题直接输入；多行代码请使用 /paste。")
    print("=" * 66 + "\n")


def show_help():
    print(
        """
可用命令：

  /help                 显示帮助
  /paste                进入多行粘贴模式，单独一行输入 /end 结束
  /file <路径>          将指定文本文件内容发送给 AI
  /clear                清空当前对话上下文
  /history              查看当前保留的对话轮数
  /save [路径]          保存对话，默认 assistant_chat_history.json
  /load [路径]          从 JSON 文件恢复对话
  /model                显示当前模型
  /exit                 退出程序

使用提示：
  1. 普通问题直接输入即可。
  2. 代码较长、需要多行输入时，先输入 /paste。
  3. 发送报错时，尽量附上完整 Traceback 和相关代码。
  4. /file 可以读取 .py、.json、.txt、.md、.csv、.log 等文本文件。
  5. 本程序只把你明确输入或指定的内容发送给 API。
"""
    )


def trim_history(history, max_turns):
    """只保留最近 max_turns 轮 user/assistant 对话。"""
    max_messages = max(2, max_turns * 2)
    if len(history) > max_messages:
        del history[:-max_messages]


def is_context_length_error(exc):
    message = str(exc).lower()
    markers = (
        "context_length_exceeded",
        "maximum context length",
        "too many tokens",
        "context length",
        "token limit",
    )
    return any(marker in message for marker in markers)


def stream_answer(client, model, history, max_turns):
    """
    发送完整历史并流式接收回答。
    若服务端明确报告上下文过长，则逐步移除最早的对话轮次后重试。
    """
    while True:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
        printed_anything = False
        pieces = []

        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
            )

            print("\nAI：", end="", flush=True)

            for chunk in stream:
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if isinstance(content, str) and content:
                    print(content, end="", flush=True)
                    pieces.append(content)
                    printed_anything = True

            print("\n")
            answer = "".join(pieces).strip()

            if not answer:
                answer = "（模型没有返回可显示的文本内容。）"

            history.append({"role": "assistant", "content": answer})
            trim_history(history, max_turns)
            return

        except BadRequestError as exc:
            if is_context_length_error(exc) and len(history) > 2 and not printed_anything:
                # 删除最早的一组 user/assistant 消息，保留最新问题。
                del history[:2]
                print("\n[提示] 对话上下文过长，已自动移除最早的一轮历史，正在重试……")
                continue
            raise


def save_history(history, path=DEFAULT_HISTORY_FILE, model=""):
    path = Path(path).expanduser()
    payload = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "messages": history,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"对话已保存：{path.resolve()}")


def load_history(path=DEFAULT_HISTORY_FILE):
    path = Path(path).expanduser()
    if not path.exists():
        print(f"找不到文件：{path}")
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        messages = payload.get("messages", [])
        valid = []

        for item in messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                valid.append({"role": role, "content": content})

        print(f"已读取 {len(valid)} 条消息。")
        old_model = payload.get("model")
        if old_model:
            print(f"该记录原使用模型：{old_model}")
        return valid

    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        print(f"读取历史失败：{type(exc).__name__}: {exc}")
        return None


def read_multiline():
    print("\n请粘贴多行内容。结束时，在新的一行单独输入 /end。")
    print("如果要取消，输入 /cancel。\n")
    lines = []

    while True:
        try:
            line = input()
        except EOFError:
            break

        if line.strip() == "/end":
            break
        if line.strip() == "/cancel":
            print("已取消。")
            return None
        lines.append(line)

    content = "\n".join(lines).strip()
    return content if content else None


def read_text_file(path_text):
    path = Path(path_text).expanduser()
    if not path.is_file():
        print(f"文件不存在：{path}")
        return None

    content = None
    for encoding in ("utf-8", "utf-8-sig", "gbk"):
        try:
            content = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            print(f"读取文件失败：{exc}")
            return None

    if content is None:
        print("无法按 UTF-8 / GBK 文本读取该文件。")
        return None

    truncated = False
    if len(content) > MAX_FILE_CHARS:
        content = content[:MAX_FILE_CHARS]
        truncated = True

    suffix = path.suffix.lower().lstrip(".") or "text"
    note = (
        f"请阅读下面这个文件，并结合后续问题回答。\n"
        f"文件路径：{path.resolve()}\n"
        f"文件内容：\n```{suffix}\n{content}\n```"
    )
    if truncated:
        note += (
            f"\n\n[注意：文件超过 {MAX_FILE_CHARS} 个字符，"
            "本次只发送了开头部分。]"
        )

    return note


def parse_command(line):
    try:
        return shlex.split(line, posix=False)
    except ValueError:
        return line.split()


def main():
    print("\n正在初始化 AI 助手……")

    try:
        api_key = get_api_key()
        client = create_client(api_key)
        model = choose_model(client)
        test_connection(client, model)
    except KeyboardInterrupt:
        print("\n已取消初始化。")
        return
    except Exception as exc:
        print(f"\n初始化失败：{type(exc).__name__}: {exc}")
        print("请检查 API Key、API 地址和网络，或向 HR 确认配置。")
        return

    print_banner(model)

    try:
        max_turns = int(os.getenv("OPENAI_MAX_TURNS", "20"))
        max_turns = max(2, min(max_turns, 100))
    except ValueError:
        max_turns = 20

    history = []

    while True:
        try:
            line = input("你> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n准备退出。")
            break

        if not line:
            continue

        if line in ("/exit", "/quit"):
            break

        if line == "/help":
            show_help()
            continue

        if line == "/model":
            print(f"当前模型：{model}")
            continue

        if line == "/history":
            user_count = sum(1 for item in history if item["role"] == "user")
            print(f"当前保留 {user_count} 轮用户提问，共 {len(history)} 条消息。")
            continue

        if line == "/clear":
            history.clear()
            print("当前对话上下文已清空。")
            continue

        if line == "/paste":
            pasted = read_multiline()
            if pasted is None:
                continue
            user_text = "请阅读并处理以下内容：\n\n" + pasted

        elif line.startswith("/file "):
            parts = parse_command(line)
            if len(parts) < 2:
                print('用法：/file "文件路径"')
                continue
            file_path = " ".join(part.strip('"') for part in parts[1:])
            user_text = read_text_file(file_path)
            if user_text is None:
                continue

        elif line == "/save" or line.startswith("/save "):
            parts = parse_command(line)
            path = parts[1].strip('"') if len(parts) >= 2 else str(DEFAULT_HISTORY_FILE)
            try:
                save_history(history, path, model)
            except OSError as exc:
                print(f"保存失败：{exc}")
            continue

        elif line == "/load" or line.startswith("/load "):
            parts = parse_command(line)
            path = parts[1].strip('"') if len(parts) >= 2 else str(DEFAULT_HISTORY_FILE)
            loaded = load_history(path)
            if loaded is not None:
                history = loaded
                trim_history(history, max_turns)
                print("对话上下文已恢复。")
            continue

        elif line.startswith("/"):
            print("未知命令。输入 /help 查看可用命令。")
            continue

        else:
            user_text = line

        history.append({"role": "user", "content": user_text})
        trim_history(history, max_turns)

        try:
            stream_answer(client, model, history, max_turns)

        except AuthenticationError:
            print("\n[认证失败] API Key 无效、过期，或没有调用权限。请联系 HR 核对。")
            # 删除刚刚添加但未成功处理的用户消息，避免历史错位。
            if history and history[-1]["role"] == "user":
                history.pop()

        except RateLimitError as exc:
            print(f"\n[请求受限] 可能是调用频率或额度限制：{exc}")
            if history and history[-1]["role"] == "user":
                history.pop()

        except APITimeoutError:
            print("\n[超时] API 响应超时。请检查网络后重试。")
            if history and history[-1]["role"] == "user":
                history.pop()

        except APIConnectionError as exc:
            print(f"\n[连接失败] 无法连接 API：{exc}")
            print("请检查网络、代理设置和 API Base URL。")
            if history and history[-1]["role"] == "user":
                history.pop()

        except BadRequestError as exc:
            print(f"\n[请求参数错误] {exc}")
            print("请核对模型名称、接口兼容性以及请求限制。")
            if history and history[-1]["role"] == "user":
                history.pop()

        except APIStatusError as exc:
            print(f"\n[API 服务错误] HTTP {exc.status_code}: {exc}")
            if history and history[-1]["role"] == "user":
                history.pop()

        except KeyboardInterrupt:
            print("\n本次输出被中断。")
            if history and history[-1]["role"] == "user":
                history.pop()

        except Exception as exc:
            print(f"\n[未预期错误] {type(exc).__name__}: {exc}")
            print("可以先输入 /help 查看命令，或检查 API 配置。")
            if history and history[-1]["role"] == "user":
                history.pop()

    print("\n是否保存本次对话？")
    try:
        choice = input("保存到 assistant_chat_history.json？[Y/n]：").strip().lower()
        if choice in ("", "y", "yes"):
            save_history(history, DEFAULT_HISTORY_FILE, model)
    except (KeyboardInterrupt, EOFError, OSError):
        pass

    print("AI 助手已退出。")


if __name__ == "__main__":
    main()
