import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import gradio as gr

ASK_URL = os.getenv("RAG_ASK_URL", "http://127.0.0.1:8000/ask")

EXAMPLES = [
    "我约了下午 3 点的 GPU 和下午 3 点的自习座。GPU 不用了，但我还要去自习。两件事分别最晚什么时候处理？",
    "GPU 工作站每小时收费多少？",
]


def ask_backend(question: str) -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        return "请输入问题。", ""
    if len(question) > 1000:
        return "问题最多可输入 1000 个字符。", ""

    request = Request(
        ASK_URL,
        data=json.dumps({"q": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
    except HTTPError as error:
        try:
            detail = json.load(error).get("detail")
        except (ValueError, AttributeError):
            detail = None
        message = detail if isinstance(detail, str) else f"问答服务返回 HTTP {error.code}。"
        return message, ""
    except TimeoutError:
        return "问答请求超时，请稍后重试。", ""
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            return "问答请求超时，请稍后重试。", ""
        return "无法连接问答服务，请确认 FastAPI 已启动。", ""
    except ValueError:
        return "问答服务返回了无法读取的结果。", ""

    sources = [
        f'{source["file"]} · {source["heading"]}\n{source["text"]}'
        for source in result["sources"]
    ]
    return result["answer"], "\n\n".join(sources) or "无引用"


with gr.Blocks(title="中文 Markdown 知识库问答") as demo:
    gr.Markdown("# 中文 Markdown 知识库问答")
    with gr.Row():
        question = gr.Textbox(
            label="问题", placeholder="例如：普通图书最多能借多久？", lines=2, scale=5,
        )
        submit = gr.Button("查询资料", variant="primary", scale=1)
    gr.Examples(examples=[[example] for example in EXAMPLES], inputs=question, label="试试这些问题")
    with gr.Row():
        answer = gr.Textbox(label="回答", lines=9, interactive=False, scale=5)
        sources = gr.Textbox(label="引用原文", lines=9, interactive=False, scale=4)

    # 按回车和点击按钮使用同一个问答处理函数。
    submit.click(ask_backend, inputs=question, outputs=[answer, sources], api_name="query")
    question.submit(ask_backend, inputs=question, outputs=[answer, sources], api_name=False)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    )

