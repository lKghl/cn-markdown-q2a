# 中文 Markdown 文档知识库问答

先用 MarkdownHeaderTextSplitter 提取章节，再用 RecursiveCharacterTextSplitter 按长度切块。用 BAAI/bge-small-zh 生成向量并写入 Chroma。
FastAPI 提供问答接口，LangChain 组织提示、模型调用和结构化输出。
接口返回模型引用的文档、章节和原文片段，并核对引用编号是否属于本次检索结果。

## 在 WSL 中启动

新建环境时先从 CPU 索引安装 PyTorch。如果已有可用的 .venv，可跳过环境创建和依赖安装。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

项目优先读取 .models/bge-small-zh 中的本地模型，缺少本地模型时从 Hugging Face 加载 BAAI/bge-small-zh。也可在
.env 中设置 BGE_MODEL_PATH 为包含模型及 tokenizer 的本地目录。

将 Markdown 放在 docs/markdown/（支持子目录），然后运行：

```bash
python -m app.ingest
```

启动前执行 `cp .env.simple .env` 创建配置文件（已有 .env 时直接编辑），填写 `OPENAI_API_KEY` 和 `LLM_MODEL`。
使用 OpenAI 兼容服务时设置 OPENAI_BASE_URL。问答时，检索到的文档片段会发送给所配置的生成模型服务。

```bash
python -m app.main
```


## 查看问答与检索结果

打开 [FastAPI 调试页](http://127.0.0.1:8000/docs)，在 `POST /ask` 提交：

```json
{"q":"GPU 预约怎么取消？自习室最晚什么时候签到？","top_k":5}
```

- `answer` 是生成的回答。
- `sources` 是模型最终引用的片段，包含文件名、章节和原文。
- 问答完成后，调用无需参数的 `GET /retrieve`，可查看模型实际收到的候选片段。`retrieved` 按检索顺序返回，这个接口直接读取最近一次成功问答留下的记录。

如果预期章节没出现在 `retrieved` 中，先检查切分和检索排名。如果章节已出现，再检查答案是否完整及引用是否正确。检索记录保存在服务进程内，每次成功问答后更新，重启后需要先提问一次。

编辑或移除文档后重新运行入库命令，旧片段会更新或清除。入库会处理 `docs/markdown/` 下的完整文档集。可通过 `CHROMA_DIR` 指定索引目录。

## Gradio 问答页面

保持 FastAPI 服务运行，在另一个 WSL 终端进入项目目录：

```bash
.venv/bin/python -m app.ui
```

打开 http://127.0.0.1:7860。页面支持示例问题，并分栏显示回答与引用原文。
如果后端地址有变化，启动页面前可设置 RAG_ASK_URL 为完整的 /ask 地址。

## 运行测评

保持 FastAPI 运行，在项目根目录执行：

```bash
.venv/bin/python eval/run_eval.py
```

脚本读取 `eval/questions.json`，通过 `POST /ask` 逐题提问，把结果保存到 `eval/latest-results.json`。可用 `--output` 指定输出文件。

示例题集包含 10 道直接提问、10 道改写、10 道资料无答案题和 6 道多来源综合题。在两份示例文档上，已记录的一轮测评结果为 **引用命中 26/26、正确拒答 10/10、请求失败 0/36**。脚本检查预期章节是否全部被引用，以及无答案题是否正确拒答。答案正文仍需人工核对。

[查看逐题测评报告](eval/知识库问答测评结果.md)

