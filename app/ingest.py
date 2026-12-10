import hashlib
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.rag import COLLECTION, ROOT, chroma_client, embeddings

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#" * depth, f"h{depth}") for depth in range(1, 7)],
    strip_headers=True,
)
body_splitter = RecursiveCharacterTextSplitter(
    chunk_size=360,
    chunk_overlap=60,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
)


def build_index(directory: Path) -> tuple[int, int]:
    if not directory.is_dir():
        raise ValueError(f"文档目录不存在：{directory}")
    records = []
    files = 0
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        files += 1
        name = path.relative_to(directory).as_posix()
        sections = header_splitter.split_text(path.read_text(encoding="utf-8-sig"))
        for index, chunk in enumerate(body_splitter.split_documents(sections)):
            titles = [chunk.metadata[f"h{depth}"] for depth in range(1, 7)
                      if f"h{depth}" in chunk.metadata]
            heading = " / ".join(titles) or "正文"
            piece = chunk.page_content
            digest = hashlib.sha256(f"{name}\n{index}\n{heading}\n{piece}".encode()).hexdigest()
            records.append((digest, piece, {"file": name, "heading": heading}))
    if not records:
        raise ValueError(f"未找到可入库的 Markdown 正文：{directory}")

    collection = chroma_client().get_or_create_collection(
        COLLECTION, configuration={"hnsw": {"space": "cosine"}}
    )
    previous = set(collection.get(include=[])["ids"])
    current = {record[0] for record in records}
    new = [record for record in records if record[0] not in previous]
    for start in range(0, len(new), 64):
        ids, texts, metadata = map(list, zip(*new[start:start + 64]))
        collection.upsert(
            ids=ids, documents=texts, metadatas=metadata,
            embeddings=embeddings().embed_documents(texts),
        )
    stale = sorted(previous - current)
    for start in range(0, len(stale), 64):
        collection.delete(ids=stale[start:start + 64])
    return files, len(records)


if __name__ == "__main__":
    files, count = build_index(ROOT / "docs" / "markdown")
    print(f"已索引 {files} 份 Markdown，共 {count} 个片段。")

