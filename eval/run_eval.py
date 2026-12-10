import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DIRECTORY = Path(__file__).resolve().parent
REFUSAL = "知识库中没有足够资料回答这个问题。"


def expected_sources(question):
    if "expected_sources" in question:
        return question["expected_sources"]
    source = question.get("expected_source")
    return [source] if source else []


def evaluate(question, url, timeout, top_k):
    request = Request(
        url,
        data=json.dumps({"q": question["question"], "top_k": top_k}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        answer = result["answer"]
        sources = result["sources"]
        required = expected_sources(question)
        missing = [
            expected for expected in required
            if not any(
                source["file"] == expected["file"]
                and source["heading"].split(" / ")[-1] == expected["heading"]
                for source in sources
            )
        ]
        check = "citation" if required else "refusal"
        passed = not missing if required else answer == REFUSAL and not sources
    except HTTPError as error:
        return {**question, "error": f"HTTP {error.code}", "detail": error.read().decode("utf-8", errors="replace")}
    except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        return {**question, "error": str(error) or type(error).__name__}

    return {
        **question, "actual_answer": answer, "actual_sources": sources,
        "check": check, "passed": passed, "missing_sources": missing,
    }


def main():
    parser = argparse.ArgumentParser(description="通过 FastAPI 运行知识库问答测评")
    parser.add_argument("--url", default="http://127.0.0.1:8000/ask")
    parser.add_argument("--questions", type=Path, default=DIRECTORY / "questions.json")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "latest-results.json")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not questions:
        parser.error("题集为空")
    results = []
    for question in questions:
        result = evaluate(question, args.url, args.timeout, args.top_k)
        results.append(result)
        status = result.get("error") or ("通过" if result["passed"] else "未通过")
        print(f'{question["id"]}. {question["category"]}  {status}', flush=True)

    summary = {
        "total": len(questions),
        "request_errors": sum("error" in row for row in results),
        "citation_hits": sum(row.get("check") == "citation" and row["passed"] for row in results),
        "citation_total": sum(bool(expected_sources(row)) for row in questions),
        "refusal_hits": sum(row.get("check") == "refusal" and row["passed"] for row in results),
        "refusal_total": sum(not expected_sources(row) for row in questions),
    }
    args.output.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f'引用命中 {summary["citation_hits"]}/{summary["citation_total"]}，'
          f'正确拒答 {summary["refusal_hits"]}/{summary["refusal_total"]}，'
          f'请求失败 {summary["request_errors"]}/{summary["total"]}。')
    print(f"答案正文需人工核对。结果已保存至 {args.output}")
    return 0 if all(row.get("passed", False) for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

