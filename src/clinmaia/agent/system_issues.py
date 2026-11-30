"""Keep operational failures separate from missing patient observations."""


def is_system_issue(text: str) -> bool:
    text = text.lower()
    component = any(x in text for x in ("rag", "模型", "model", "工具", "tool", "解析", "parse", "服务"))
    failure = any(
        x in text for x in ("失败", "错误", "异常", "不可用", "超时", "timeout", "failed", "error", "unavailable")
    )
    # Generic caveats are not records of an actual failure.
    hypothetical = any(x in text for x in ("不代表", "若", "如果", "仅作为", "如发生"))
    return component and failure and not hypothetical
