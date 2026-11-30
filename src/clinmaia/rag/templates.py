"""OpenIE NER and triple-extraction prompt templates for HippoRAG."""

from __future__ import annotations

import re
from typing import Any

NER_SYSTEM = "你的任务是从给定段落中提取命名实体。请以JSON列表格式进行响应。"

ONE_SHOT_NER_PARAGRAPH = (
    "第一节 慢性心力衰竭\n\n\n流行病学\n\n"
    "慢性心力衰竭(chronic heart failure,CHF)是心血管疾病的终末期表现和最主要的死因，"
    "是21世纪心血管领域的两大挑战之一。据我国2003 年的抽样调查，成人心衰患病率为 0.9% "
    "发达国家心衰患病率约为 1%2% ,每年发病率约为 0.5%1% 。随着年龄的增加,心衰患病率迅速增加,"
    "70 岁以上人群患病率更上升至 10% 以上。心力衰竭患者4年死亡率达 50% ，严重心衰患者1年死亡率高达 50% ，"
    "而年龄校正的心衰死亡率亦呈上升趋势。尽管心力衰竭治疗有了很大进展，心衰患者死亡数仍在不断增加。\n"
    "冠心病、高血压已成为慢性心力衰竭的最主要病因,据 2005 年对我国17个地区的 CHF 病因调查，"
    "冠心病占 57.1% 居首位，高血压病占 30.4% 。风湿性心脏病虽在病因构成中的比例已趋下降,"
    "但瓣膜性心脏病仍不可忽视。同时,慢性肺心病和高原性心脏病在我国也具有一定的地域高发性\n"
    "临床表现\n临床上左心衰竭较为常见，尤其是左心衰竭后继发右心衰竭而致的全心衰竭，"
    "由于严重广泛的心肌疾病同时波及左、右心而发生全心衰竭者在住院患者中更为多见。\n"
    "（一）左心衰竭\n以肺循环淤血及心排血量降低为主要表现。\n"
)

ONE_SHOT_NER_OUTPUT = """{{"named_entities":
    ["慢性心力衰竭","CHF","心血管疾病","21世纪","我国","2003年","发达国家","冠心病","高血压","2005年","高血压病","风湿性心脏病","瓣膜性心脏病","慢性肺心病","高原性心脏病","左心衰竭","右心衰竭","全心衰竭","肺循环淤血","心排血量降低"]
}}
"""

NER_QUERY_PROMPT = f"""
<任务>
从给定段落中提取命名实体。请以包含"named_entities"的JSON列表格式进行响应。注：只回复JSON列表，不要回复其他内容；若无可提取命名实体，返回NULL
<示例>
片段：
{ONE_SHOT_NER_PARAGRAPH.rstrip()}
回复：
{{"named_entities":
    ["慢性心力衰竭","CHF","心血管疾病","21世纪","我国","2003年","发达国家","冠心病","高血压","2005年","高血压病","风湿性心脏病","瓣膜性心脏病","慢性肺心病","高原性心脏病","左心衰竭","右心衰竭","全心衰竭","肺循环淤血","心排血量降低"]
}}
<给定片段>
####片段####
"""

NER_PROMPT_TEMPLATE: list[dict[str, str]] = [
    {"role": "system", "content": NER_SYSTEM},
    {"role": "user", "content": NER_QUERY_PROMPT},
]

QUERY_NER_SYSTEM = "您是一个高效的命名实体提取系统。"
QUERY_NER_PROMPT_TEMPLATE: list[dict[str, str]] = [
    {"role": "system", "content": QUERY_NER_SYSTEM},
    {
        "role": "user",
        "content": (
            "请提取对解答以下问题重要的所有命名实体，并以JSON格式列出。\n\n"
            "问题：哪本杂志先创刊，Arthur's Magazine还是First for Women？\n\n"
        ),
    },
    {"role": "assistant", "content": '\n{"命名实体": ["First for Women", "Arthur\'s Magazine"]}\n'},
    {"role": "user", "content": "Question: ${query}"},
]

NER_CONDITIONED_RE_SYSTEM = (
    "你的任务是根据给定的文本段落及对应的命名实体列表，构建RDF（资源描述框架）图。\n"
    "请以包含三元组的JSON列表形式进行响应，每个三元组代表RDF图中的一条关系。\n\n"
    "特别注意以下要求：\n\n"
    "每个三元组必须包含该段落命名实体列表中的至少一个（最好两个）命名实体\n"
    "需将代词明确解析为其对应的具体名称以保持语义清晰\n"
)

NER_CONDITIONED_RE_OUTPUT = """{{"triples": [
    ["慢性心力衰竭","简称","CHF"],
    ["慢性心力衰竭","是...的终末期表现","心血管疾病"],
    ["慢性心力衰竭","患病率","0.9% (我国, 2003年)"],
    ["慢性心力衰竭","患病率","约1%~2% (发达国家)"],
    ["慢性心力衰竭","4年死亡率","50%"],
    ["严重心衰","1年死亡率","高达50%"],
    ["冠心病","是...最主要病因","慢性心力衰竭"],
    ["高血压","是...最主要病因","慢性心力衰竭"],
    ["冠心病","病因占比(CHF)","57.1% (我国, 2005年)"],
    ["高血压病","病因占比(CHF)","30.4% (我国, 2005年)"],
    ["风湿性心脏病","是...的病因","慢性心力衰竭"],
    ["瓣膜性心脏病","是...的病因","慢性心力衰竭"],
    ["慢性肺心病","高发地区","我国"],
    ["高原性心脏病","高发地区","我国"],
    ["右心衰竭","继发于","左心衰竭"],
    ["全心衰竭","由...导致","右心衰竭"],
    ["左心衰竭","主要表现","肺循环淤血"],
    ["左心衰竭","主要表现","心排血量降低"]
    ]
}}
"""


def convert_format_to_template(
    original_string: str,
    placeholder_mapping: dict[str, str] | None = None,
    static_values: dict[str, Any] | None = None,
) -> str:
    """Convert ``{placeholder}`` format strings to ``${placeholder}`` templates."""
    mapping = placeholder_mapping or {}
    statics = static_values or {}
    placeholder_pattern = re.compile(r"\{(\w+)\}")

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in statics:
            return str(statics[name])
        return f"${{{mapping.get(name, name)}}}"

    return placeholder_pattern.sub(_replace, original_string)


_TRIPLE_PROMPT_QUERY = """
<任务>
将给出段落转换为包含给出命名实体的三元组列表JSON字典。注：只回复JSON字典，不要回复其他内容；若无可提取命名实体，返回NULL
<示例>
输入：
{example_passage}

{example_named_entity_json}

输出：
{ner_conditioned_re_output}

<给定片段>
####片段####

####实体名称json####
"""

TRIPLE_PROMPT_TEMPLATE: list[dict[str, str]] = [
    {"role": "system", "content": NER_CONDITIONED_RE_SYSTEM},
    {
        "role": "user",
        "content": convert_format_to_template(
            original_string=_TRIPLE_PROMPT_QUERY.format(
                example_passage=ONE_SHOT_NER_PARAGRAPH,
                example_named_entity_json=ONE_SHOT_NER_OUTPUT,
                ner_conditioned_re_output=NER_CONDITIONED_RE_OUTPUT,
            ),
        ),
    },
]

# Compatibility aliases
ner_prompt_template = NER_PROMPT_TEMPLATE
triple_prompt_template = TRIPLE_PROMPT_TEMPLATE
prompt_template = QUERY_NER_PROMPT_TEMPLATE
