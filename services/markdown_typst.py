"""
把模型回复的 Markdown 子集转成 Typst 标记，供本地出图模板使用。

转义是这里唯一的要害。Typst 的 markup 模式下有多个「看起来是普通字符、实际会改语义」的写法，
漏转义不会报错，只会静默改字：

- `#` 进代码模式、`$` 进数学模式；
- `//` 起行注释——URL 里的 `https://` 会把该行后半截整段吞掉；
- `--` / `---` 会变成连字符/破折号，`~` 是不换行空格；
- `*` / `_` / `` ` `` 是强调与行内代码，`<` `>` 是标签，`@` 是引用；
- `[` `]` 在内容块里是定界符，出现在表格单元格里会提前闭合单元格。

因此正文一律只经 `_escape` 落到输出，格式标记由本模块自己生成。行内格式（强调、行内代码、链接）
先在原始文本上扫描、再逐段转义，避免「先转义把 `**` 也转掉、导致强调失效」这类顺序错误。

代码块与行内代码用 `#raw("...")` 的**字符串**形式而不是 `#raw[...]` 内容块形式，
这样只需要处理字符串转义，正文里的 `]` 不可能逃出内容块。

纯函数、无 IO：转义正确性可以本地单测，不需要安装 typst。
"""

from __future__ import annotations

import re

from ..domain.text_rules import is_table_separator, normalize_real_newlines

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*(\S*)\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)\d{1,9}[.)]\s+(.*)$")

# 行内扫描与转义集中在一处：匹配到的是「格式」，匹配之间的空档才是「正文」。
_INLINE_RE = re.compile(
    r"`([^`\n]+)`"
    r"|!?\[([^\]]*)\]\(([^)\s]+)\)"
    r"|\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*"
    r"|\*\*(?=\S)(.+?)(?<=\S)\*\*"
    r"|(?<![\w])__(?=\S)(.+?)(?<=\S)__(?![\w])"
    r"|~~(?=\S)(.+?)(?<=\S)~~"
    r"|\*(?=\S)([^*\n]+?)(?<=\S)\*"
    r"|(?<![\w])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w])"
)

# 需要反斜杠转义的 markup 字符。宁可多转义（渲染结果一样），也不要漏。
_MARKUP_SPECIALS = "\\#$*_`<>@~/-=+[]"
_ESCAPE_TABLE = {ord(char): "\\" + char for char in _MARKUP_SPECIALS}

_ALLOWED_URL_PREFIXES = ("http://", "https://", "mailto:")
_LANGUAGE_RE = re.compile(r"[^A-Za-z0-9_+.#-]")
_HORIZONTAL_RULE = '#line(length: 100%, stroke: 0.4pt + rgb("#dfe3e6"))'
_URL_NOTE_FILL = 'rgb("#8b9296")'
_MAX_LIST_LEVEL = 3

# 没有任何断行机会的超长串（长 URL、哈希、base64、长代码行）会被 Typst 顶出页面、
# 在右边缘裁掉——实测溢出时正文真的少字。Typst 没有「随处可断」的开关（`par.linebreaks`
# 只切换断行算法），通用做法是在串里插零宽空格制造断点，实测对普通文本与 `#raw` 都有效。
# 阈值取 20：普通单词远短于此，不会被插入，从而不影响连字与字距。
_CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

_ZERO_WIDTH_SPACE = "\u200b"
_BREAK_AFTER = 20
_LONG_RUN_RE = re.compile(
    r"[^\s\u200b\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]{%d,}" % _BREAK_AFTER
)

Block = tuple


def escape_markup(text: str) -> str:
    """转义 markup 特殊字符；渲染结果与原文一致。"""
    return text.translate(_ESCAPE_TABLE)


def break_long_runs(text: str) -> str:
    """
    给没有断行机会的超长串插入零宽空格，避免被顶出页面右边缘裁掉。

    中日韩文字本身可以在任意位置断行，所以整段跳过，不白白塞进不可见字符。
    """

    def split(match: re.Match[str]) -> str:
        run = match.group(0)
        return _ZERO_WIDTH_SPACE.join(
            run[index : index + _BREAK_AFTER]
            for index in range(0, len(run), _BREAK_AFTER)
        )

    return _LONG_RUN_RE.sub(split, text)


def _escape_string(text: str) -> str:
    """转义 Typst 字符串字面量（用于 `#raw(...)`）。"""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _inline(text: str) -> str:
    parts: list[str] = []
    position = 0
    for match in _INLINE_RE.finditer(text):
        parts.append(escape_markup(break_long_runs(text[position : match.start()])))
        position = match.end()
        parts.append(_inline_match(match))
    parts.append(escape_markup(break_long_runs(text[position:])))
    return "".join(parts)


def _inline_match(match: re.Match[str]) -> str:
    code, label, url, bold_italic, bold, bold_alt, strike, italic, italic_alt = match.groups()
    if code is not None:
        return f"#raw({_escape_string(break_long_runs(code))})"
    if label is not None or url is not None:
        return _link(label or "", url or "")
    if bold_italic is not None:
        return f"*{_emphasis(bold_italic)}*"
    if bold is not None or bold_alt is not None:
        return f"*{_inline(bold or bold_alt or '')}*"
    if strike is not None:
        return f"#strike[{_inline(strike)}]"
    if italic is not None or italic_alt is not None:
        return _emphasis(italic or italic_alt or "")
    # 正则的每个分支都带捕获组，走不到这里；留作兜底而不是静默丢字符。
    return escape_markup(match.group(0))


def _emphasis(body: str) -> str:
    """
    强调：西文用真斜体；汉字没有斜体字形，Typst 也不会合成，改用虚线下划线。

    实测：`_强调_` 在没有斜体面的字体上与不加标记**渲染完全相同**，也就是格式被静默丢掉。
    中文排版本来就不用斜体表示强调（用着重号/加粗），所以这里按脚本分开处理，
    而不是让 `*强调*` 白白消失。
    """
    rendered = _inline(body)
    if _CJK_RE.search(body):
        return f'#underline(stroke: (thickness: 0.06em, dash: "dotted"))[{rendered}]'
    return f"_{rendered}_"


def _link(label: str, target: str) -> str:
    url = target.strip()
    allowed = url.casefold().startswith(_ALLOWED_URL_PREFIXES) or url.startswith(("#", "/"))
    if not allowed:
        # 出图不可点击，URL 直接写出来才有用；不允许的协议只保留文字。
        return escape_markup(break_long_runs(label or target))
    if not label or label == url:
        return escape_markup(break_long_runs(url))
    # 用真正的 link 元素，颜色与下划线交给模板统一管；URL 仍另附一遍，
    # 因为出图不可点击，必须把地址写出来才有用。
    note = f'#text(fill: {_URL_NOTE_FILL})[{escape_markup(break_long_runs(url))}]'
    shown = f'#link({_escape_string(url)})[{escape_markup(break_long_runs(label))}]'
    return f"{shown} ({note})"


def _starts_block(line: str) -> bool:
    return bool(
        _FENCE_RE.match(line)
        or _HEADING_RE.match(line)
        or _HR_RE.match(line)
        or _QUOTE_RE.match(line)
        or _UL_RE.match(line)
        or _OL_RE.match(line)
    )


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _looks_like_table(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    header, separator = lines[index], lines[index + 1]
    return "|" in header and "|" in separator and is_table_separator(separator)


def _consume_list(lines: list[str], index: int) -> tuple[list[tuple[int, bool, str]], int]:
    items: list[tuple[int, bool, str]] = []
    total = len(lines)
    while index < total:
        line = lines[index]
        if not line.strip():
            break
        match = _UL_RE.match(line) or _OL_RE.match(line)
        if match is None:
            # 缩进的续行算上一项的延续，避免把多行列表项拆散。
            if items and line[:1].isspace():
                level, ordered, text = items[-1]
                items[-1] = (level, ordered, f"{text} {line.strip()}")
                index += 1
                continue
            break
        indent, content = match.group(1), match.group(2)
        level = min(len(indent.expandtabs(2)) // 2, _MAX_LIST_LEVEL)
        items.append((level, _OL_RE.match(line) is not None, content.strip()))
        index += 1
    return items, index


def _parse_blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        fence = _FENCE_RE.match(line)
        if fence is not None:
            closing = re.compile(r"^\s*" + re.escape(fence.group(1)[0]) + r"{3,}\s*$")
            body: list[str] = []
            index += 1
            while index < total and not closing.match(lines[index]):
                body.append(lines[index])
                index += 1
            if index < total:
                index += 1  # 吃掉闭合围栏；未闭合时消费到结尾，不丢内容
            blocks.append(("code", fence.group(2), "\n".join(body)))
            continue

        heading = _HEADING_RE.match(line)
        if heading is not None:
            blocks.append(("heading", len(heading.group(1)), heading.group(2).strip()))
            index += 1
            continue

        if _HR_RE.match(line):
            blocks.append(("hr",))
            index += 1
            continue

        if _QUOTE_RE.match(line):
            quoted: list[str] = []
            while index < total:
                match = _QUOTE_RE.match(lines[index])
                if match is None:
                    break
                quoted.append(match.group(1))
                index += 1
            blocks.append(("quote", quoted))
            continue

        if _UL_RE.match(line) or _OL_RE.match(line):
            items, index = _consume_list(lines, index)
            if items:
                blocks.append(("list", items))
            continue

        if _looks_like_table(lines, index):
            header = _split_row(lines[index])
            index += 2
            rows: list[list[str]] = []
            while index < total and lines[index].strip() and "|" in lines[index]:
                rows.append(_split_row(lines[index]))
                index += 1
            if header:
                blocks.append(("table", header, rows))
            continue

        paragraph: list[str] = []
        while index < total and lines[index].strip() and not _starts_block(lines[index]):
            paragraph.append(lines[index])
            index += 1
        blocks.append(("para", paragraph))
    return blocks


def _render_list(items: list[tuple[int, bool, str]], depth: int = 0) -> list[str]:
    """Typst 用缩进表达列表嵌套，所以这里按树递归而不是拼标签。"""
    lines: list[str] = []
    level = items[0][0] if items else 0
    index = 0
    while index < len(items):
        item_level, ordered, text = items[index]
        if item_level < level:
            break
        marker = "+" if ordered else "-"
        lines.append(f"{'  ' * depth}{marker} {_inline(text)}")
        index += 1
        children: list[tuple[int, bool, str]] = []
        while index < len(items) and items[index][0] > level:
            children.append(items[index])
            index += 1
        if children:
            lines.extend(_render_list(children, depth + 1))
    return lines


def _render_table(header: list[str], rows: list[list[str]]) -> str:
    columns = len(header)
    # 短行补齐到列数（否则首列会被当成表头样式）；长行**不截断**——单元格多出来通常是
    # 正文里带了未转义的 `|`，截断等于静默丢正文，宁可让 Typst 折到下一行。
    def cells(values: list[str]) -> str:
        padded = list(values) + [""] * max(0, columns - len(values))
        return ", ".join(f"[{_inline(value)}]" for value in padded)

    parts = [f"#table(columns: {columns}", f"table.header({cells(header)})"]
    parts.extend(cells(row) for row in rows)
    return ", ".join(parts) + ")"


def _render_block(block: Block) -> str:
    kind = block[0]
    if kind == "code":
        language = _LANGUAGE_RE.sub("", block[1])
        arguments = [_escape_string(break_long_runs(block[2])), "block: true"]
        if language:
            arguments.append(f"lang: {_escape_string(language)}")
        return f"#raw({', '.join(arguments)})"
    if kind == "heading":
        level = min(max(block[1], 1), 3)
        return f"{'=' * level} {_inline(block[2])}"
    if kind == "hr":
        return _HORIZONTAL_RULE
    if kind == "quote":
        inner = _render_blocks(_parse_blocks(block[1]))
        return f"#quote[\n{inner}\n]"
    if kind == "list":
        return "\n".join(_render_list(block[1]))
    if kind == "table":
        return _render_table(block[1], block[2])
    # 段内换行是分段语义的一部分，必须显式转成 Typst 的硬换行（单个换行会被折叠成空格）。
    return " \\\n".join(_inline(line) for line in block[1])


def _render_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(_render_block(block) for block in blocks)


def render_markdown_typst(text: str) -> str:
    """把 Markdown 子集渲染成 Typst 标记（作为文档正文插入模板）。"""
    return _render_blocks(_parse_blocks(normalize_real_newlines(text).split("\n")))
