from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


WarnCallback = Callable[[str], None]

DEFAULT_LLM_SPLIT_PROMPT = (
    "请将下面的文本整理成自然的即时聊天分段。每段表达一个完整意群，通常保留 1-2 句；"
    "短回复保持单段，长回复优先在话题切换、语义转折、动作与台词边界处分段。"
    "避免把称谓、否定结构、数字、URL、代码、JSON 或紧密关联的上下文拆开。"
    "分段目标：{segment_requirement}；"
    "自然性与语义完整性优先，不要为了凑数或凑长度机械切割。\n\n"
    "待分段文本：\n{text}"
)


@dataclass(frozen=True)
class SegmentRange:
    """期望段数区间（闭区间）。None 表示该侧不限制。"""

    minimum: int | None
    maximum: int | None

    def contains(self, count: int) -> bool:
        if self.minimum is not None and count < self.minimum:
            return False
        if self.maximum is not None and count > self.maximum:
            return False
        return True

    def describe(self) -> str:
        """提示词里的段数要求，与判定用同一组值：区间 / 只限上限 / 只限下限 / 固定段数。"""
        if self.minimum is None and self.maximum is None:
            return "段数不限"
        if self.minimum is None:
            return f"全文最多 {self.maximum} 段"
        if self.maximum is None:
            return f"全文至少 {self.minimum} 段"
        if self.minimum == self.maximum:
            return f"全文分为 {self.minimum} 段"
        return f"全文分为 {self.minimum} 到 {self.maximum} 段"


UNBOUNDED_SEGMENTS = SegmentRange(None, None)


def parse_segment_range(raw: object) -> tuple[SegmentRange, bool]:
    """
    解析 ``x:y`` 形式的段数区间，返回 (区间, 是否需要告警)。

    只写一边合法：``2:`` 表示至少 2 段，``:5`` 表示至多 5 段，留空表示不限。写反（下限大于上限）、
    负数、非数字都退回「不限」并要求告警——静默取一半会让用户以为配置生效了。
    """
    if raw is None:
        return UNBOUNDED_SEGMENTS, False
    text = str(raw).strip()
    if not text:
        return UNBOUNDED_SEGMENTS, False
    if ":" not in text:
        number = _to_int(text)
        if number is None or number < 0:
            return UNBOUNDED_SEGMENTS, True
        # "0" = 至少 0 段，语义上等于不限；显式归一到 None，避免下游看到 minimum=0 后
        # 误判成「必须 0 段才算达标」。
        return SegmentRange(number if number > 0 else None, None), False
    if text.count(":") > 1:
        return UNBOUNDED_SEGMENTS, True
    left, right = text.split(":")
    minimum = _to_int(left) if left.strip() else None
    maximum = _to_int(right) if right.strip() else None
    if (left.strip() and minimum is None) or (right.strip() and maximum is None):
        return UNBOUNDED_SEGMENTS, True
    if minimum is not None and minimum < 0:
        return UNBOUNDED_SEGMENTS, True
    if maximum is not None and maximum < 0:
        return UNBOUNDED_SEGMENTS, True
    if minimum is not None and maximum is not None and minimum > maximum:
        return UNBOUNDED_SEGMENTS, True
    return SegmentRange(minimum or None, maximum or None), False


def _to_int(value: str) -> int | None:
    try:
        return int(value.strip())
    except (TypeError, ValueError):
        return None


class SplitScope(str, Enum):
    LLM_ONLY = "LLM_ONLY"
    ALL = "ALL"


class ComponentPolicy(str, Enum):
    SEPARATE = "单独发送"
    FOLLOW_PREVIOUS = "跟随上一段"
    FOLLOW_NEXT = "跟随下一段"
    EMBED = "保持原位置"


class QuoteMode(str, Enum):
    NONE = "不引用"
    ALWAYS = "始终引用原消息"
    SMART = "智能引用"


class DelayMode(str, Enum):
    FIXED = "固定间隔"
    PER_CHARACTER = "按字数"
    LOG = "对数"


class RenderEngine(str, Enum):
    LOCAL = "本地渲染"
    BUILTIN = "AstrBot 内置渲染"


class SplitMode(str, Enum):
    """分段方式：规则分段按分段符切，LLM 分段额外调用模型。"""

    RULE = "规则分段"
    LLM = "LLM 分段"


class LongReplyAction(str, Enum):
    """长回复（或分完仍超限）的处理方式。"""

    IMAGE = "转成图片"
    PLAIN = "原样发送"


class RenderFont(str, Enum):
    KAI = "楷体（Times + 楷体）"
    SONG = "宋体（Times + 宋体）"
    HEI = "黑体（Times + 黑体）"


@dataclass(frozen=True)
class TextRuleConfig:
    extra_split_points: tuple[str, ...]
    interpret_literal_newlines: bool
    strip_segment_whitespace: bool
    strip_segment_tail_chars: str
    emoticon_protection: bool
    # 分段前清洗与分段后清理是整条流水线的公共步骤，两种分段方式都要走。
    pre_split_regex: tuple[str, ...] = ()
    post_split_regex: tuple[str, ...] = ()


@dataclass(frozen=True)
class LlmSegmenterConfig:
    provider_id: str
    runtime_rule: str
    allow_text_changes: bool = False
    # 与判定共用同一组值，注入提示词时不会与判定线脱钩。
    segment_range: SegmentRange = UNBOUNDED_SEGMENTS
    segment_max_length: int = 0
    # 勾选时主模型分得达标就直接采用，仅在不达标时才调用分段模型。
    skip_when_native_ok: bool = True

    @property
    def segment_requirement(self) -> str:
        """段数区间与单段上限拼成一句话注入提示词：判定与提示词因此同源。"""
        length = (
            f"每段不超过 {self.segment_max_length} 字"
            if self.segment_max_length > 0
            else "单段长度不限"
        )
        return f"{self.segment_range.describe()}，{length}"


@dataclass(frozen=True)
class MediaPolicyConfig:
    image: ComponentPolicy

    def for_kind(self, kind: str) -> ComponentPolicy:
        if kind == "Image":
            return self.image
        return ComponentPolicy.EMBED


@dataclass(frozen=True)
class QuotePolicyConfig:
    mode: QuoteMode


@dataclass(frozen=True)
class DelayConfig:
    seconds: float
    mode: DelayMode = DelayMode.FIXED
    seconds_per_character: float = 0.025
    minimum_seconds: float = 0.5
    maximum_seconds: float = 2.5
    jitter_seconds: float = 0.0
    # 「对数」用自己的底数与系数：与「固定间隔」「按字数」的参数不共用，配置页
    # 才能按所选模式只展示对应项（condition 不支持或逻辑）。
    log_base_seconds: float = 0.8
    log_factor_seconds: float = 0.25


@dataclass(frozen=True)
class LoggingConfig:
    log_original_text: bool
    log_with_bot_id: bool


@dataclass(frozen=True)
class BlacklistConfig:
    group_ids: frozenset[str]
    friend_ids: frozenset[str]


@dataclass(frozen=True)
class BubbleReplyConfig:
    scope: SplitScope
    long_reply_threshold: int
    long_reply_action: LongReplyAction
    split_mode: SplitMode
    render_engine: RenderEngine
    render_font: RenderFont
    blacklist: BlacklistConfig
    text_rules: TextRuleConfig
    llm: LlmSegmenterConfig
    media: MediaPolicyConfig
    quote: QuotePolicyConfig
    delay: DelayConfig
    logging: LoggingConfig


def _segment_range(value: Any, warn: WarnCallback) -> SegmentRange:
    parsed, invalid = parse_segment_range(value)
    if invalid:
        warn("split_settings.expected_segment_range")
    return parsed


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name, {})
    return value if isinstance(value, Mapping) else {}


def _bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _int(value: Any, default: int, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, parsed)


def _float(value: Any, default: float, minimum: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(minimum, parsed)


def _enum(
    enum_type: type[Enum],
    value: Any,
    default: Enum,
    field_name: str,
    warn: WarnCallback,
) -> Enum:
    try:
        return enum_type(str(value))
    except (TypeError, ValueError):
        warn(field_name)
        return default


def _string_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        values = value.splitlines()
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = value
    else:
        return ()
    return tuple(str(item) for item in values if str(item))


def _validated_patterns(
    value: Any,
    field_name: str,
    warn: WarnCallback,
) -> tuple[str, ...]:
    valid: list[str] = []
    for pattern in _string_tuple(value):
        try:
            re.compile(pattern)
        except re.error:
            warn(field_name)
            continue
        valid.append(pattern)
    return tuple(valid)


def _blacklist(value: Any, warn: WarnCallback) -> BlacklistConfig:
    group_ids: set[str] = set()
    friend_ids: set[str] = set()
    for item in _string_tuple(value):
        prefix, separator, identifier = item.strip().partition(":")
        identifier = identifier.strip()
        if separator and identifier and prefix.upper() == "G":
            group_ids.add(identifier)
        elif separator and identifier and prefix.upper() == "F":
            friend_ids.add(identifier)
        else:
            warn("basic_settings.blacklist")
    return BlacklistConfig(frozenset(group_ids), frozenset(friend_ids))


def load_runtime_config(
    raw: Mapping[str, Any] | None,
    warn: WarnCallback | None = None,
) -> BubbleReplyConfig:
    raw = raw if isinstance(raw, Mapping) else {}
    warn = warn or (lambda _field: None)

    basic = _section(raw, "basic_settings")
    pre_split = _section(raw, "split_pre_settings")
    split = _section(raw, "split_settings")
    post_split = _section(raw, "split_post_settings")
    quote_media = _section(raw, "quote_media_settings")
    delay = _section(raw, "delay_settings")

    scope = _enum(
        SplitScope,
        basic.get("split_scope", SplitScope.LLM_ONLY.value),
        SplitScope.LLM_ONLY,
        "basic_settings.split_scope",
        warn,
    )
    image_policy = _enum(
        ComponentPolicy,
        quote_media.get("image_strategy", ComponentPolicy.EMBED.value),
        ComponentPolicy.EMBED,
        "quote_media_settings.image_strategy",
        warn,
    )
    quote_mode = _enum(
        QuoteMode,
        quote_media.get("quote_mode", QuoteMode.NONE.value),
        QuoteMode.NONE,
        "quote_media_settings.quote_mode",
        warn,
    )
    delay_mode = _enum(
        DelayMode,
        delay.get("delay_mode", DelayMode.FIXED.value),
        DelayMode.FIXED,
        "delay_settings.delay_mode",
        warn,
    )
    minimum_delay_seconds = _float(
        delay.get("minimum_delay_seconds", 0.5),
        0.5,
    )
    maximum_delay_seconds = _float(
        delay.get("maximum_delay_seconds", 2.5),
        2.5,
    )
    if maximum_delay_seconds < minimum_delay_seconds:
        warn("delay_settings.maximum_delay_seconds")
        maximum_delay_seconds = minimum_delay_seconds
    tail_chars = post_split.get("strip_segment_tail_chars", "")
    if isinstance(tail_chars, (list, tuple, set, frozenset)):
        tail_chars = "".join(str(item) for item in tail_chars)
    elif not isinstance(tail_chars, str):
        tail_chars = str(tail_chars or "")

    runtime_rule = str(
        split.get("llm_split_prompt", DEFAULT_LLM_SPLIT_PROMPT)
        or DEFAULT_LLM_SPLIT_PROMPT
    ).strip()
    # 缺 {text} 就没有正文可分段；缺 {segment_requirement} 则模型看不到段数与单段上限，
    # 而判定照旧按配置判——两者都只表现为「永远不达标」，必须在日志里留痕。
    missing_markers = [
        marker
        for marker in ("{text}", "{segment_requirement}")
        if marker not in runtime_rule
    ]
    if missing_markers:
        warn("split_settings.llm_split_prompt")
    if "{text}" in missing_markers:
        runtime_rule = f"{runtime_rule}\n\n{{text}}"

    expected_segment_range = _segment_range(
        split.get("expected_segment_range", "1:5"),
        warn,
    )
    expected_segment_length = _int(
        split.get("expected_segment_length", 80),
        80,
    )

    return BubbleReplyConfig(
        scope=scope,  # type: ignore[arg-type]
        long_reply_threshold=_int(
            basic.get("long_reply_threshold", 0),
            0,
        ),
        long_reply_action=_enum(  # type: ignore[arg-type]
            LongReplyAction,
            basic.get("long_reply_action", LongReplyAction.IMAGE.value),
            LongReplyAction.IMAGE,
            "basic_settings.long_reply_action",
            warn,
        ),
        split_mode=_enum(  # type: ignore[arg-type]
            SplitMode,
            split.get("split_mode", SplitMode.RULE.value),
            SplitMode.RULE,
            "split_settings.split_mode",
            warn,
        ),
        render_engine=_enum(  # type: ignore[arg-type]
            RenderEngine,
            basic.get("render_engine", RenderEngine.LOCAL.value),
            RenderEngine.LOCAL,
            "basic_settings.render_engine",
            warn,
        ),
        render_font=_enum(  # type: ignore[arg-type]
            RenderFont,
            basic.get("render_font", RenderFont.KAI.value),
            RenderFont.KAI,
            "basic_settings.render_font",
            warn,
        ),
        blacklist=_blacklist(basic.get("blacklist", []), warn),
        text_rules=TextRuleConfig(
            extra_split_points=tuple(
                point
                for point in _string_tuple(split.get("extra_split_points", []))
                if point
            ),
            interpret_literal_newlines=_bool(
                pre_split.get("interpret_literal_newlines", False),
                False,
            ),
            strip_segment_whitespace=_bool(
                post_split.get("strip_segment_whitespace", True),
                True,
            ),
            strip_segment_tail_chars=tail_chars,
            emoticon_protection=_bool(
                pre_split.get("emoticon_protection", True),
                True,
            ),
            pre_split_regex=_validated_patterns(
                pre_split.get("remove_before_split_regex", []),
                "split_pre_settings.remove_before_split_regex",
                warn,
            ),
            post_split_regex=_validated_patterns(
                post_split.get("sanitize_llm_output_regex", []),
                "split_post_settings.sanitize_llm_output_regex",
                warn,
            ),
        ),
        llm=LlmSegmenterConfig(
            provider_id=str(split.get("llm_split_provider", "") or "").strip(),
            runtime_rule=runtime_rule,
            allow_text_changes=_bool(
                split.get("allow_llm_text_changes", False),
                False,
            ),
            segment_range=expected_segment_range,
            segment_max_length=expected_segment_length,
            skip_when_native_ok=_bool(
                split.get("skip_llm_when_native_ok", True),
                True,
            ),
        ),
        media=MediaPolicyConfig(
            image=image_policy,  # type: ignore[arg-type]
        ),
        quote=QuotePolicyConfig(
            mode=quote_mode,  # type: ignore[arg-type]
        ),
        delay=DelayConfig(
            seconds=_float(delay.get("delay_seconds", 0.8), 0.8),
            mode=delay_mode,  # type: ignore[arg-type]
            seconds_per_character=_float(
                delay.get("seconds_per_character", 0.025),
                0.025,
            ),
            minimum_seconds=minimum_delay_seconds,
            maximum_seconds=maximum_delay_seconds,
            jitter_seconds=_float(
                delay.get("random_jitter_seconds", 0.0),
                0.0,
            ),
            log_base_seconds=_float(
                delay.get("log_base_seconds", 0.8),
                0.8,
            ),
            log_factor_seconds=_float(
                delay.get("log_factor_seconds", 0.25),
                0.25,
            ),
        ),
        logging=LoggingConfig(
            log_original_text=_bool(
                raw.get("log_original_text", False),
                False,
            ),
            log_with_bot_id=_bool(
                raw.get("log_with_bot_id", False),
                False,
            ),
        ),
    )
