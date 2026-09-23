from __future__ import annotations

import asyncio
import secrets
import tempfile
from pathlib import Path
from typing import Any

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, ResultContentType, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools

from .config import (
    BubbleReplyConfig,
    QuoteMode,
    RenderEngine,
    SplitScope,
    load_runtime_config,
)
from .domain.models import ComponentToken, PlannedSegment
from .domain.planner import apply_segment_limit, plan_delivery
from .domain.text_rules import prepare_text_for_planning
from .integrations.astrbot_gateway import AstrBotGateway, ResultSnapshot
from .services.delivery_orchestrator import (
    ConfiguredDelayPolicy,
    DeliveryOrchestrator,
)
from .services.llm_segmenter import LlmSegmenter, SegmentContext
from .services.plugin_identity import read_plugin_identity
from .services.local_renderer import (
    LOCAL_RENDER_TIMEOUT_SECONDS,
    LocalImageRenderer,
)
from .services.render_output import RENDER_TIMEOUT_SECONDS, is_usable_image_file
from .services.smart_reply_tracker import RequestMark, SmartReplyTracker

_PLUGIN_DIR = Path(__file__).resolve().parent
_T2I_TEMPLATE_PATH = _PLUGIN_DIR / "t2i" / "template.typ"
_T2I_OUTPUT_DIR = Path(tempfile.gettempdir()) / "bubble_reply_t2i"


DECORATE_PRIORITY = -100_000
INCOMING_PRIORITY = 100_000
REQUEST_MARK_KEY = "_bubble_reply_request_mark"
EMOTICON_PROTOCOL_MARKER = "[bubble-reply-emoticon-protocol-v1]"
EMOTICON_PROTOCOL = f"""{EMOTICON_PROTOCOL_MARKER}
当回复中出现颜文字时，请逐字使用
<bubble-reply-emoticon>颜文字原文</bubble-reply-emoticon>
包裹该颜文字。标签及内部内容都必须原样保留；如需换行，只能在标签整体之前或之后，
不得在标签内部插入换行；普通 Markdown 三反引号代码围栏不使用此标签替代。"""

_SMART_QUOTE_OBSERVER_ENABLED = False
_SMART_QUOTE_GROUP_BLACKLIST: frozenset[str] = frozenset()
_SMART_QUOTE_FRIEND_BLACKLIST: frozenset[str] = frozenset()


class _SmartQuoteObserverFilter(filter.CustomFilter):
    def filter(self, event: AstrMessageEvent, cfg: AstrBotConfig) -> bool:
        del cfg
        if not _SMART_QUOTE_OBSERVER_ENABLED:
            return False
        # 平台若把 bot 自身消息回送为入站事件，也将其计入打断检测。
        group_id = str(event.get_group_id() or "")
        if group_id:
            return group_id not in _SMART_QUOTE_GROUP_BLACKLIST
        sender_id = str(event.get_sender_id() or "")
        return sender_id not in _SMART_QUOTE_FRIEND_BLACKLIST


class BubbleReplyPlugin(Star):
    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | None = None,
    ) -> None:
        super().__init__(context, config)
        # A plugin config is supplied by StarManager in production.  Keep the
        # no-config path side-effect free for import/contract tests.
        self._raw_config = config if config is not None else {}
        self._tracker = SmartReplyTracker()
        self._runtime: BubbleReplyConfig
        self._segmenter: LlmSegmenter
        self._orchestrator: DeliveryOrchestrator
        self._local_renderer: LocalImageRenderer | None = None
        self._rebuild_services()

    def _font_cache_dir(self) -> Path:
        """字体是运行期资源，下载到 plugin_data（StarTools 指定名字），不进插件仓库。"""
        return Path(StarTools.get_data_dir("bubble_reply")) / "fonts"

    def _config_warning(self, field_name: str) -> None:
        logger.warning("[BubbleReply] config_warning field=%s", field_name)

    def _rebuild_services(self) -> None:
        global _SMART_QUOTE_FRIEND_BLACKLIST
        global _SMART_QUOTE_GROUP_BLACKLIST, _SMART_QUOTE_OBSERVER_ENABLED
        self._runtime = load_runtime_config(self._raw_config, self._config_warning)
        _SMART_QUOTE_OBSERVER_ENABLED = self._runtime.quote.mode == QuoteMode.SMART
        _SMART_QUOTE_GROUP_BLACKLIST = self._runtime.blacklist.group_ids
        _SMART_QUOTE_FRIEND_BLACKLIST = self._runtime.blacklist.friend_ids
        self._segmenter = LlmSegmenter(self._runtime.llm, logger)
        self._orchestrator = DeliveryOrchestrator(
            ConfiguredDelayPolicy(self._runtime.delay),
            logger,
        )
        plugin_name, plugin_version = read_plugin_identity(_PLUGIN_DIR)
        self._local_renderer = (
            LocalImageRenderer(
                template_path=_T2I_TEMPLATE_PATH,
                cache_dir=self._font_cache_dir(),
                output_dir=_T2I_OUTPUT_DIR,
                font=self._runtime.render_font,
                plugin_name=plugin_name,
                plugin_version=plugin_version,
            )
            if self._runtime.render_fallback_to_image
            and self._runtime.render_engine is RenderEngine.LOCAL
            else None
        )

    async def initialize(self) -> None:
        self._rebuild_services()
        logger.info("[BubbleReply] initialized")

    async def terminate(self) -> None:
        global _SMART_QUOTE_FRIEND_BLACKLIST
        global _SMART_QUOTE_GROUP_BLACKLIST, _SMART_QUOTE_OBSERVER_ENABLED
        _SMART_QUOTE_OBSERVER_ENABLED = False
        _SMART_QUOTE_GROUP_BLACKLIST = frozenset()
        _SMART_QUOTE_FRIEND_BLACKLIST = frozenset()
        # Typst 渲染没有常驻资源要释放，丢掉引用即可。
        self._local_renderer = None
        self._tracker.clear()

    def _is_blacklisted(self, gateway: AstrBotGateway) -> bool:
        if gateway.is_group:
            return gateway.group_id in self._runtime.blacklist.group_ids
        return gateway.sender_id in self._runtime.blacklist.friend_ids

    def _request_is_eligible(self, gateway: AstrBotGateway) -> bool:
        return not self._is_blacklisted(gateway)

    def _skip_reason(
        self,
        gateway: AstrBotGateway,
        snapshot: ResultSnapshot,
    ) -> str | None:
        if snapshot.content_type in {
            ResultContentType.STREAMING_RESULT,
            ResultContentType.STREAMING_FINISH,
        }:
            return "streaming"
        if self._runtime.scope == SplitScope.LLM_ONLY and not snapshot.is_llm_result:
            return "scope"
        if self._is_blacklisted(gateway):
            return "blacklist"
        limit = self._runtime.max_length_to_disable
        if limit > 0 and snapshot.plain_text_length > limit:
            return "length_limit"
        return None

    def _log_prefix(self, gateway: AstrBotGateway) -> str:
        if self._runtime.logging.log_with_bot_id and gateway.platform_id:
            # 保留模块名并追加平台标识（对齐 softblock 的 [模块][platform:{id}] 形式）。
            return f"[BubbleReply][platform:{gateway.platform_id}]"
        return "[BubbleReply]"

    def _debug(self, message: str, *args) -> None:
        # 诊断细节统一走 debug 级别；日志等级由 WebUI 插件详情页按插件独立调整。
        logger.debug(message, *args)

    @filter.event_message_type(filter.EventMessageType.ALL, priority=INCOMING_PRIORITY)
    @filter.custom_filter(
        _SmartQuoteObserverFilter,
        False,
        priority=INCOMING_PRIORITY,
    )
    async def observe_incoming_message(self, event: AstrMessageEvent) -> None:
        gateway = AstrBotGateway(self.context, event)
        if gateway.is_noise_event():
            # 系统消息、notice/request、戳一戳不推进打断序号，只累积噪声计数。
            self._tracker.note_noise(gateway.umo)
            self._debug("%s observe=noise umo=%s", self._log_prefix(gateway), gateway.umo)
            return
        mark = self._tracker.begin(gateway.umo, gateway.message_id)
        gateway.set_extra(REQUEST_MARK_KEY, mark)
        self._debug(
            "%s observe=begin umo=%s seq=%s msg=%s",
            self._log_prefix(gateway),
            gateway.umo,
            mark.sequence,
            gateway.message_id,
        )

    @filter.on_llm_request()
    async def on_llm_request(
        self,
        event: AstrMessageEvent,
        request: ProviderRequest,
    ) -> None:
        gateway = AstrBotGateway(self.context, event)
        if not self._request_is_eligible(gateway):
            return

        if self._runtime.quote.mode == QuoteMode.SMART:
            mark = gateway.get_extra(REQUEST_MARK_KEY)
            if not isinstance(mark, RequestMark):
                mark = self._tracker.begin(gateway.umo, gateway.message_id)
                gateway.set_extra(REQUEST_MARK_KEY, mark)

        if self._runtime.text_rules.emoticon_protection:
            if gateway.expects_visible_streaming():
                self._debug(
                    "%s emoticon_protocol skipped reason=streaming",
                    self._log_prefix(gateway),
                )
                return
            current = request.system_prompt or ""
            if EMOTICON_PROTOCOL_MARKER not in current:
                request.system_prompt = f"{current}\n\n{EMOTICON_PROTOCOL}".strip()

    def _should_add_quote(
        self,
        gateway: AstrBotGateway,
        mark: RequestMark | None,
        sequence_baseline: int | None = None,
    ) -> bool:
        policy = self._runtime.quote
        if policy.mode == QuoteMode.NONE:
            return False
        if policy.mode == QuoteMode.ALWAYS:
            return True
        if gateway.platform_name.lower() == "dingtalk":
            return False
        interrupted = self._tracker.was_interrupted(
            gateway.umo,
            mark,
            sequence_baseline,
        )
        self._debug(
            "%s quote=smart interrupted=%s mark_seq=%s baseline=%s latest=%s umo=%s",
            self._log_prefix(gateway),
            interrupted,
            getattr(mark, "sequence", None),
            sequence_baseline,
            self._tracker.latest_sequence_for(gateway.umo),
            gateway.umo,
        )
        return interrupted

    def _content_log(self, original: str, final_text: str) -> None:
        if not self._runtime.logging.log_original_text:
            return
        # Never combine message content with an account-bearing log prefix.
        self._debug("[BubbleReply] 原文本: %s", original)
        self._debug("[BubbleReply] 分段后: %s", final_text)

    async def _render_with_local_engine(self, text: str, log_prefix: str) -> str | None:
        renderer = self._local_renderer
        if renderer is None:
            return None
        try:
            path = await asyncio.wait_for(
                renderer.render(text),
                timeout=LOCAL_RENDER_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning(
                "%s t2i_fallback engine=local failed error_type=%s",
                log_prefix,
                type(exc).__name__,
            )
            return None
        if not is_usable_image_file(str(path or "")):
            logger.warning("%s t2i_fallback engine=local unusable_output", log_prefix)
            return None
        return str(path)

    async def _render_with_builtin_engine(
        self, text: str, log_prefix: str
    ) -> str | None:
        try:
            path = await asyncio.wait_for(
                self.text_to_image(text, return_url=False),
                timeout=RENDER_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.warning(
                "%s t2i_fallback engine=builtin failed error_type=%s",
                log_prefix,
                type(exc).__name__,
            )
            return None
        # AstrBot 的 return_url=False 路径不校验 HTTP 状态码，错误响应体会被当成
        # 图片文件返回；这里必须自己确认产出可解码，否则宁可回退原文也不要发坏图。
        if not is_usable_image_file(str(path or "")):
            logger.warning(
                "%s t2i_fallback engine=builtin unusable_output path_present=%s",
                log_prefix,
                bool(path),
            )
            return None
        return str(path)

    async def _render_text_to_image(self, text: str, log_prefix: str) -> str | None:
        """本地渲染优先，失败再退回 AstrBot 内置渲染；都失败返回 None。"""
        path = await self._render_with_local_engine(text, log_prefix)
        if path is not None:
            logger.info("%s t2i_fallback engine=local text_len=%s", log_prefix, len(text))
            return path
        path = await self._render_with_builtin_engine(text, log_prefix)
        if path is not None:
            logger.info(
                "%s t2i_fallback engine=builtin text_len=%s",
                log_prefix,
                len(text),
            )
        return path

    async def _render_fallback_to_image(
        self,
        gateway: AstrBotGateway,
        plain_parts: list[str],
        reply_component: Any | None,
        log_prefix: str,
    ) -> bool:
        """最终回退时把纯文本渲染成图,结果链替换为 [Reply?, Image]。

        渲染抛错、超时或产出不是可解码图片时返回 False,调用方保持原样发送。
        """
        text = "\n".join(part for part in plain_parts if part)
        if not text.strip():
            return False
        path = await self._render_text_to_image(text, log_prefix)
        if path is None:
            return False
        components: list[ComponentToken] = []
        if reply_component is not None:
            components.append(gateway.to_token(reply_component))
        components.append(gateway.to_token(Comp.Image.fromFileSystem(str(path))))
        segment = PlannedSegment.from_components(components)
        gateway.replace_result_segments([segment])
        # 渲染产物含聊天正文：登记后由核心在事件结束时回收，不长期留在磁盘上。
        gateway.track_temporary_local_file(str(path))
        return True

    @filter.on_decorating_result(priority=DECORATE_PRIORITY)
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        gateway = AstrBotGateway(self.context, event)
        snapshot = gateway.read_result()
        if snapshot is None or not snapshot.chain:
            return

        mark = gateway.get_extra(REQUEST_MARK_KEY)
        log_prefix = self._log_prefix(gateway)
        # 本轮回复即将发出：在任何 await 之前先推进一次 bot 回复序号，让同会话
        # 后续请求能识别「中间插入了 bot 自己的回复」。on_decorating_result 不
        # 经会话锁串行化，越早推进越不容易与其他请求的引用决策交错；返回值是
        # 推进前的序号，供本轮自身决策排除自己（否则会自引用）。
        sequence_baseline = self._tracker.note_outgoing(gateway.umo)
        self._debug(
            "%s note_outgoing umo=%s baseline=%s latest=%s",
            log_prefix,
            gateway.umo,
            sequence_baseline,
            self._tracker.latest_sequence_for(gateway.umo),
        )
        skip_reason = self._skip_reason(gateway, snapshot)
        if skip_reason is not None:
            self._debug(
                "%s skip reason=%s",
                log_prefix,
                skip_reason,
            )
            # 即使本轮跳过分段，也统一清理插件私有 XML 标签。
            gateway.strip_internal_bubble_reply_xml_tags()
            # strip 会把 Plain 组件换成新对象，此前取到的 snapshot 仍是清理前的旧组件；
            # 不重读的话回退渲染图里会残留内部标签原文。
            stripped_snapshot = gateway.read_result()
            if stripped_snapshot is not None:
                snapshot = stripped_snapshot
            if skip_reason == "length_limit" and self._runtime.render_fallback_to_image:
                plain_parts = [
                    str(component.text)
                    for component in snapshot.chain
                    if isinstance(component, Comp.Plain)
                ]
                media_present = any(
                    not isinstance(component, (Comp.Plain, Comp.Reply))
                    for component in snapshot.chain
                )
                reply_component = next(
                    (
                        component
                        for component in snapshot.chain
                        if isinstance(component, Comp.Reply)
                    ),
                    None,
                )
                if not media_present and await self._render_fallback_to_image(
                    gateway,
                    plain_parts,
                    reply_component,
                    log_prefix,
                ):
                    self._tracker.finish(gateway.umo, mark)
                    return
            self._tracker.finish(gateway.umo, mark)
            return

        trace_id = secrets.token_hex(4)
        tokens: list[ComponentToken] = []
        baseline_tokens: list[ComponentToken] = []
        try:
            for component in snapshot.chain:
                token = gateway.to_token(component)
                if token.kind != "Plain":
                    baseline_tokens.append(token)
                    tokens.append(token)
                    continue

                original = str(token.payload)
                candidate = await self._segmenter.segment(
                    original,
                    SegmentContext(
                        gateway=gateway,
                        trace_id=trace_id,
                        log_prefix=log_prefix,
                    ),
                )
                baseline_prepared = prepare_text_for_planning(
                    candidate.cleaned,
                    extra_split_points=self._runtime.text_rules.extra_split_points,
                    interpret_literals=(
                        self._runtime.text_rules.interpret_literal_newlines
                    ),
                    emoticon_protection=self._runtime.text_rules.emoticon_protection,
                )
                chosen = candidate.layout_text or candidate.cleaned
                prepared = prepare_text_for_planning(
                    chosen,
                    extra_split_points=self._runtime.text_rules.extra_split_points,
                    # 统一按配置还原占位符:主 LLM 原文的字面量命运不因分段成败改变;
                    # 分段 LLM 新增的字面量在 prepare 内无条件折叠为换行。
                    interpret_literals=(
                        self._runtime.text_rules.interpret_literal_newlines
                    ),
                    emoticon_protection=self._runtime.text_rules.emoticon_protection,
                )
                self._content_log(original, prepared)
                baseline_tokens.append(ComponentToken("Plain", baseline_prepared))
                tokens.append(ComponentToken("Plain", prepared))

            should_reply = self._should_add_quote(
                gateway,
                mark,
                sequence_baseline,
            )
            reply_token = gateway.make_reply_token() if should_reply else None
            baseline_plan = plan_delivery(
                baseline_tokens,
                media=self._runtime.media,
                strip_segment_tail_chars=self._runtime.text_rules.strip_segment_tail_chars,
                strip_segment_whitespace=(
                    self._runtime.text_rules.strip_segment_whitespace
                ),
                should_add_reply=should_reply,
                reply_token=reply_token,
            )
            plan = plan_delivery(
                tokens,
                media=self._runtime.media,
                strip_segment_tail_chars=self._runtime.text_rules.strip_segment_tail_chars,
                strip_segment_whitespace=(
                    self._runtime.text_rules.strip_segment_whitespace
                ),
                should_add_reply=should_reply,
                reply_token=reply_token,
            )
            candidate_segments = len(plan.all_segments)
            baseline_segments = len(baseline_plan.all_segments)
            limit = self._runtime.max_segments_to_disable
            plan = apply_segment_limit(plan, baseline_plan, limit)
            logger.info(
                "%s plan mode=%s segments=%s candidate_segments=%s baseline_segments=%s limit=%s text_len=%s reason=%s trace=%s",
                log_prefix,
                plan.mode,
                len(plan.all_segments),
                candidate_segments,
                baseline_segments,
                limit,
                sum(segment.plain_text_length for segment in plan.all_segments),
                plan.reason,
                trace_id,
            )
            if (
                plan.mode == "respond_only"
                and plan.reason == "segment_limit"
                and self._runtime.render_fallback_to_image
            ):
                plain_parts = [
                    str(token.payload)
                    for segment in plan.respond_segments
                    for token in segment.components
                    if token.kind == "Plain"
                ]
                media_present = any(
                    token.kind not in {"Plain", "Reply"}
                    for segment in plan.respond_segments
                    for token in segment.components
                )
                reply_component = next(
                    (
                        token.payload
                        for segment in plan.respond_segments
                        for token in segment.components
                        if token.kind == "Reply"
                    ),
                    None,
                )
                if not media_present and await self._render_fallback_to_image(
                    gateway,
                    plain_parts,
                    reply_component,
                    log_prefix,
                ):
                    return
            await self._orchestrator.execute(
                plan,
                gateway,
                trace_id=trace_id,
                log_prefix=log_prefix,
            )
        finally:
            self._tracker.finish(gateway.umo, mark)
