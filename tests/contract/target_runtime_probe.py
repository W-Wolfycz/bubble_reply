"""Small probe intended for the real AstrBot 4.26.x Python environment."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import astrbot.api.message_components as Comp
from astrbot.api.event import MessageEventResult, ResultContentType
from astrbot.api.provider import ProviderRequest
from astrbot.core.config.astrbot_config import AstrBotConfig
from astrbot.core.platform.message_type import MessageType
from astrbot.core.star.star_handler import EventType, star_handlers_registry

from bubble_reply.domain.models import PlannedSegment
from bubble_reply.integrations.astrbot_gateway import AstrBotGateway
from bubble_reply.main import BubbleReplyPlugin, DECORATE_PRIORITY


class _Event:
    def __init__(
        self,
        result: MessageEventResult,
        message_type: MessageType = MessageType.FRIEND_MESSAGE,
    ) -> None:
        self._result = result
        self._message_type = message_type
        self._extra: dict[str, object] = {}
        self.sent = []
        self.tracked_temp_files: list[str] = []
        self.unified_msg_origin = "platform_demo:FriendMessage:session_demo"
        self.session_id = "session_demo"
        self.message_obj = type("Message", (), {"message_id": "message_demo"})()
        self.platform_meta = type(
            "PlatformMeta",
            (),
            {"support_streaming_message": True},
        )()

    def get_result(self):
        return self._result

    async def send(self, chain) -> None:
        self.sent.append(chain)

    def get_sender_id(self) -> str:
        return "10001"

    def get_self_id(self) -> str:
        return "10002"

    def get_platform_name(self) -> str:
        return "platform_demo"

    def get_platform_id(self) -> str:
        return "platform_demo"

    def get_group_id(self) -> str:
        return ""

    def get_message_type(self):
        return self._message_type

    def get_messages(self):
        return list(self._result.chain)

    def get_extra(self, key, default=None):
        return self._extra.get(key, default)

    def set_extra(self, key, value) -> None:
        self._extra[key] = value

    def track_temporary_local_file(self, path: str) -> None:
        if path and path not in self.tracked_temp_files:
            self.tracked_temp_files.append(path)


class _Context:
    def __init__(
        self,
        *,
        streaming_response: bool = False,
        unsupported_strategy: str = "realtime_segmenting",
    ) -> None:
        self.streaming_response = streaming_response
        self.unsupported_strategy = unsupported_strategy

    def get_config(self, _umo=None):
        return {
            "provider_settings": {
                "streaming_response": self.streaming_response,
                "unsupported_streaming_strategy": self.unsupported_strategy,
            }
        }


async def _run() -> None:
    schema_path = Path(__file__).resolve().parents[2] / "_conf_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temp_dir:
        config = AstrBotConfig(
            config_path=str(Path(temp_dir) / "bubble_reply_config.json"),
            schema=schema,
        )
        assert config["basic_settings"]["split_scope"] == "LLM_ONLY"
        assert config["basic_settings"]["max_segments_to_disable"] == 0
        assert config["split_settings"]["strip_segment_whitespace"] is True
        assert set(config["quote_media_settings"]) == {
            "quote_mode",
            "image_strategy",
        }
        assert set(config["delay_settings"]) == {
            "delay_mode",
            "delay_seconds",
            "seconds_per_character",
            "minimum_delay_seconds",
            "maximum_delay_seconds",
            "random_jitter_seconds",
        }
        assert config["delay_settings"]["delay_mode"] == "固定间隔"
        assert config["delay_settings"]["random_jitter_seconds"] == 0
        assert config["llm_split_settings"]["allow_llm_text_changes"] is False
        assert "20–80" in config["llm_split_settings"]["llm_split_prompt"]

    result = MessageEventResult([Comp.Plain("a")])
    result.use_markdown_ = True
    result.set_result_content_type(ResultContentType.LLM_RESULT)
    derived = result.derive([Comp.Plain("b")])
    assert derived.use_markdown_ is True

    event = _Event(result)
    gateway = AstrBotGateway(object(), event)  # type: ignore[arg-type]
    reply = gateway.make_reply_token()
    assert reply is not None and reply.kind == "Reply"
    planned = PlannedSegment.from_components([gateway.to_token(Comp.Plain("x"))])
    planned_tail = PlannedSegment.from_components(
        [gateway.to_token(Comp.Plain("y"))]
    )
    gateway.replace_result_segments([planned, planned_tail])
    assert result.get_plain_text() == "x\ny"
    assert all(
        not isinstance(component, Comp.Plain) or component.text.strip()
        for component in result.chain
    )
    await gateway.send_active(planned)
    assert len(event.sent) == 1

    plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {"split_scope": "ALL"},
            "delay_settings": {"delay_seconds": 0},
        },
    )
    await plugin.initialize()

    non_stream_request = ProviderRequest(system_prompt="persona")
    non_stream_event = _Event(MessageEventResult([Comp.Plain("request")]))
    await plugin.on_llm_request(  # type: ignore[arg-type]
        non_stream_event,
        non_stream_request,
    )
    assert "bubble-reply-emoticon-protocol-v1" in non_stream_request.system_prompt

    stream_plugin = BubbleReplyPlugin(
        _Context(streaming_response=True),  # type: ignore[arg-type]
        {"basic_settings": {"split_scope": "ALL"}},
    )
    stream_request = ProviderRequest(system_prompt="persona")
    stream_event = _Event(MessageEventResult([Comp.Plain("request")]))
    await stream_plugin.on_llm_request(  # type: ignore[arg-type]
        stream_event,
        stream_request,
    )
    assert "bubble-reply-emoticon-protocol-v1" not in stream_request.system_prompt

    fallback_plugin = BubbleReplyPlugin(
        _Context(
            streaming_response=True,
            unsupported_strategy="turn_off",
        ),  # type: ignore[arg-type]
        {"basic_settings": {"split_scope": "ALL"}},
    )
    fallback_request = ProviderRequest(system_prompt="persona")
    fallback_event = _Event(MessageEventResult([Comp.Plain("request")]))
    fallback_event.platform_meta.support_streaming_message = False
    await fallback_plugin.on_llm_request(  # type: ignore[arg-type]
        fallback_event,
        fallback_request,
    )
    assert "bubble-reply-emoticon-protocol-v1" in fallback_request.system_prompt

    override_request = ProviderRequest(system_prompt="persona")
    override_event = _Event(MessageEventResult([Comp.Plain("request")]))
    override_event.set_extra("enable_streaming", True)
    await plugin.on_llm_request(  # type: ignore[arg-type]
        override_event,
        override_request,
    )
    assert "bubble-reply-emoticon-protocol-v1" not in override_request.system_prompt

    disable_override_request = ProviderRequest(system_prompt="persona")
    disable_override_event = _Event(MessageEventResult([Comp.Plain("request")]))
    disable_override_event.set_extra("enable_streaming", False)
    await stream_plugin.on_llm_request(  # type: ignore[arg-type]
        disable_override_event,
        disable_override_request,
    )
    assert (
        "bubble-reply-emoticon-protocol-v1"
        in disable_override_request.system_prompt
    )

    live_request = ProviderRequest(system_prompt="persona")
    live_event = _Event(MessageEventResult([Comp.Plain("request")]))
    live_event.set_extra("action_type", "live")
    await plugin.on_llm_request(live_event, live_request)  # type: ignore[arg-type]
    assert "bubble-reply-emoticon-protocol-v1" not in live_request.system_prompt

    flow_result = MessageEventResult([Comp.Plain("  a  \n   \n b \n c  ")])
    flow_event = _Event(flow_result)
    await plugin.on_decorating_result(flow_event)  # type: ignore[arg-type]
    assert [chain.get_plain_text() for chain in flow_event.sent] == ["a", "b"]
    assert flow_result.get_plain_text() == "c"

    mixed_result = MessageEventResult(
        [Comp.Plain("  a  "), Comp.At(qq="10001"), Comp.Plain("  b  ")]
    )
    mixed_event = _Event(mixed_result)
    await plugin.on_decorating_result(mixed_event)  # type: ignore[arg-type]
    mixed_plain = [
        component.text
        for component in mixed_result.chain
        if isinstance(component, Comp.Plain)
    ]
    assert mixed_plain == ["a  ", "  b"]

    unsafe_result = MessageEventResult(
        [
            Comp.Plain("a\n"),
            Comp.File(name="demo.txt", file="demo.txt"),
            Comp.Plain("\nb"),
        ]
    )
    unsafe_event = _Event(unsafe_result)
    await plugin.on_decorating_result(unsafe_event)  # type: ignore[arg-type]
    assert not unsafe_event.sent
    assert any(isinstance(component, Comp.File) for component in unsafe_result.chain)

    skipped_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {
                "split_scope": "ALL",
                "max_length_to_disable": 1,
            }
        },
    )
    skipped_result = MessageEventResult(
        [Comp.Plain("<bubble-reply-x>正文</bubble-reply-x>")]
    )
    skipped_event = _Event(skipped_result)
    await skipped_plugin.on_decorating_result(  # type: ignore[arg-type]
        skipped_event
    )
    assert skipped_result.get_plain_text() == "正文"

    # 最小合法 PNG（1x1）：回退渲染会校验产出文件头，假路径不再算成功。
    _PNG_1X1 = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c4944415478da63f8cfc0000003010100f70341430000000049454e44ae426082"
    )
    render_dir = Path(tempfile.mkdtemp())
    good_render_path = render_dir / "good.png"
    good_render_path.write_bytes(_PNG_1X1)
    corrupt_render_path = render_dir / "corrupt.jpg"
    corrupt_render_path.write_bytes(b'{"error": "endpoint exploded"}')

    async def fake_text_to_image(_text, return_url=True):
        _ = return_url
        return str(good_render_path)

    render_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {
                "split_scope": "ALL",
                "max_length_to_disable": 1,
                "render_fallback_to_image": True,
            }
        },
    )
    render_plugin.text_to_image = fake_text_to_image  # type: ignore[method-assign]
    render_result = MessageEventResult([Comp.Plain("正文")])
    render_event = _Event(render_result)
    await render_plugin.on_decorating_result(  # type: ignore[arg-type]
        render_event
    )
    assert len(render_result.chain) == 1
    assert isinstance(render_result.chain[0], Comp.Image)
    # 渲染产物含聊天正文：必须登记给核心随事件回收，否则会长期留在磁盘上。
    # 这里比对的是「链里的图片路径」，不写死成假路径——测试端装了 typst 时这条
    # 走的是真实本地渲染，路径会不一样。
    assert [
        Path(path).resolve() for path in render_event.tracked_temp_files
    ] == [Path(render_result.chain[0].path).resolve()], render_event.tracked_temp_files

    async def corrupt_text_to_image(_text, return_url=True):
        _ = return_url
        return str(corrupt_render_path)

    bad_output_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {
                "split_scope": "ALL",
                "max_length_to_disable": 1,
                "render_fallback_to_image": True,
            }
        },
    )
    bad_output_plugin.text_to_image = corrupt_text_to_image  # type: ignore[method-assign]
    bad_output_result = MessageEventResult([Comp.Plain("正文")])
    bad_output_event = _Event(bad_output_result)
    await bad_output_plugin.on_decorating_result(  # type: ignore[arg-type]
        bad_output_event
    )
    # t2i 端点返回错误响应体时不能把坏图挂出去，应保持原文发送。
    assert len(bad_output_result.chain) == 1
    assert isinstance(bad_output_result.chain[0], Comp.Plain)

    rendered_texts: list[str] = []

    async def recording_text_to_image(text, return_url=True):
        _ = return_url
        rendered_texts.append(text)
        return str(good_render_path)

    tag_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {
                "split_scope": "ALL",
                "max_length_to_disable": 1,
                "render_fallback_to_image": True,
            }
        },
    )
    tag_plugin.text_to_image = recording_text_to_image  # type: ignore[method-assign]
    tag_result = MessageEventResult(
        [Comp.Plain("<bubble-reply-emoticon>(๑•̀ㅂ•́)و</bubble-reply-emoticon>正文")]
    )
    tag_event = _Event(tag_result)
    await tag_plugin.on_decorating_result(tag_event)  # type: ignore[arg-type]
    # 清理内部标签会替换 Plain 组件：渲染必须用清理后的文本，否则标签原文进图。
    assert rendered_texts == ["(๑•̀ㅂ•́)و正文"], rendered_texts
    assert isinstance(tag_result.chain[0], Comp.Image)

    # 本地渲染就绪时必须优先走本地引擎，且不再调用 AstrBot 内置渲染。
    local_texts: list[str] = []
    builtin_texts: list[str] = []

    class _FakeLocalRenderer:
        async def render(self, text: str) -> str:
            local_texts.append(text)
            return str(good_render_path)

    local_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {
                "split_scope": "ALL",
                "max_length_to_disable": 1,
                "render_fallback_to_image": True,
            }
        },
    )
    local_plugin._local_renderer = _FakeLocalRenderer()  # type: ignore[assignment]

    async def counting_text_to_image(text, return_url=True):
        _ = return_url
        builtin_texts.append(text)
        return str(good_render_path)

    local_plugin.text_to_image = counting_text_to_image  # type: ignore[method-assign]
    local_result = MessageEventResult([Comp.Plain("正文")])
    local_event = _Event(local_result)
    await local_plugin.on_decorating_result(  # type: ignore[arg-type]
        local_event
    )
    assert local_texts == ["正文"], local_texts
    assert builtin_texts == [], builtin_texts
    assert isinstance(local_result.chain[0], Comp.Image)
    assert [
        Path(path).resolve() for path in local_event.tracked_temp_files
    ] == [Path(local_result.chain[0].path).resolve()], local_event.tracked_temp_files

    await plugin.terminate()
    await stream_plugin.terminate()
    await fallback_plugin.terminate()
    await skipped_plugin.terminate()
    await render_plugin.terminate()
    await bad_output_plugin.terminate()
    await tag_plugin.terminate()
    await local_plugin.terminate()

    smart_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {"split_scope": "ALL"},
            "quote_media_settings": {
                "quote_mode": "智能引用",
            },
            "delay_settings": {"delay_seconds": 0},
        },
    )
    await smart_plugin.initialize()
    first_event = _Event(MessageEventResult([Comp.Plain("a\nb")]))
    later_non_llm_event = _Event(MessageEventResult([Comp.Plain("旁路消息")]))
    observer_handler = next(
        handler
        for handler in star_handlers_registry._handlers
        if handler.event_type == EventType.AdapterMessageEvent
        and handler.handler_module_path == "bubble_reply.main"
    )
    assert all(event_filter.filter(first_event, {}) for event_filter in observer_handler.event_filters)
    await smart_plugin.observe_incoming_message(first_event)  # type: ignore[arg-type]
    await smart_plugin.observe_incoming_message(  # type: ignore[arg-type]
        later_non_llm_event
    )
    await smart_plugin.on_decorating_result(first_event)  # type: ignore[arg-type]
    assert isinstance(first_event.sent[0].chain[0], Comp.Reply)
    await smart_plugin.terminate()

    # 噪声分支（系统消息 / notice / 戳一戳）必须单独走一遍：只有 is_noise_event() 为真
    # 才进这条分支，而它要读事件上的 message_type、raw_message 和消息链——低频分支里
    # 读崩就是整条回复报错，且日常很少触发（chat_memory 曾在同类分支炸过 AttributeError）。
    noise_plugin = BubbleReplyPlugin(
        _Context(),  # type: ignore[arg-type]
        {
            "basic_settings": {"split_scope": "ALL"},
            "quote_media_settings": {"quote_mode": "智能引用"},
            "delay_settings": {"delay_seconds": 0},
        },
    )
    await noise_plugin.initialize()
    noise_mark_event = _Event(MessageEventResult([Comp.Plain("会被噪声打断吗")]))
    await noise_plugin.observe_incoming_message(noise_mark_event)  # type: ignore[arg-type]
    noise_event = _Event(MessageEventResult([]), message_type=MessageType.OTHER_MESSAGE)
    for _ in range(6):  # 噪声阈值是 5，超过才视作被打断
        await noise_plugin.observe_incoming_message(noise_event)  # type: ignore[arg-type]
    await noise_plugin.on_decorating_result(noise_mark_event)  # type: ignore[arg-type]
    assert isinstance(noise_mark_event.sent[0].chain[0], Comp.Reply)
    await noise_plugin.terminate()

    decorate_handlers = [
        handler
        for handler in star_handlers_registry._handlers
        if handler.event_type == EventType.OnDecoratingResultEvent
        and handler.handler_module_path == "bubble_reply.main"
    ]
    assert len(decorate_handlers) == 1
    assert decorate_handlers[0].extras_configs["priority"] == DECORATE_PRIORITY

    incoming_handlers = [
        handler
        for handler in star_handlers_registry._handlers
        if handler.event_type == EventType.AdapterMessageEvent
        and handler.handler_module_path == "bubble_reply.main"
    ]
    assert len(incoming_handlers) == 1


if __name__ == "__main__":
    asyncio.run(_run())
    print("TARGET_RUNTIME_PROBE_OK")
