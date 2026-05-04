import inspect
import json
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Iterator

import litellm


@dataclass
class Result:
    text: str
    messages: list[dict]
    raw: object = None


@dataclass
class TextEvent:
    delta: str
    raw: object = None


@dataclass
class ToolCallEvent:
    id: str
    name: str
    args: dict
    raw: object = None


@dataclass
class ToolResultEvent:
    tool_call_id: str
    content: str


@dataclass
class DoneEvent:
    result: Result


Event = TextEvent | ToolCallEvent | ToolResultEvent | DoneEvent


_TYPES = {str: 'string', int: 'integer', float: 'number', bool: 'boolean'}


def _to_schema(fn: Callable) -> dict:
    sig = inspect.signature(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        props[name] = {'type': _TYPES.get(p.annotation, 'string')}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {
        'type': 'function',
        'function': {
            'name': fn.__name__,
            'description': (fn.__doc__ or '').strip(),
            'parameters': {'type': 'object', 'properties': props, 'required': required},
        },
    }


def _build_messages(user, messages, system):
    out = []
    if system:
        out.append({'role': 'system', 'content': system})
    if messages:
        out.extend(messages)
    if user:
        out.append({'role': 'user', 'content': user})
    return out


def _kwargs(model, msgs, tools, base_url, api_key, thinking, **extra):
    k = {'model': model, 'messages': msgs, **extra}
    if tools:
        k['tools'] = [_to_schema(t) for t in tools]
    if base_url:
        k['base_url'] = base_url
    if api_key:
        k['api_key'] = api_key
    if thinking:
        k['reasoning_effort'] = thinking
    return k


def _exec_tool_calls(tool_calls, tool_map):
    out = []
    for tc in tool_calls:
        result = str(tool_map[tc.function.name](**json.loads(tc.function.arguments)))
        out.append({'role': 'tool', 'tool_call_id': tc.id, 'content': result})
    return out


def run(
    model: str,
    user: str | None = None,
    *,
    messages: list[dict] | None = None,
    system: str | None = None,
    tools: list[Callable] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    thinking: str | None = None,
) -> Result:
    msgs = _build_messages(user, messages, system)
    tool_map = {t.__name__: t for t in tools or []}
    while True:
        resp = litellm.completion(**_kwargs(model, msgs, tools, base_url, api_key, thinking))
        msg = resp.choices[0].message
        msgs.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return Result(text=msg.content or '', messages=msgs, raw=resp)
        msgs.extend(_exec_tool_calls(msg.tool_calls, tool_map))


async def arun(
    model: str,
    user: str | None = None,
    *,
    messages: list[dict] | None = None,
    system: str | None = None,
    tools: list[Callable] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    thinking: str | None = None,
) -> Result:
    msgs = _build_messages(user, messages, system)
    tool_map = {t.__name__: t for t in tools or []}
    while True:
        resp = await litellm.acompletion(**_kwargs(model, msgs, tools, base_url, api_key, thinking))
        msg = resp.choices[0].message
        msgs.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return Result(text=msg.content or '', messages=msgs, raw=resp)
        msgs.extend(_exec_tool_calls(msg.tool_calls, tool_map))


def stream(
    model: str,
    user: str | None = None,
    *,
    messages: list[dict] | None = None,
    system: str | None = None,
    tools: list[Callable] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    thinking: str | None = None,
) -> Iterator[Event]:
    msgs = _build_messages(user, messages, system)
    tool_map = {t.__name__: t for t in tools or []}
    while True:
        chunks = []
        for chunk in litellm.completion(
            **_kwargs(model, msgs, tools, base_url, api_key, thinking, stream=True)
        ):
            chunks.append(chunk)
            delta = chunk.choices[0].delta.content or ''
            if delta:
                yield TextEvent(delta=delta, raw=chunk)
        resp = litellm.stream_chunk_builder(chunks, messages=msgs)
        msg = resp.choices[0].message
        msgs.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            yield DoneEvent(result=Result(text=msg.content or '', messages=msgs, raw=resp))
            return
        for tc in msg.tool_calls:
            yield ToolCallEvent(
                id=tc.id,
                name=tc.function.name,
                args=json.loads(tc.function.arguments),
                raw=tc,
            )
        results = _exec_tool_calls(msg.tool_calls, tool_map)
        msgs.extend(results)
        for r in results:
            yield ToolResultEvent(tool_call_id=r['tool_call_id'], content=r['content'])


async def astream(
    model: str,
    user: str | None = None,
    *,
    messages: list[dict] | None = None,
    system: str | None = None,
    tools: list[Callable] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    thinking: str | None = None,
) -> AsyncIterator[Event]:
    msgs = _build_messages(user, messages, system)
    tool_map = {t.__name__: t for t in tools or []}
    while True:
        chunks = []
        async for chunk in await litellm.acompletion(
            **_kwargs(model, msgs, tools, base_url, api_key, thinking, stream=True)
        ):
            chunks.append(chunk)
            delta = chunk.choices[0].delta.content or ''
            if delta:
                yield TextEvent(delta=delta, raw=chunk)
        resp = litellm.stream_chunk_builder(chunks, messages=msgs)
        msg = resp.choices[0].message
        msgs.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            yield DoneEvent(result=Result(text=msg.content or '', messages=msgs, raw=resp))
            return
        for tc in msg.tool_calls:
            yield ToolCallEvent(
                id=tc.id,
                name=tc.function.name,
                args=json.loads(tc.function.arguments),
                raw=tc,
            )
        results = _exec_tool_calls(msg.tool_calls, tool_map)
        msgs.extend(results)
        for r in results:
            yield ToolResultEvent(tool_call_id=r['tool_call_id'], content=r['content'])
