# mirim

A minimal, single-file agentic framework over [litellm](https://docs.litellm.ai/).
Functional API, no hidden state — every call is fully specified.

## Install

```bash
uv add litellm
# then drop mirim.py into your project
```

## Basic

```python
from mirim import run

r = run('openai/gpt-4o-mini', 'what is the capital of france?')
print(r.text)
print(r.raw.usage)  # full litellm response on .raw
```

## System prompt

```python
r = run(
    'openai/gpt-4o-mini',
    'who are you?',
    system='you are a pirate. respond in one short sentence.',
)
```

## Multi-turn (caller threads state)

```python
r1 = run('openai/gpt-4o-mini', 'my name is renan')
r2 = run('openai/gpt-4o-mini', 'what is my name?', messages=r1.messages)
```

## Tools

Pass plain Python functions. Type hints + docstring become the schema.

```python
def add(a: int, b: int) -> int:
    """add two integers"""
    return a + b

r = run('openai/gpt-4o-mini', 'what is 17 + 25?', tools=[add])
```

## Streaming

`stream` / `astream` yield typed event objects.

```python
from mirim import stream, TextEvent, ToolCallEvent, ToolResultEvent, DoneEvent

for ev in stream('openai/gpt-4o-mini', 'count from 1 to 5', tools=[add]):
    if isinstance(ev, TextEvent):
        print(ev.delta, end='', flush=True)
    elif isinstance(ev, ToolCallEvent):
        print(f'\n[tool] {ev.name}({ev.args})')
    elif isinstance(ev, ToolResultEvent):
        print(f'[result] {ev.content}')
    elif isinstance(ev, DoneEvent):
        print('\nfinal:', ev.result.text)
```

## Async

`arun` and `astream` mirror their sync counterparts.

```python
import asyncio
from mirim import arun, astream, TextEvent, DoneEvent

async def main():
    r = await arun('openai/gpt-4o-mini', 'hi')
    print(r.text)

    async for ev in astream('openai/gpt-4o-mini', 'tell me a joke'):
        if isinstance(ev, TextEvent):
            print(ev.delta, end='', flush=True)
        elif isinstance(ev, DoneEvent):
            print()

asyncio.run(main())
```

## API

```
run(model, user=None, *, messages=None, system=None, tools=None,
    base_url=None, api_key=None, thinking=None) -> Result
arun(...)    # async version
stream(...)  -> Iterator[Event]
astream(...) -> AsyncIterator[Event]
```

`Result(text, messages, raw)` — `raw` is the underlying litellm response.

`Event = TextEvent | ToolCallEvent | ToolResultEvent | DoneEvent`
