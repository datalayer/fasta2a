"""The pydantic-ai bridge streams: the answer arrives as artifact chunks, and the stream ends."""

from __future__ import annotations as _annotations

import sys
import uuid
from collections.abc import AsyncIterator

import anyio
import httpx
import pytest
from asgi_lifespan import LifespanManager

try:
    import pydantic_ai  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ModuleNotFoundError as e:
    # Skip only when pydantic-ai itself is absent (Python 3.9, where the extra
    # does not install); a module missing *under* it is a broken environment.
    if e.name == 'pydantic_ai':
        pytest.skip('pydantic-ai-slim required (Python 3.10+)', allow_module_level=True)
    raise

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from fasta2a.client import A2AClient
from fasta2a.pydantic_ai import agent_to_a2a
from fasta2a.schema import Message, Part, StreamResponse
from fasta2a.storage import InMemoryStorage

pytestmark = [
    pytest.mark.skipif(sys.version_info < (3, 10), reason='pydantic-ai-slim requires 3.10+'),
    pytest.mark.anyio,
]


async def test_stream_message_streams_the_answer_and_ends():
    app = agent_to_a2a(Agent(TestModel(custom_output_text='hello streaming world')))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = A2AClient(http_client=http_client)
            message = Message(role='user', parts=[Part(text='hi')], message_id=str(uuid.uuid4()))
            events: list[StreamResponse] = [
                response['result'] async for response in client.stream_message(message) if 'result' in response
            ]

    # The stream ended on its own: the task first, the final state last.
    assert 'task' in events[0]
    assert events[0]['task']['status']['state'] == 'submitted'
    states = [event['status_update']['status']['state'] for event in events if 'status_update' in event]
    assert states == ['working', 'completed']
    assert 'status_update' in events[-1]

    # The answer streamed as chunks of one artifact, then came whole as the last chunk of it.
    chunks = [event['artifact_update'] for event in events if 'artifact_update' in event]
    streamed = [chunk for chunk in chunks if chunk.get('append')]
    assert streamed, 'the answer was not streamed'
    assert all(chunk.get('last_chunk') is False for chunk in streamed)
    assert ''.join(part.get('text', '') for chunk in streamed for part in chunk['artifact']['parts']) == (
        'hello streaming world'
    )
    final = chunks[-1]
    assert final.get('append') is False
    assert final.get('last_chunk') is True
    assert [part.get('text') for part in final['artifact']['parts']] == ['hello streaming world']
    assert {chunk['artifact']['artifact_id'] for chunk in chunks} == {final['artifact']['artifact_id']}


def _plain_answer(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content='plain answer')])


async def test_a_model_that_cannot_stream_still_answers_and_the_stream_ends():
    # A FunctionModel without a `stream_function` refuses streamed requests.
    app = agent_to_a2a(Agent(FunctionModel(_plain_answer)))
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = A2AClient(http_client=http_client)
            message = Message(role='user', parts=[Part(text='hi')], message_id=str(uuid.uuid4()))
            with anyio.fail_after(10):
                events: list[StreamResponse] = [
                    response['result'] async for response in client.stream_message(message) if 'result' in response
                ]

    states = [event['status_update']['status']['state'] for event in events if 'status_update' in event]
    assert states == ['working', 'completed']
    chunks = [event['artifact_update'] for event in events if 'artifact_update' in event]
    assert [chunk.get('append') for chunk in chunks] == [False]
    assert [part.get('text') for part in chunks[0]['artifact']['parts']] == ['plain answer']


async def test_stream_message_propagates_system_prompt_across_turns():
    """The streaming path sends the agent's system_prompt once and does not repeat it on later turns."""
    received: list[list[ModelMessage]] = []

    async def stream_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        received.append(messages.copy())
        yield 'hello '
        yield 'Bob'

    storage: InMemoryStorage[list[ModelMessage]] = InMemoryStorage()
    app = agent_to_a2a(
        Agent(FunctionModel(stream_function=stream_answer), system_prompt='Your name is Bob.'),
        storage=storage,
    )

    async with LifespanManager(app):
        transport = httpx.ASGITransport(app)
        async with httpx.AsyncClient(transport=transport) as http_client:
            client = A2AClient(http_client=http_client)

            msg1 = Message(role='user', parts=[Part(text='hi')], message_id=str(uuid.uuid4()))
            events1: list[StreamResponse] = [
                response['result'] async for response in client.stream_message(msg1) if 'result' in response
            ]
            assert 'task' in events1[0]
            context_id = events1[0]['task']['context_id']

            msg2 = Message(
                role='user',
                parts=[Part(text='hi again')],
                context_id=context_id,
                message_id=str(uuid.uuid4()),
            )
            events2: list[StreamResponse] = [
                response['result'] async for response in client.stream_message(msg2) if 'result' in response
            ]
            assert [e['status_update']['status']['state'] for e in events2 if 'status_update' in e] == [
                'working',
                'completed',
            ]

    def system_prompts(messages: list[ModelMessage]) -> list[str]:
        return [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart)
        ]

    assert len(received) == 2
    assert system_prompts(received[0]) == ['Your name is Bob.']
    assert len(received[1]) == 3
    assert system_prompts(received[1]) == ['Your name is Bob.']
    assert system_prompts(storage.contexts[context_id]) == ['Your name is Bob.']
