"""A2A v1 gRPC, exercised through the SDK's generated client."""

from __future__ import annotations as _annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.util import find_spec
from typing import Any

import anyio
import httpx
import pytest
from asgi_lifespan import LifespanManager

# Skip absent extras, not broken imports inside an installed dependency.
if find_spec('grpc') is None or find_spec('a2a') is None:
    pytest.skip('fasta2a[grpc] required (Python 3.10+)', allow_module_level=True)

import grpc
import grpc.aio
from a2a.types import a2a_pb2 as pb, a2a_pb2_grpc
from a2a.utils.grpc_status import status_from_call
from google.protobuf.json_format import ParseDict
from google.protobuf.message import Message
from google.rpc import error_details_pb2

from fasta2a import AgentExtension, FastA2A, activated_extensions
from fasta2a.broker import InMemoryBroker
from fasta2a.grpc import GrpcServer
from fasta2a.schema import Artifact, TaskIdParams, TaskSendParams
from fasta2a.storage import InMemoryStorage

from .test_applications import create_test_client
from .test_streaming import SilentWorker

pytestmark = pytest.mark.anyio


class RecordingWorker(SilentWorker):
    params: TaskSendParams
    complete = True

    async def run_task(self, params: TaskSendParams) -> None:
        self.params = params
        if not self.complete:
            return  # Leave the task open for SubscribeToTask and CancelTask.
        await self.publish_status(params['id'], params['context_id'], 'working')
        artifact = Artifact(artifact_id='echo', parts=params['message']['parts'])
        await self.publish_artifact(params['id'], params['context_id'], artifact, append=True)
        await self.storage.update_task(params['id'], state='completed', new_artifacts=[artifact])

    async def cancel_task(self, params: TaskIdParams) -> None:
        await self.storage.update_task(params['id'], state='canceled')


@asynccontextmanager
async def create_grpc_client(*extensions: AgentExtension):
    storage: InMemoryStorage[Any] = InMemoryStorage()
    broker = InMemoryBroker()
    worker = RecordingWorker(broker, storage)
    listener = GrpcServer('127.0.0.1:0')

    @asynccontextmanager
    async def lifespan(app: FastA2A) -> AsyncGenerator[None]:
        async with app.task_manager, worker.run():
            yield

    app = FastA2A(storage=storage, broker=broker, lifespan=lifespan, grpc_server=listener, extensions=list(extensions))
    async with create_test_client(app) as client, grpc.aio.insecure_channel(listener.url) as channel:
        stub: Any = a2a_pb2_grpc.A2AServiceStub(channel)
        with anyio.fail_after(5):
            yield stub, worker, client


def message() -> pb.SendMessageRequest:
    return pb.SendMessageRequest(
        message=pb.Message(message_id='m1', context_id='ctx', role=pb.ROLE_USER, parts=[pb.Part(text='hello')])
    )


async def test_lifespan_preserves_state_and_advertises_the_bound_port():
    listener = GrpcServer('127.0.0.1:0')

    @asynccontextmanager
    async def lifespan(app: FastA2A) -> AsyncGenerator[dict[str, str]]:
        async with app.task_manager:
            yield {'agent': 'example'}
            assert listener.url == listener.address  # gRPC stopped before the task manager

    app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), lifespan=lifespan, grpc_server=listener)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=app.url) as client:
        for _ in range(2):  # A new lifespan can bind a different port.
            async with app.router.lifespan_context(app) as state:
                assert state == {'agent': 'example'}
                assert listener.url != listener.address
                card = (await client.get('/.well-known/agent-card.json')).json()
                assert card['supportedInterfaces'] == [
                    {'protocolBinding': 'JSONRPC', 'protocolVersion': '1.0', 'url': app.url},
                    {'protocolBinding': 'GRPC', 'protocolVersion': '1.0', 'url': listener.url},
                ]
    assert not app.task_manager.is_running


async def test_send_waits_for_completion_and_jsonrpc_can_read_the_task():
    async with create_grpc_client() as (stub, _, client):
        task = (await stub.SendMessage(message())).task
        assert task.status.state == pb.TASK_STATE_COMPLETED
        assert task.status.HasField('timestamp')
        assert task.context_id == 'ctx'
        assert task.history[0].role == pb.ROLE_USER
        assert not (await stub.GetTask(pb.GetTaskRequest(id=task.id, history_length=0))).history
        response = await client.post(
            '/', json={'method': 'GetTask', 'id': 1, 'jsonrpc': '2.0', 'params': {'id': task.id}}
        )
    assert response.json()['result']['history'][0]['messageId'] == 'm1'


async def test_binary_and_structured_parts_round_trip():
    request = message()
    request.message.parts.append(pb.Part(raw=b'\x00\xff', filename='test.bin', media_type='application/octet-stream'))
    data = {'state': 'working', 'role': 'ROLE_AGENT'}
    request.message.parts.append(ParseDict({'data': data}, pb.Part()))
    async with create_grpc_client() as (stub, worker, _):
        task = (await stub.SendMessage(request)).task
    assert task.artifacts[0].parts == request.message.parts
    assert worker.params['message']['parts'][1].get('raw') == 'AP8='
    assert worker.params['message']['parts'][2].get('data') == data


@pytest.mark.skipif(find_spec('pydantic_ai') is None, reason='pydantic-ai-slim required')
async def test_pydantic_ai_worker_lifespan():
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    from fasta2a.pydantic_ai import agent_to_a2a

    listener = GrpcServer('127.0.0.1:0')
    app = agent_to_a2a(Agent(TestModel(custom_output_text='hi')), grpc_server=listener)
    async with LifespanManager(app), grpc.aio.insecure_channel(listener.url) as channel:
        stub: Any = a2a_pb2_grpc.A2AServiceStub(channel)
        response = await stub.SendMessage(message(), timeout=5)
    assert response.task.artifacts[0].parts[0].text == 'hi'


async def test_stream_yields_the_task_updates_and_artifact_then_ends():
    request = message()
    request.configuration.history_length = 0
    request.configuration.accepted_output_modes.append('text/plain')
    async with create_grpc_client() as (stub, worker, _):
        initial, working, artifact, final = [event async for event in stub.SendStreamingMessage(request)]
        stored = await stub.GetTask(pb.GetTaskRequest(id=initial.task.id))
    assert worker.params.get('accepted_output_modes') == ['text/plain']
    assert not initial.task.history
    assert stored.history[0].message_id == 'm1'
    assert working.status_update.status.state == pb.TASK_STATE_WORKING
    assert artifact.artifact_update.artifact.parts[0].text == 'hello'
    assert artifact.artifact_update.append and artifact.artifact_update.last_chunk
    assert final.status_update.status.state == pb.TASK_STATE_COMPLETED


async def test_subscribe_and_cancel_a_nonblocking_task():
    request = message()
    request.configuration.return_immediately = True
    request.configuration.history_length = 0
    async with create_grpc_client() as (stub, worker, _):
        worker.complete = False
        task = (await stub.SendMessage(request)).task
        assert task.status.state == pb.TASK_STATE_SUBMITTED
        assert not task.history

        subscription = pb.SubscribeToTaskRequest(id=task.id)
        stream = stub.SubscribeToTask(subscription)
        snapshot = (await stream.read()).task
        assert snapshot.id == task.id
        assert snapshot.history[0].message_id == 'm1'
        canceled = await stub.CancelTask(pb.CancelTaskRequest(id=task.id))
        assert canceled.id == task.id
        assert (await stream.read()).status_update.status.state == pb.TASK_STATE_CANCELED
        assert await stream.code() == grpc.StatusCode.OK
        assert await stub.SubscribeToTask(subscription).code() == grpc.StatusCode.FAILED_PRECONDITION


async def test_extensions_are_negotiated_in_metadata():
    uri = 'urn:example:trace'
    async with create_grpc_client(AgentExtension(uri=uri, required=True)) as (stub, worker, _):
        assert await stub.SendMessage(message()).code() == grpc.StatusCode.FAILED_PRECONDITION
        request = message()
        request.metadata.update({'role': 'ROLE_AGENT'})
        call = stub.SendMessage(request, metadata=(('a2a-extensions', f'unknown, {uri}'),))
        await call
        assert (await call.initial_metadata())['a2a-extensions'] == uri
    assert activated_extensions(worker.params) == [uri]
    assert worker.params.get('metadata', {}).get('role') == 'ROLE_AGENT'


@pytest.mark.parametrize(
    'method, params, code',
    [
        ('SendMessage', pb.SendMessageRequest(), grpc.StatusCode.INVALID_ARGUMENT),
        ('GetTask', pb.GetTaskRequest(), grpc.StatusCode.INVALID_ARGUMENT),
        ('CancelTask', pb.CancelTaskRequest(id='missing'), grpc.StatusCode.NOT_FOUND),
        ('SubscribeToTask', pb.SubscribeToTaskRequest(id='missing'), grpc.StatusCode.NOT_FOUND),
        ('ListTasks', pb.ListTasksRequest(status=pb.TASK_STATE_WORKING), grpc.StatusCode.FAILED_PRECONDITION),
        ('CreateTaskPushNotificationConfig', pb.TaskPushNotificationConfig(), grpc.StatusCode.FAILED_PRECONDITION),
    ],
)
async def test_rpc_errors(method: str, params: Message, code: grpc.StatusCode):
    async with create_grpc_client() as (stub, _, _):
        assert await getattr(stub, method)(params).code() == code


async def test_missing_task_reports_the_a2a_error_reason():
    async with create_grpc_client() as (stub, _, _):
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await stub.GetTask(pb.GetTaskRequest(id='missing'))
    assert error.value.code() == grpc.StatusCode.NOT_FOUND
    status = status_from_call(error.value)
    assert status is not None
    info = error_details_pb2.ErrorInfo()
    assert status.details[0].Unpack(info)  # pyright: ignore[reportUnknownMemberType]
    assert info.reason == 'TASK_NOT_FOUND'
