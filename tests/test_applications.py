from __future__ import annotations as _annotations

from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx
import pytest
from asgi_lifespan import LifespanManager
from inline_snapshot import snapshot
from starlette.applications import Starlette

from fasta2a.applications import FastA2A
from fasta2a.broker import InMemoryBroker
from fasta2a.schema import Artifact, Message, Part, TaskIdParams, TaskSendParams, TaskState
from fasta2a.storage import InMemoryStorage
from fasta2a.worker import Worker

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def create_test_client(app: FastA2A):
    async with LifespanManager(app=app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url='http://testclient') as client:
            yield client


async def test_agent_card():
    app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
    async with create_test_client(app) as client:
        response = await client.get('/.well-known/agent-card.json')
        assert response.status_code == 200
        assert response.json() == snapshot(
            {
                'name': 'My Agent',
                'description': 'An AI agent exposed as an A2A agent.',
                'version': '1.0.0',
                'supportedInterfaces': [
                    {
                        'protocolBinding': 'JSONRPC',
                        'url': 'http://localhost:8000',
                        'protocolVersion': '1.0',
                    },
                ],
                'skills': [],
                'defaultInputModes': ['application/json'],
                'defaultOutputModes': ['application/json'],
                'capabilities': {
                    'streaming': True,
                    'pushNotifications': False,
                },
            }
        )


class TestDocsEndpoint:
    async def test_docs_endpoint_default(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            response = await client.get('/docs')
            assert response.status_code == 200
            assert '__FASTA2A_API_ROOT__' not in response.text
            assert 'const apiRoot = "";' in response.text

    async def test_docs_endpoint_custom_url(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), docs_url='/custom-docs')
        async with create_test_client(app) as client:
            response = await client.get('/custom-docs')
            assert response.status_code == 200

    async def test_docs_endpoint_mounted_app_uses_root_path(self):
        a2a_app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())

        @asynccontextmanager
        async def lifespan(_app: Starlette):
            async with a2a_app.router.lifespan_context(a2a_app):
                yield

        app = Starlette(lifespan=lifespan)
        app.mount('/agent', a2a_app)

        async with LifespanManager(app=app) as manager:
            transport = httpx.ASGITransport(app=manager.app)
            async with httpx.AsyncClient(transport=transport, base_url='http://testclient') as client:
                response = await client.get('/agent/docs')
                assert response.status_code == 200
                assert '__FASTA2A_API_ROOT__' not in response.text
                assert 'const apiRoot = "/agent";' in response.text
                assert 'href="/agent/.well-known/agent-card.json"' in response.text

                response = await client.get('/agent/.well-known/agent-card.json')
                assert response.status_code == 200

    async def test_docs_endpoint_disabled(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), docs_url=None)
        async with create_test_client(app) as client:
            response = await client.get('/docs')
            assert response.status_code == 404

    async def test_docs_endpoint_invalid_url(self):
        with pytest.raises(AssertionError, match='must start with'):
            _ = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), docs_url='http://invalid-url.local')


class TestJsonRpcErrors:
    async def test_invalid_json_returns_parse_error(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            response = await client.post('/', content=b'{not-valid-json', headers={'Content-Type': 'application/json'})
        assert response.status_code == 200
        assert response.json() == {
            'jsonrpc': '2.0',
            'id': None,
            'error': {'code': -32700, 'message': 'Invalid JSON payload'},
        }

    @pytest.mark.parametrize(
        ('payload', 'expected_id'),
        [
            (['not', 'an', 'object'], None),
            ({'id': 1, 'method': 'tasks/get', 'params': {'id': 't-1'}}, 1),
            ({'jsonrpc': '2.0', 'method': 'tasks/get', 'params': {'id': 't-1'}}, None),
            ({'jsonrpc': '2.0', 'id': True, 'method': 'tasks/get', 'params': {'id': 't-1'}}, None),
            ({'jsonrpc': '2.0', 'id': 'req-1', 'method': 123}, 'req-1'),
        ],
    )
    async def test_malformed_envelope_returns_invalid_request(self, payload: object, expected_id: int | str | None):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            response = await client.post('/', json=payload)
        assert response.status_code == 200
        assert response.json() == {
            'jsonrpc': '2.0',
            'id': expected_id,
            'error': {'code': -32600, 'message': 'Request payload validation error'},
        }

    async def test_unknown_method_returns_method_not_found(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            response = await client.post('/', json={'jsonrpc': '2.0', 'id': 'req-2', 'method': 'unknown/method'})
        assert response.status_code == 200
        assert response.json() == {
            'jsonrpc': '2.0',
            'id': 'req-2',
            'error': {'code': -32601, 'message': 'Method not found'},
        }

    @pytest.mark.parametrize(
        'payload',
        [
            {'jsonrpc': '2.0', 'id': 7, 'method': 'tasks/get', 'params': {}},
            {'jsonrpc': '2.0', 'id': 7, 'method': 'SendMessage', 'params': {}},
            {'jsonrpc': '2.0', 'id': 7, 'method': 'SendMessage', 'params': 42},
            {'jsonrpc': '2.0', 'id': 7, 'method': 'SendMessage', 'params': ['not-an-object']},
            {
                'jsonrpc': '2.0',
                'id': 7,
                'method': 'SendMessage',
                'params': {
                    'message': {'messageId': 'm', 'role': 'ROLE_USER', 'parts': [{'text': 'hi'}]},
                    'configuration': None,
                },
            },
            {
                'jsonrpc': '2.0',
                'id': 7,
                'method': 'SendMessage',
                'params': {
                    'message': {'messageId': 'm', 'role': 'ROLE_USER', 'parts': [{'text': 'hi'}]},
                    'configuration': 'not-an-object',
                },
            },
            *[
                {
                    'jsonrpc': '2.0',
                    'id': 7,
                    'method': 'SendMessage',
                    'params': {
                        'message': {'messageId': 'm', 'role': 'ROLE_USER', 'parts': [{'text': 'hi'}]},
                        'configuration': {'returnImmediately': bad_value},
                    },
                }
                for bad_value in ('true', 'false', 1, 0, None, ['not-a-bool'])
            ],
        ],
    )
    async def test_invalid_method_params_returns_invalid_params(self, payload: dict[str, object]):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            response = await client.post('/', json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body['jsonrpc'] == '2.0'
        assert body['id'] == 7
        assert body['error']['code'] == -32602
        assert body['error']['message'] == 'Invalid parameters'
        assert isinstance(body['error']['data'], list)
        assert len(body['error']['data']) >= 1


class TestGetTaskHistoryLength:
    async def test_history_length_limits_the_answer_not_the_stored_task(self):
        storage = InMemoryStorage()
        app = FastA2A(storage=storage, broker=InMemoryBroker())
        async with create_test_client(app) as client:
            task = await storage.submit_task('ctx', Message(role='user', parts=[Part(text='hi')], message_id='m1'))
            await storage.update_task(
                task['id'],
                'completed',
                new_messages=[Message(role='agent', parts=[Part(text='hello')], message_id='m2')],
            )

            async def history(params: dict[str, object]) -> list[str]:
                response = await client.post(
                    '/', json={'jsonrpc': '2.0', 'id': 1, 'method': 'tasks/get', 'params': {'id': task['id'], **params}}
                )
                return [message['messageId'] for message in response.json()['result'].get('history', [])]

            assert await history({'historyLength': 1}) == ['m2']
            assert await history({}) == ['m1', 'm2']
            # Zero asks for no messages (A2A `GetTaskRequest.history_length`).
            assert await history({'historyLength': 0}) == []
            assert await history({}) == ['m1', 'm2']


class _DelayedWorker(Worker[Any]):
    def __init__(
        self,
        *,
        broker: InMemoryBroker,
        storage: InMemoryStorage[Any],
        final_state: TaskState = 'completed',
        gate: anyio.Event | None = None,
        fail: bool = False,
    ) -> None:
        super().__init__(broker=broker, storage=storage)
        self.final_state: TaskState = final_state
        self.gate = gate
        self.fail = fail

    async def run_task(self, params: TaskSendParams) -> None:
        await self.storage.update_task(params['id'], state='working')
        await self.publish_status(params['id'], params['context_id'], 'working')
        if self.gate is not None:
            await self.gate.wait()
        else:
            await anyio.sleep(0.05)
        if self.fail:
            raise RuntimeError('worker failure')
        artifacts = (
            [Artifact(artifact_id='a-1', parts=[Part(text='done')])] if self.final_state == 'completed' else None
        )
        messages = (
            [Message(role='agent', parts=[Part(text='reply')], message_id='m-agent')]
            if self.final_state == 'completed'
            else None
        )
        await self.storage.update_task(
            params['id'],
            state=self.final_state,
            new_artifacts=artifacts,
            new_messages=messages,
        )

    async def cancel_task(self, params: TaskIdParams) -> None:
        await self.storage.update_task(params['id'], state='canceled')

    def build_message_history(self, history: list[Message]) -> list[Any]:
        return []

    def build_artifacts(self, result: Any) -> list[Artifact]:
        return []


@asynccontextmanager
async def create_worker_client(worker_kwargs: dict[str, Any] | None = None):
    storage: InMemoryStorage[Any] = InMemoryStorage()
    broker = InMemoryBroker()
    worker = _DelayedWorker(broker=broker, storage=storage, **(worker_kwargs or {}))

    @asynccontextmanager
    async def lifespan(app: FastA2A):
        async with app.task_manager, worker.run():
            yield

    app = FastA2A(storage=storage, broker=broker, lifespan=lifespan)
    async with create_test_client(app) as client:
        yield client, storage


def _send_payload(configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {
        'message': {'role': 'user', 'parts': [{'text': 'hello'}], 'messageId': 'm-user'},
    }
    if configuration is not None:
        params['configuration'] = configuration
    return {'jsonrpc': '2.0', 'id': 1, 'method': 'message/send', 'params': params}


class TestSendMessageBlocking:
    async def test_blocking_waits_for_completed_task_and_returns_artifacts(self):
        async with create_worker_client() as (client, _):
            response = await client.post('/', json=_send_payload({'blocking': True}))
        task = response.json()['result']['task']
        assert task['status']['state'] == 'completed'
        assert task['artifacts'] == [{'artifactId': 'a-1', 'parts': [{'text': 'done'}]}]
        assert [m['messageId'] for m in task['history']] == ['m-user', 'm-agent']

    @pytest.mark.parametrize('configuration', [None, {'blocking': False}])
    async def test_non_blocking_returns_before_task_finishes(self, configuration: dict[str, Any] | None):
        gate = anyio.Event()
        async with create_worker_client({'gate': gate}) as (client, _):
            response = await client.post('/', json=_send_payload(configuration))
            task = response.json()['result']['task']
            assert task['status']['state'] in ('submitted', 'working')
            assert 'artifacts' not in task
            gate.set()

    @pytest.mark.parametrize('ending_state', ['canceled', 'rejected', 'input-required', 'auth-required'])
    async def test_blocking_returns_on_terminal_or_interrupted_state(self, ending_state: TaskState):
        async with create_worker_client({'final_state': ending_state}) as (client, _):
            response = await client.post('/', json=_send_payload({'blocking': True}))
        task = response.json()['result']['task']
        assert task['status']['state'] == ending_state

    async def test_blocking_returns_failed_task_when_worker_raises(self):
        async with create_worker_client({'fail': True}) as (client, _):
            response = await client.post('/', json=_send_payload({'blocking': True}))
        task = response.json()['result']['task']
        assert task['status']['state'] == 'failed'

    async def test_blocking_honors_history_length_without_truncating_storage(self):
        async with create_worker_client() as (client, storage):
            response = await client.post('/', json=_send_payload({'blocking': True, 'historyLength': 1}))
            task = response.json()['result']['task']
            assert task['status']['state'] == 'completed'
            assert [m['messageId'] for m in task['history']] == ['m-agent']
            stored = await storage.load_task(task['id'])
            assert stored is not None
            assert [m['message_id'] for m in stored.get('history', [])] == ['m-user', 'm-agent']

            zero_response = await client.post('/', json=_send_payload({'blocking': True, 'historyLength': 0}))
            zero_task = zero_response.json()['result']['task']
            assert zero_task['status']['state'] == 'completed'
            assert zero_task['history'] == []
            zero_stored = await storage.load_task(zero_task['id'])
            assert zero_stored is not None
            assert [m['message_id'] for m in zero_stored.get('history', [])] == ['m-user', 'm-agent']


async def test_cancel_unknown_task_returns_task_not_found_without_queueing_cancel():
    cancelled: list[str] = []

    class RecordingBroker(InMemoryBroker):
        async def cancel_task(self, params: TaskIdParams) -> None:
            cancelled.append(params['id'])

    app = FastA2A(storage=InMemoryStorage(), broker=RecordingBroker())
    async with create_test_client(app) as client:
        response = await client.post(
            '/', json={'jsonrpc': '2.0', 'id': 1, 'method': 'tasks/cancel', 'params': {'id': 'missing'}}
        )
    assert response.status_code == 200
    assert response.json() == {
        'jsonrpc': '2.0',
        'id': 1,
        'error': {'code': -32001, 'message': 'Task not found'},
    }
    assert cancelled == []
