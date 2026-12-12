from __future__ import annotations as _annotations

from contextlib import asynccontextmanager

import httpx
import pytest
from asgi_lifespan import LifespanManager
from inline_snapshot import snapshot
from starlette.applications import Starlette

from fasta2a.applications import FastA2A
from fasta2a.broker import InMemoryBroker
from fasta2a.schema import Message, Part
from fasta2a.storage import InMemoryStorage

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
