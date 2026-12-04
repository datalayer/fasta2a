from __future__ import annotations as _annotations

import logging
import uuid
from typing import Any

import pytest

from fasta2a.broker import InMemoryBroker
from fasta2a.schema import Artifact, Message, Part, StreamResponse, TaskIdParams, TaskSendParams
from fasta2a.storage import InMemoryStorage
from fasta2a.worker import Worker

pytestmark = pytest.mark.anyio


class _TestWorker(Worker[Any]):
    """Configurable worker for testing unhandled exception logging and recovery."""

    def __init__(
        self,
        *,
        broker: InMemoryBroker,
        storage: InMemoryStorage[Any],
        fail_run: Exception | None = None,
        fail_cancel: Exception | None = None,
    ) -> None:
        super().__init__(broker=broker, storage=storage)
        self.fail_run = fail_run
        self.fail_cancel = fail_cancel

    async def run_task(self, params: TaskSendParams) -> None:
        if self.fail_run is not None:
            exc = self.fail_run
            self.fail_run = None
            raise exc
        await self.storage.update_task(params['id'], state='completed')

    async def cancel_task(self, params: TaskIdParams) -> None:
        if self.fail_cancel is not None:
            exc = self.fail_cancel
            self.fail_cancel = None
            raise exc
        await self.storage.update_task(params['id'], state='canceled')

    def build_message_history(self, history: list[Message]) -> list[Any]:
        return []

    def build_artifacts(self, result: Any) -> list[Artifact]:
        return []


def _make_message(text: str = 'hello') -> Message:
    return Message(role='user', parts=[Part(text=text)], message_id=str(uuid.uuid4()))


async def test_run_task_unhandled_exception_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    broker = InMemoryBroker()
    storage: InMemoryStorage[Any] = InMemoryStorage()
    worker = _TestWorker(broker=broker, storage=storage, fail_run=RuntimeError('boom in run_task'))

    caplog.set_level(logging.ERROR, logger='fasta2a.worker')

    async with broker, worker.run():
        task = await storage.submit_task('ctx-1', _make_message('sensitive-user-payload'))
        task_id = task['id']
        async with broker.event_bus.subscribe(task_id) as stream:
            await broker.run_task(
                {'id': task_id, 'context_id': 'ctx-1', 'message': _make_message('sensitive-user-payload')}
            )
            events: list[StreamResponse] = [event async for event in stream]

    stored = await storage.load_task(task_id)
    assert stored is not None
    assert stored['status']['state'] == 'failed'
    assert len(events) == 1
    assert 'status_update' in events[0]
    assert events[0]['status_update']['status']['state'] == 'failed'

    records = [r for r in caplog.records if r.name == 'fasta2a.worker']
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.ERROR
    assert f'Unhandled exception during run task {task_id}' in record.getMessage()
    assert 'sensitive-user-payload' not in record.getMessage()
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], RuntimeError)
    assert str(record.exc_info[1]) == 'boom in run_task'


async def test_cancel_task_unhandled_exception_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    broker = InMemoryBroker()
    storage: InMemoryStorage[Any] = InMemoryStorage()
    worker = _TestWorker(broker=broker, storage=storage, fail_cancel=ValueError('boom in cancel_task'))

    caplog.set_level(logging.ERROR, logger='fasta2a.worker')

    async with broker, worker.run():
        task = await storage.submit_task('ctx-2', _make_message())
        task_id = task['id']
        async with broker.event_bus.subscribe(task_id) as stream:
            await broker.cancel_task({'id': task_id})
            events: list[StreamResponse] = [event async for event in stream]

    stored = await storage.load_task(task_id)
    assert stored is not None
    assert stored['status']['state'] == 'failed'
    assert len(events) == 1
    assert 'status_update' in events[0]
    assert events[0]['status_update']['status']['state'] == 'failed'

    records = [r for r in caplog.records if r.name == 'fasta2a.worker']
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.ERROR
    assert f'Unhandled exception during cancel task {task_id}' in record.getMessage()
    assert record.exc_info is not None
    assert isinstance(record.exc_info[1], ValueError)
    assert str(record.exc_info[1]) == 'boom in cancel_task'


async def test_worker_continues_after_unhandled_exception(caplog: pytest.LogCaptureFixture) -> None:
    broker = InMemoryBroker()
    storage: InMemoryStorage[Any] = InMemoryStorage()
    worker = _TestWorker(broker=broker, storage=storage, fail_run=RuntimeError('first task fails'))

    caplog.set_level(logging.WARNING, logger='fasta2a.worker')

    async with broker, worker.run():
        first = await storage.submit_task('ctx-3', _make_message())
        async with broker.event_bus.subscribe(first['id']) as first_stream:
            await broker.run_task({'id': first['id'], 'context_id': 'ctx-3', 'message': _make_message()})
            _ = [event async for event in first_stream]

        second = await storage.submit_task('ctx-3', _make_message())
        async with broker.event_bus.subscribe(second['id']) as second_stream:
            await broker.run_task({'id': second['id'], 'context_id': 'ctx-3', 'message': _make_message()})
            second_events: list[StreamResponse] = [event async for event in second_stream]

    first_stored = await storage.load_task(first['id'])
    second_stored = await storage.load_task(second['id'])
    assert first_stored is not None and first_stored['status']['state'] == 'failed'
    assert second_stored is not None and second_stored['status']['state'] == 'completed'
    assert len(second_events) == 1
    assert 'status_update' in second_events[0]
    assert second_events[0]['status_update']['status']['state'] == 'completed'

    records = [r for r in caplog.records if r.name == 'fasta2a.worker']
    assert len(records) == 1
    assert first['id'] in records[0].getMessage()
