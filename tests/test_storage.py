from __future__ import annotations as _annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

import pytest

from fasta2a.schema import Message, Part
from fasta2a.storage import InMemoryStorage

pytestmark = pytest.mark.anyio


def _make_message(text: str = 'hello') -> Message:
    return Message(role='user', parts=[Part(text=text)], message_id=str(uuid.uuid4()))


def _assert_rfc3339_utc_timestamp(ts: str | None) -> None:
    assert ts is not None
    assert ts.endswith(('+00:00', 'Z'))
    parsed = datetime.fromisoformat(ts.replace('Z', '+00:00'))
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == timedelta(0)


async def test_in_memory_storage_submit_task_writes_utc_timestamp() -> None:
    storage: InMemoryStorage[Any] = InMemoryStorage()
    task = await storage.submit_task('ctx-utc-1', _make_message())
    _assert_rfc3339_utc_timestamp(task['status'].get('timestamp'))


async def test_in_memory_storage_update_task_writes_utc_timestamp() -> None:
    storage: InMemoryStorage[Any] = InMemoryStorage()
    task = await storage.submit_task('ctx-utc-2', _make_message())
    updated = await storage.update_task(task['id'], state='completed')
    _assert_rfc3339_utc_timestamp(updated['status'].get('timestamp'))
