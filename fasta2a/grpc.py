"""Optional A2A v1 gRPC serving for FastA2A (``pip install 'fasta2a[grpc]'``)."""

from __future__ import annotations as _annotations

import logging
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import NoReturn, TypeVar

import anyio

try:
    from contextlib import aclosing

    import grpc
    import grpc.aio
    from a2a.types import a2a_pb2 as pb, a2a_pb2_grpc
    from a2a.utils import errors
    from a2a.utils.constants import TERMINAL_TASK_STATES  # pyright: ignore[reportUnknownVariableType]
    from a2a.utils.error_handlers import build_error_details
    from a2a.utils.grpc_status import status_to_grpc
    from google.protobuf.json_format import MessageToDict, ParseDict
    from google.protobuf.message import Message
    from google.rpc.code_pb2 import Code
    from google.rpc.status_pb2 import Status
except ImportError as exc:
    raise ImportError("gRPC serving requires Python 3.10+ and `pip install 'fasta2a[grpc]'`.") from exc

from . import schema
from .applications import FastA2A
from .extensions import (
    A2A_EXTENSIONS_HEADER,
    ACTIVATED_EXTENSIONS_KEY,
    format_extensions_header,
    missing_required_extensions,
    parse_extensions_header,
    select_activated_extensions,
)
from .jsonrpc_v1 import to_v1

logger = logging.getLogger(__name__)
_EXTENSIONS_KEY = A2A_EXTENSIONS_HEADER.lower()
_ERROR_TYPES = {code: error for error, code in errors.JSON_RPC_ERROR_CODE_MAP.items()}
_Context = grpc.aio.ServicerContext[Message, Message]
_Response = TypeVar('_Response', bound=Message)


@dataclass
class GrpcServer:
    """Serve the app on a separate asyncio gRPC listener during its lifespan.

    The agent card advertises the bound address unless `public_url` is set.
    Without `credentials` the listener is plaintext. HTTP middleware does not
    apply to this listener; use gRPC `interceptors` for authentication.
    """

    address: str = '127.0.0.1:50051'
    public_url: str | None = None
    credentials: grpc.ServerCredentials | None = None
    interceptors: Sequence[grpc.aio.ServerInterceptor[Message, Message]] = ()
    _port: int | None = field(default=None, init=False, repr=False)

    @property
    def url(self) -> str:
        """The advertised gRPC target, resolving an ephemeral port after startup."""
        if self.public_url is not None:
            return self.public_url
        if self._port is not None and self.address.endswith(':0'):
            return f'{self.address[:-1]}{self._port}'
        return self.address

    @asynccontextmanager
    async def run(self, app: FastA2A) -> AsyncGenerator[None]:
        """Start after the task manager and stop before its worker shuts down."""
        if not app.task_manager.is_running:
            raise RuntimeError('TaskManager was not properly initialized.')
        if self._port is not None:
            raise RuntimeError('This GrpcServer is already running.')
        server = grpc.aio.server(interceptors=self.interceptors)
        a2a_pb2_grpc.add_A2AServiceServicer_to_server(_Servicer(app), server)  # pyright: ignore[reportUnknownMemberType]
        try:
            if self.credentials is None:
                self._port = server.add_insecure_port(self.address)
            else:
                self._port = server.add_secure_port(self.address, self.credentials)
            await server.start()
            yield
        finally:
            self._port = None
            with anyio.CancelScope(shield=True):
                await server.stop(grace=None)


def _result(response: schema.A2AResponse, target: _Response) -> _Response:
    if 'error' in response:
        error = response['error']
        raise _ERROR_TYPES.get(error['code'], errors.InternalError)(error['message'])
    # ParseDict accepts proto field names (snake_case) as well as JSON aliases.
    return ParseDict(to_v1(response.get('result')), target)


class _Servicer(a2a_pb2_grpc.A2AServiceServicer):
    def __init__(self, app: FastA2A):
        self.extensions = app.extensions
        self.manager = app.task_manager

    @asynccontextmanager
    async def _rpc(self, context: _Context, *, task_id: str | None = None) -> AsyncGenerator[list[str]]:
        metadata = context.invocation_metadata() or ()
        header = ','.join(value for key, value in metadata if key == _EXTENSIONS_KEY and isinstance(value, str))
        activated = select_activated_extensions(self.extensions, parse_extensions_header(header))
        if activated:
            await context.send_initial_metadata(((_EXTENSIONS_KEY, format_extensions_header(activated)),))
        try:
            if task_id == '':  # Protobuf defaults an omitted ID to the empty string.
                raise errors.InvalidParamsError('Task ID is required')
            yield activated
        except Exception as exc:
            if not isinstance(exc, errors.A2AError):
                logger.exception('Error serving A2A gRPC request')
                exc = errors.InternalError()
            code = errors.A2A_ERROR_MAPPING[type(exc)].grpc_status
            status = Status(code=Code.Value(code), message=exc.message)
            ParseDict({'details': build_error_details(exc)}, status)
            await context.abort(*status_to_grpc(status))  # pyright: ignore[reportUnknownArgumentType]

    def _message_params(self, request: pb.SendMessageRequest, activated: list[str]) -> schema.MessageSendParams:
        message = request.message
        if not message.message_id or not message.parts or message.role not in (pb.ROLE_USER, pb.ROLE_AGENT):
            raise errors.InvalidParamsError('A message requires an ID, role and parts')
        if request.configuration.HasField('task_push_notification_config'):
            raise errors.PushNotificationNotSupportedError
        missing = missing_required_extensions(self.extensions, activated)
        if missing:
            raise errors.ExtensionSupportRequiredError(f'Missing required extensions: {", ".join(missing)}')

        params = MessageToDict(request, preserving_proto_field_name=True)
        params['message']['role'] = 'user' if message.role == pb.ROLE_USER else 'agent'
        params.pop('tenant', None)
        params.get('configuration', {}).pop('return_immediately', None)
        if activated:
            params.setdefault('metadata', {})[ACTIVATED_EXTENSIONS_KEY] = activated
        else:
            params.get('metadata', {}).pop(ACTIVATED_EXTENSIONS_KEY, None)
        return schema.MessageSendParams(**params)

    async def SendMessage(self, request: pb.SendMessageRequest, context: _Context) -> pb.SendMessageResponse:
        async with self._rpc(context) as activated:
            params = self._message_params(request, activated)
            params.setdefault('configuration', {})['blocking'] = not request.configuration.return_immediately
            req = schema.SendMessageRequest(jsonrpc='2.0', id=None, method='message/send', params=params)
            return _result(await self.manager.send_message(req), pb.SendMessageResponse())

    async def SendStreamingMessage(self, request: pb.SendMessageRequest, context: _Context) -> None:
        async with self._rpc(context) as activated:
            req = schema.StreamMessageRequest(
                jsonrpc='2.0', id=None, method='message/stream', params=self._message_params(request, activated)
            )
            events = self.manager.stream_message(req, encode=lambda response: _result(response, pb.StreamResponse()))
            async with aclosing(events):
                async for event in events:
                    await context.write(event)

    async def GetTask(self, request: pb.GetTaskRequest, context: _Context) -> pb.Task:
        async with self._rpc(context, task_id=request.id):
            params = schema.TaskQueryParams(id=request.id)
            if request.HasField('history_length'):
                params['history_length'] = request.history_length
            req = schema.GetTaskRequest(jsonrpc='2.0', id=None, method='tasks/get', params=params)
            return _result(await self.manager.get_task(req), pb.Task())

    async def CancelTask(self, request: pb.CancelTaskRequest, context: _Context) -> pb.Task:
        async with self._rpc(context, task_id=request.id):
            params = schema.TaskIdParams(id=request.id)
            if request.HasField('metadata'):
                params['metadata'] = MessageToDict(request.metadata)
            req = schema.CancelTaskRequest(jsonrpc='2.0', id=None, method='tasks/cancel', params=params)
            return _result(await self.manager.cancel_task(req), pb.Task())

    async def SubscribeToTask(self, request: pb.SubscribeToTaskRequest, context: _Context) -> None:
        async with self._rpc(context, task_id=request.id):
            req = schema.ResubscribeTaskRequest(
                jsonrpc='2.0', id=None, method='tasks/resubscribe', params={'id': request.id}
            )
            events = self.manager.resubscribe_task(req, encode=lambda response: _result(response, pb.StreamResponse()))
            async with aclosing(events):
                async for event in events:
                    # Unlike legacy tasks/resubscribe, v1 rejects a subscription to a finished task.
                    if event.task.status.state in TERMINAL_TASK_STATES:
                        raise errors.UnsupportedOperationError('Cannot subscribe to a task in a terminal state')
                    await context.write(event)

    async def ListTasks(self, request: pb.ListTasksRequest, context: _Context) -> NoReturn:
        async with self._rpc(context):
            raise errors.UnsupportedOperationError

    async def GetExtendedAgentCard(self, request: pb.GetExtendedAgentCardRequest, context: _Context) -> NoReturn:
        async with self._rpc(context):
            raise errors.ExtendedAgentCardNotConfiguredError

    async def _push_not_supported(self, request: Message, context: _Context) -> NoReturn:
        async with self._rpc(context):
            raise errors.PushNotificationNotSupportedError

    CreateTaskPushNotificationConfig = _push_not_supported
    GetTaskPushNotificationConfig = _push_not_supported
    ListTaskPushNotificationConfigs = _push_not_supported
    DeleteTaskPushNotificationConfig = _push_not_supported
