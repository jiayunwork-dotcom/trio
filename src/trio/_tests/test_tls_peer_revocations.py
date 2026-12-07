"""Tests for :class:`trio.TLSPeerRevocations` and the
``peer_revocations=`` integration points of :class:`trio.SSLListener` and
:func:`trio.serve_ssl_over_tcp`.

These tests use real loopback TCP connections and trustme-generated client
certificates, so the digest under test is the actual SHA-256 of the DER
leaf certificate that OpenSSL reports on the server side.
"""

from __future__ import annotations

import hashlib
import ssl
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING, cast

import pytest

import trio

from .._ssl import _State
from .pytest_plugin import skip_if_optional_else_raise

try:
    import trustme
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
except ImportError as error:  # pragma: no cover
    skip_if_optional_else_raise(error)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from trustme import LeafCert

    # All streams in this file are TCP-backed.
    TcpSSLStream = trio.SSLStream[trio.SocketStream]

# One CA signs the server cert and both client certs.
CA = trustme.CA()
SERVER_CERT = CA.issue_server_cert("localhost", "127.0.0.1")
CLIENT_CERT_A = CA.issue_cert("client-a.example")
CLIENT_CERT_B = CA.issue_cert("client-b.example")
# A client cert signed by a *different* CA, used for handshake-failure tests.
ROGUE_CA = trustme.CA()
ROGUE_CERT = ROGUE_CA.issue_cert("rogue-client.example")


def _der_digest(cert: LeafCert) -> bytes:
    der = x509.load_pem_x509_certificate(cert.cert_chain_pems[0].bytes()).public_bytes(
        serialization.Encoding.DER
    )
    digest = hashlib.sha256(der).digest()
    assert len(digest) == 32
    return digest


DIGEST_A = _der_digest(CLIENT_CERT_A)
DIGEST_B = _der_digest(CLIENT_CERT_B)
DIGEST_ROGUE = _der_digest(ROGUE_CERT)


def server_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    # The revocation feature requires verified client certificates.
    ctx.verify_mode = ssl.CERT_REQUIRED
    CA.configure_trust(ctx)
    SERVER_CERT.configure_cert(ctx)
    return ctx


def client_context(cert: LeafCert | None = None) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    CA.configure_trust(ctx)
    if cert is not None:
        cert.configure_cert(ctx)
    return ctx


async def connect_client(
    port: int,
    cert: LeafCert | None = CLIENT_CERT_A,
    *,
    host: str = "127.0.0.1",
) -> trio.SSLStream[trio.SocketStream]:
    return await trio.open_ssl_over_tcp_stream(
        host,
        port,
        ssl_context=client_context(cert),
    )


async def wait_until(
    predicate: Callable[[], bool],
    timeout: float = 5.0,  # noqa: ASYNC109 - test helper timeout
) -> None:
    with trio.fail_after(timeout):
        while not predicate():  # noqa: ASYNC110 - polling shared test state
            await trio.sleep(0.01)


async def wait_connection_ended(stream: TcpSSLStream) -> None:
    """A revoked/rejected server tears the connection down; the client sees
    either EOF (``b""``) or a stream error."""
    with trio.fail_after(5):
        while True:
            try:
                data = await stream.receive_some(1)
            except (trio.BrokenResourceError, trio.ClosedResourceError):
                return
            if data == b"":
                return


class HandlerState:
    def __init__(self) -> None:
        self.digests: list[bytes] = []
        self.started_events: list[trio.Event] = []
        self.exited_events: list[trio.Event] = []
        self.streams: dict[bytes, list[TcpSSLStream]] = {}

    def make_handler(
        self,
        park_digests: frozenset[bytes] = frozenset({DIGEST_A}),
    ) -> Callable[[TcpSSLStream], Awaitable[None]]:
        async def handler(stream: TcpSSLStream) -> None:
            digest = stream._peer_digest
            assert digest is not None
            self.digests.append(digest)
            started = trio.Event()
            exited = trio.Event()
            self.started_events.append(started)
            self.exited_events.append(exited)
            self.streams.setdefault(digest, []).append(stream)
            started.set()
            if digest in park_digests:
                try:
                    await trio.sleep_forever()
                finally:
                    exited.set()
            else:
                try:
                    async with stream:
                        while True:
                            data = await stream.receive_some(4096)
                            if not data:
                                break
                            await stream.send_all(data)
                finally:
                    exited.set()

        return handler


################################################################
# Policy object: validation and basic semantics
################################################################


def test_policy_is_public_final_and_constructible() -> None:
    policy = trio.TLSPeerRevocations()
    assert isinstance(policy, trio.TLSPeerRevocations)
    # The class is final (Trio's @final enforces this at runtime).
    with pytest.raises(TypeError):

        class Sub(trio.TLSPeerRevocations):  # type: ignore[misc]
            pass


@pytest.mark.parametrize(
    "bad_digest",
    [
        b"",
        b"x",
        b"x" * 31,
        b"x" * 33,
        "x" * 32,
        bytearray(b"x" * 32),
        memoryview(b"x" * 32),
        None,
        1234,
    ],
)
def test_digest_must_be_32_byte_bytes(bad_digest: object) -> None:
    policy = trio.TLSPeerRevocations()
    for method in (policy.revoke, policy.restore):
        with pytest.raises(ValueError, match="32-byte"):
            method(bad_digest)  # type: ignore[arg-type]


def test_revoke_restore_are_sync_idempotent_and_return_none() -> None:
    policy = trio.TLSPeerRevocations()
    digest = bytes(range(32))
    assert policy.revoke(digest) is None  # type: ignore[func-returns-value]
    assert policy.revoke(digest) is None  # type: ignore[func-returns-value]  # idempotent
    assert policy._is_revoked(digest)
    assert policy.restore(digest) is None  # type: ignore[func-returns-value]
    assert policy.restore(digest) is None  # type: ignore[func-returns-value]  # idempotent
    assert not policy._is_revoked(digest)
    # A different digest is unaffected.
    other = b"y" * 32
    policy.revoke(digest)
    assert policy._is_revoked(digest)
    assert not policy._is_revoked(other)


################################################################
# Constructor / call-site validation
################################################################


async def test_ssl_listener_validates_policy_and_context() -> None:
    (tcp_listener,) = await trio.open_tcp_listeners(0, host="127.0.0.1")
    try:
        good_ctx = server_context()
        # No policy: any context (including one that doesn't require client
        # certificates) keeps the historical behavior.
        trio.SSLListener(
            tcp_listener,
            ssl.create_default_context(ssl.Purpose.CLIENT_AUTH),
        )
        trio.SSLListener(tcp_listener, good_ctx)

        policy = trio.TLSPeerRevocations()
        trio.SSLListener(tcp_listener, good_ctx, peer_revocations=policy)

        with pytest.raises(ValueError, match="TLSPeerRevocations"):
            trio.SSLListener(
                tcp_listener,
                good_ctx,
                peer_revocations=object(),  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match="TLSPeerRevocations"):
            trio.SSLListener(
                tcp_listener,
                good_ctx,
                peer_revocations="not-a-policy",  # type: ignore[arg-type]
            )

        # CERT_NONE (the default for a CLIENT_AUTH context) is rejected.
        with pytest.raises(ValueError, match="CERT_REQUIRED"):
            trio.SSLListener(
                tcp_listener,
                ssl.create_default_context(ssl.Purpose.CLIENT_AUTH),
                peer_revocations=policy,
            )

        # A non-SSLContext is rejected too.
        with pytest.raises(ValueError, match="SSLContext"):
            trio.SSLListener(
                tcp_listener,
                object(),  # type: ignore[arg-type]
                peer_revocations=policy,
            )
    finally:
        await tcp_listener.aclose()


async def test_serve_ssl_over_tcp_validates_arguments_before_binding() -> None:
    async def dummy_handler(stream: TcpSSLStream) -> None:
        pass

    policy = trio.TLSPeerRevocations()
    with pytest.raises(ValueError, match="TLSPeerRevocations"):
        await trio.serve_ssl_over_tcp(
            dummy_handler,
            0,
            server_context(),
            host="127.0.0.1",
            peer_revocations=object(),  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="CERT_REQUIRED"):
        await trio.serve_ssl_over_tcp(
            dummy_handler,
            0,
            ssl.create_default_context(ssl.Purpose.CLIENT_AUTH),
            host="127.0.0.1",
            peer_revocations=policy,
        )


################################################################
# Direct SSLListener integration + stream-level contract
################################################################


def _tcp_port(listener: trio.SSLListener[trio.SocketStream]) -> int:
    socket = cast("trio.SocketListener", listener.transport_listener).socket
    return cast("int", socket.getsockname()[1])


async def _start_ssl_listener(
    policy: trio.TLSPeerRevocations | None,
) -> tuple[trio.SSLListener[trio.SocketStream], int]:
    (tcp_listener,) = await trio.open_tcp_listeners(0, host="127.0.0.1")
    port = tcp_listener.socket.getsockname()[1]
    listener = trio.SSLListener(
        tcp_listener,
        server_context(),
        peer_revocations=policy,
    )
    return listener, port


async def _handshake_pair(
    nursery: trio.Nursery,
    listener: trio.SSLListener[trio.SocketStream],
    port: int,
    cert: LeafCert = CLIENT_CERT_A,
) -> tuple[TcpSSLStream, TcpSSLStream]:
    """Connect a client, accept the server stream, and complete both
    handshakes. Returns (client, server)."""
    client = await connect_client(port, cert)

    async def drive_client() -> None:
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client.do_handshake()

    nursery.start_soon(drive_client)
    server = await listener.accept()
    await server.do_handshake()
    # Give the client-side handshake task a chance to finish.
    await trio.testing.wait_all_tasks_blocked()
    return client, server


async def test_revoked_digest_rejects_stream_at_handshake() -> None:
    policy = trio.TLSPeerRevocations()
    policy.revoke(DIGEST_A)
    listener, port = await _start_ssl_listener(policy)

    async with trio.open_nursery() as nursery:
        client = await connect_client(port, CLIENT_CERT_A)

        async def drive_client() -> None:
            with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
                await client.do_handshake()

        nursery.start_soon(drive_client)
        server = await listener.accept()

        # The TLS handshake itself verifies the chain; the policy check runs
        # immediately afterwards and rejects the stream.
        with pytest.raises(trio.ClosedResourceError):
            await server.do_handshake()
        assert server._state is _State.CLOSED
        assert server._peer_digest == DIGEST_A

        # Every later use of the stream raises ClosedResourceError.
        with pytest.raises(trio.ClosedResourceError):
            await server.do_handshake()
        with pytest.raises(trio.ClosedResourceError):
            await server.receive_some()
        with pytest.raises(trio.ClosedResourceError):
            await server.send_all(b"payload")
        with pytest.raises(ValueError, match="unwrap"):
            await server.unwrap()

        await server.aclose()
        await wait_connection_ended(client)
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client.aclose()
        nursery.cancel_scope.cancel()

    await listener.aclose()


async def test_concurrent_handshake_callers_all_get_closed_resource_error() -> None:
    """When rejection happens while several tasks are waiting on the same
    once-only handshake, every pending do_handshake() call must raise
    ClosedResourceError (not hang on the handshake completion event)."""
    policy = trio.TLSPeerRevocations()
    policy.revoke(DIGEST_A)
    listener, port = await _start_ssl_listener(policy)

    outcomes: list[type[BaseException] | str] = []
    done_events = [trio.Event(), trio.Event()]

    async def call_handshake(index: int, stream: TcpSSLStream) -> None:
        try:
            await stream.do_handshake()
            outcomes.append("returned")
        except BaseException as exc:
            outcomes.append(type(exc))
        finally:
            done_events[index].set()

    async with trio.open_nursery() as nursery:
        client = await connect_client(port, CLIENT_CERT_A)

        async def drive_client() -> None:
            with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
                await client.do_handshake()

        nursery.start_soon(drive_client)
        server = await listener.accept()
        nursery.start_soon(call_handshake, 0, server)
        nursery.start_soon(call_handshake, 1, server)
        await trio.testing.wait_all_tasks_blocked()

        with trio.fail_after(5):
            await done_events[0].wait()
            await done_events[1].wait()

        assert outcomes == [trio.ClosedResourceError, trio.ClosedResourceError]
        with pytest.raises(trio.ClosedResourceError):
            await server.do_handshake()

        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await server.aclose()
            await client.aclose()
        nursery.cancel_scope.cancel()

    await listener.aclose()


async def test_revoke_cuts_established_stream_and_unblocks_pending_calls() -> None:
    policy = trio.TLSPeerRevocations()
    listener, port = await _start_ssl_listener(policy)

    async with trio.open_nursery() as nursery:
        client, server = await _handshake_pair(nursery, listener, port, CLIENT_CERT_A)
        assert server._peer_digest == DIGEST_A
        assert policy._streams_by_digest[DIGEST_A] is not None

        recv_outcome: dict[str, object] = {}
        recv_done = trio.Event()

        async def pending_receive() -> None:
            try:
                data = await server.receive_some()
                recv_outcome["result"] = data
            except BaseException as exc:
                recv_outcome["result"] = type(exc)
            finally:
                recv_done.set()

        send_outcome: dict[str, object] = {}
        send_done = trio.Event()
        # Large enough to fill the loopback buffers while the client never
        # reads, so the send is genuinely blocked in backpressure.
        big_payload = b"Q" * (16 * 1024 * 1024)

        async def pending_send() -> None:
            try:
                await server.send_all(big_payload)
                send_outcome["result"] = "sent"
            except BaseException as exc:
                send_outcome["result"] = type(exc)
            finally:
                send_done.set()

        nursery.start_soon(pending_receive)
        nursery.start_soon(pending_send)
        await trio.testing.wait_all_tasks_blocked()
        # Both calls are still in flight before revocation.
        assert not recv_done.is_set()
        assert not send_done.is_set()

        # Revoking is synchronous and immediately cuts the session; the peer
        # stays silent and we do not restore anything yet.
        assert policy.revoke(DIGEST_A) is None  # type: ignore[func-returns-value]

        with trio.fail_after(5):
            await recv_done.wait()
            await send_done.wait()

        assert recv_outcome["result"] is trio.ClosedResourceError
        assert send_outcome["result"] is trio.ClosedResourceError
        assert server._state is _State.CLOSED

        # Subsequent calls all raise ClosedResourceError, including after an
        # immediate restore: a revoked stream can never recover.
        policy.restore(DIGEST_A)
        with pytest.raises(trio.ClosedResourceError):
            await server.do_handshake()
        with pytest.raises(trio.ClosedResourceError):
            await server.receive_some()
        with pytest.raises(trio.ClosedResourceError):
            await server.send_all(b"more")
        with pytest.raises(ValueError, match="unwrap"):
            await server.unwrap()

        await server.aclose()
        # The policy no longer tracks the closed stream.
        await wait_until(lambda: DIGEST_A not in policy._streams_by_digest)

        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client.aclose()
        nursery.cancel_scope.cancel()

    await listener.aclose()


async def test_restore_allows_new_session_but_not_old_stream() -> None:
    """Restoring the digest permits brand-new handshakes; the old stream
    object stays dead (checked at the serve level in
    test_serve_revoke_cancels_handlers...; here via a second listener accept).
    """
    policy = trio.TLSPeerRevocations()
    policy.revoke(DIGEST_A)
    listener, port = await _start_ssl_listener(policy)

    async with trio.open_nursery() as nursery:
        # First connection is rejected.
        client1 = await connect_client(port, CLIENT_CERT_A)

        async def drive1() -> None:
            with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
                await client1.do_handshake()

        nursery.start_soon(drive1)
        server1 = await listener.accept()
        with pytest.raises(trio.ClosedResourceError):
            await server1.do_handshake()
        await server1.aclose()
        await wait_connection_ended(client1)
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client1.aclose()

        # Restore and reconnect: the new stream is approved and usable.
        policy.restore(DIGEST_A)
        client2, server2 = await _handshake_pair(nursery, listener, port, CLIENT_CERT_A)
        assert server2._peer_digest == DIGEST_A
        await server2.send_all(b"after-restore")
        assert await client2.receive_some(100) == b"after-restore"

        # The rejected old stream remains unusable.
        with pytest.raises(trio.ClosedResourceError):
            await server1.receive_some()

        await server2.aclose()
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client2.aclose()
        nursery.cancel_scope.cancel()

    await listener.aclose()


################################################################
# serve_ssl_over_tcp integration
################################################################


async def test_serve_revoke_cancels_handlers_and_others_keep_working() -> None:
    policy = trio.TLSPeerRevocations()
    state = HandlerState()
    handler = state.make_handler()

    async with trio.open_nursery() as nursery:
        listeners = await nursery.start(
            partial(
                trio.serve_ssl_over_tcp,
                handler,
                0,
                server_context(),
                host="127.0.0.1",
                peer_revocations=policy,
            )
        )
        port = _tcp_port(listeners[0])

        # Certificate A's handler parks forever; certificate B echoes.
        client_a = await connect_client(port, CLIENT_CERT_A)
        await client_a.do_handshake()
        client_b = await connect_client(port, CLIENT_CERT_B)
        await client_b.do_handshake()

        await wait_until(lambda: len(state.digests) == 2)
        assert state.digests == [DIGEST_A, DIGEST_B]
        await trio.testing.wait_all_tasks_blocked()
        a_exited = state.exited_events[0]
        assert state.started_events[0].is_set()
        assert not a_exited.is_set()

        await client_b.send_all(b"before-revoke")
        assert await client_b.receive_some(100) == b"before-revoke"

        # Revoking A cancels even the handler parked in sleep_forever and
        # kills its stream.
        policy.revoke(DIGEST_A)
        with trio.fail_after(5):
            await a_exited.wait()

        server_a = state.streams[DIGEST_A][0]
        with pytest.raises(trio.ClosedResourceError):
            await server_a.receive_some()
        await wait_connection_ended(client_a)

        # B's handler and the listener keep working: echo still flows.
        await client_b.send_all(b"after-revoke")
        assert await client_b.receive_some(100) == b"after-revoke"

        # Restore A: a new connection gets a fresh handler that starts.
        policy.restore(DIGEST_A)
        client_a2 = await connect_client(port, CLIENT_CERT_A)
        await client_a2.do_handshake()
        await wait_until(lambda: len(state.streams.get(DIGEST_A, [])) == 2)
        await trio.testing.wait_all_tasks_blocked()
        assert not state.exited_events[2].is_set()  # the new A handler is alive
        assert state.exited_events[0].is_set()  # the old one was cancelled

        # B still echoes, and a fresh B connection is served too.
        await client_b.send_all(b"still-b")
        assert await client_b.receive_some(100) == b"still-b"
        client_b2 = await connect_client(port, CLIENT_CERT_B)
        await client_b2.do_handshake()
        await client_b2.send_all(b"new-b")
        assert await client_b2.receive_some(100) == b"new-b"

        for client in (client_a, client_a2, client_b, client_b2):
            with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
                await client.aclose()
        nursery.cancel_scope.cancel()


async def test_serve_only_starts_handler_for_approved_streams() -> None:
    policy = trio.TLSPeerRevocations()
    policy.revoke(DIGEST_A)  # A is revoked before it ever connects
    state = HandlerState()
    handler = state.make_handler(park_digests=frozenset())

    async with trio.open_nursery() as nursery:
        listeners = await nursery.start(
            partial(
                trio.serve_ssl_over_tcp,
                handler,
                0,
                server_context(),
                host="127.0.0.1",
                peer_revocations=policy,
            )
        )
        port = _tcp_port(listeners[0])

        # Revoked-but-valid client certificate: TLS may complete on the
        # client side (TLS 1.3 timing), but the server rejects before running
        # the handler and closes just this connection.
        client_a = await connect_client(port, CLIENT_CERT_A)
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client_a.do_handshake()
        await wait_connection_ended(client_a)
        await trio.sleep(0.2)
        assert DIGEST_A not in state.digests
        assert state.digests == []

        # A certificate signed by an untrusted CA fails the TLS handshake;
        # again only that connection is closed.
        client_rogue = await trio.open_ssl_over_tcp_stream(
            "127.0.0.1",
            port,
            ssl_context=client_context(ROGUE_CERT),
        )
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client_rogue.do_handshake()
        await wait_connection_ended(client_rogue)
        await trio.sleep(0.2)
        assert DIGEST_ROGUE not in state.digests
        assert state.digests == []

        # A valid, approved certificate is still served normally.
        client_b = await connect_client(port, CLIENT_CERT_B)
        await client_b.do_handshake()
        await wait_until(lambda: DIGEST_B in state.digests)
        await client_b.send_all(b"approved")
        assert await client_b.receive_some(100) == b"approved"

        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client_a.aclose()
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client_rogue.aclose()
        with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
            await client_b.aclose()
        nursery.cancel_scope.cancel()


async def test_same_policy_shared_by_two_serve_services() -> None:
    policy = trio.TLSPeerRevocations()
    state = HandlerState()
    handler = state.make_handler(park_digests=frozenset())

    async with trio.open_nursery() as nursery:
        listeners1 = await nursery.start(
            partial(
                trio.serve_ssl_over_tcp,
                handler,
                0,
                server_context(),
                host="127.0.0.1",
                peer_revocations=policy,
            )
        )
        listeners2 = await nursery.start(
            partial(
                trio.serve_ssl_over_tcp,
                handler,
                0,
                server_context(),
                host="127.0.0.1",
                peer_revocations=policy,
            )
        )
        port1 = _tcp_port(listeners1[0])
        port2 = _tcp_port(listeners2[0])

        a1 = await connect_client(port1, CLIENT_CERT_A)
        a2 = await connect_client(port2, CLIENT_CERT_A)
        b1 = await connect_client(port1, CLIENT_CERT_B)
        for client in (a1, a2, b1):
            await client.do_handshake()
        await wait_until(lambda: len(state.digests) == 3)
        for client in (a1, a2, b1):
            await client.send_all(b"ping")
        for client in (a1, a2, b1):
            assert await client.receive_some(100) == b"ping"

        # One shared revoke cuts the same certificate on BOTH services.
        policy.revoke(DIGEST_A)
        await wait_connection_ended(a1)
        await wait_connection_ended(a2)

        # The other certificate keeps echoing on both services.
        await b1.send_all(b"still-ok")
        assert await b1.receive_some(100) == b"still-ok"
        b2 = await connect_client(port2, CLIENT_CERT_B)
        await b2.do_handshake()
        await b2.send_all(b"other-port")
        assert await b2.receive_some(100) == b"other-port"

        for client in (a1, a2, b1, b2):
            with suppress(trio.BrokenResourceError, trio.ClosedResourceError, OSError):
                await client.aclose()
        nursery.cancel_scope.cancel()
