from __future__ import annotations

import ssl
from functools import partial
from typing import TYPE_CHECKING, NoReturn, TypeVar

import trio

from ._highlevel_open_tcp_stream import DEFAULT_DELAY
from ._ssl import TLSPeerRevocations, _validate_peer_revocations

T = TypeVar("T")

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ._highlevel_socket import SocketStream


# It might have been nice to take a ssl_protocols= argument here to set up
# NPN/ALPN, but to do this we have to mutate the context object, which is OK
# if it's one we created, but not OK if it's one that was passed in... and
# the one major protocol using NPN/ALPN is HTTP/2, which mandates that you use
# a specially configured SSLContext anyway! I also thought maybe we could copy
# the given SSLContext and then mutate the copy, but it's no good as SSLContext
# objects can't be copied: https://bugs.python.org/issue33023.
# So... let's punt on that for now. Hopefully we'll be getting a new Python
# TLS API soon and can revisit this then.
async def open_ssl_over_tcp_stream(
    host: str | bytes,
    port: int,
    *,
    https_compatible: bool = False,
    ssl_context: ssl.SSLContext | None = None,
    happy_eyeballs_delay: float | None = DEFAULT_DELAY,
) -> trio.SSLStream[SocketStream]:
    """Make a TLS-encrypted Connection to the given host and port over TCP.

    This is a convenience wrapper that calls :func:`open_tcp_stream` and
    wraps the result in an :class:`~trio.SSLStream`.

    This function does not perform the TLS handshake; you can do it
    manually by calling :meth:`~trio.SSLStream.do_handshake`, or else
    it will be performed automatically the first time you send or receive
    data.

    Args:
      host (bytes or str): The host to connect to. We require the server
          to have a TLS certificate valid for this hostname.
      port (int): The port to connect to.
      https_compatible (bool): Set this to True if you're connecting to a web
          server. See :class:`~trio.SSLStream` for details. Default:
          False.
      ssl_context (:class:`~ssl.SSLContext` or None): The SSL context to
          use. If None (the default), :func:`ssl.create_default_context`
          will be called to create a context.
      happy_eyeballs_delay (float): See :func:`open_tcp_stream`.

    Returns:
      trio.SSLStream: the encrypted connection to the server.

    """
    tcp_stream = await trio.open_tcp_stream(
        host,
        port,
        happy_eyeballs_delay=happy_eyeballs_delay,
    )
    if ssl_context is None:
        ssl_context = ssl.create_default_context()

        if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
            ssl_context.options &= ~ssl.OP_IGNORE_UNEXPECTED_EOF

    return trio.SSLStream(
        tcp_stream,
        ssl_context,
        server_hostname=host,
        https_compatible=https_compatible,
    )


async def open_ssl_over_tcp_listeners(
    port: int,
    ssl_context: ssl.SSLContext,
    *,
    host: str | bytes | None = None,
    https_compatible: bool = False,
    backlog: int | None = None,
    peer_revocations: TLSPeerRevocations | None = None,
) -> list[trio.SSLListener[SocketStream]]:
    """Start listening for SSL/TLS-encrypted TCP connections to the given port.

    Args:
      port (int): The port to listen on. See :func:`open_tcp_listeners`.
      ssl_context (~ssl.SSLContext): The SSL context to use for all incoming
          connections.
      host (str, bytes, or None): The address to bind to; use ``None`` to bind
          to the wildcard address. See :func:`open_tcp_listeners`.
      https_compatible (bool): See :class:`~trio.SSLStream` for details.
      backlog (int or None): See :func:`open_tcp_listeners` for details.
      peer_revocations (~trio.TLSPeerRevocations or None): Optional
          revocation policy passed to each :class:`~trio.SSLListener`. When
          provided, ``ssl_context`` must enable ``ssl.CERT_REQUIRED``.

    """
    # Validate before binding so a misconfiguration raises ValueError without
    # leaving listening sockets behind.
    _validate_peer_revocations(peer_revocations, ssl_context)
    tcp_listeners = await trio.open_tcp_listeners(port, host=host, backlog=backlog)
    ssl_listeners = [
        trio.SSLListener(
            tcp_listener,
            ssl_context,
            https_compatible=https_compatible,
            peer_revocations=peer_revocations,
        )
        for tcp_listener in tcp_listeners
    ]
    return ssl_listeners


async def _serve_ssl_over_tcp_connection(
    stream: trio.SSLStream[SocketStream],
    handler: Callable[[trio.SSLStream[SocketStream]], Awaitable[object]],
    policy: TLSPeerRevocations,
) -> None:
    # Complete the TLS handshake (including the policy's post-verification
    # approval) BEFORE starting the user's handler: only still-approved
    # streams ever reach ``handler``.
    try:
        await stream.do_handshake()
    except (trio.BrokenResourceError, trio.ClosedResourceError, OSError):
        # A handshake failure, or rejection because the certificate is on the
        # revocation list: close just this connection and keep serving.
        await trio.aclose_forcefully(stream)
        return

    digest = stream._peer_digest
    assert digest is not None  # set by SSLStream after a successful approval

    # The scope is what lets policy.revoke() cancel a handler that is not
    # currently touching the stream (e.g. parked in trio.sleep_forever()).
    with trio.CancelScope() as handler_scope:
        policy._register_handler_scope(digest, handler_scope)
        try:
            await handler(stream)
        except (trio.ClosedResourceError, trio.BrokenResourceError):
            # Revocation (or an underlying transport failure) killed the
            # stream while the handler was using it. This connection is
            # over; containment here keeps the shared listener nursery and
            # all other connections alive.
            pass
        finally:
            policy._unregister_handler_scope(digest, handler_scope)
            await trio.aclose_forcefully(stream)


async def serve_ssl_over_tcp(
    handler: Callable[[trio.SSLStream[SocketStream]], Awaitable[object]],
    port: int,
    ssl_context: ssl.SSLContext,
    *,
    host: str | bytes | None = None,
    https_compatible: bool = False,
    backlog: int | None = None,
    handler_nursery: trio.Nursery | None = None,
    peer_revocations: TLSPeerRevocations | None = None,
    task_status: trio.TaskStatus[
        list[trio.SSLListener[SocketStream]]
    ] = trio.TASK_STATUS_IGNORED,
) -> NoReturn:
    """Listen for incoming TCP connections, and for each one start a task
    running ``handler(stream)``.

    This is a thin convenience wrapper around
    :func:`open_ssl_over_tcp_listeners` and :func:`serve_listeners` – see them
    for full details.

    .. warning::

       If ``handler`` raises an exception, then this function doesn't do
       anything special to catch it – so by default the exception will
       propagate out and crash your server. If you don't want this, then catch
       exceptions inside your ``handler``, or use a ``handler_nursery`` object
       that responds to exceptions in some other way.

    When used with ``nursery.start`` you get back the newly opened listeners.
    See the documentation for :func:`serve_tcp` for an example where this is
    useful.

    Args:
      handler: The handler to start for each incoming connection. Passed to
          :func:`serve_listeners`.

      port (int): The port to listen on. Use 0 to let the kernel pick
          an open port. Ultimately passed to :func:`open_tcp_listeners`.

      ssl_context (~ssl.SSLContext): The SSL context to use for all incoming
          connections. Passed to :func:`open_ssl_over_tcp_listeners`.

      host (str, bytes, or None): The address to bind to; use ``None`` to bind
          to the wildcard address. Ultimately passed to
          :func:`open_tcp_listeners`.

      https_compatible (bool): Set this to True if you want to use
          "HTTPS-style" TLS. See :class:`~trio.SSLStream` for details.

      backlog (int or None): See :class:`~trio.SSLStream` for details.

      handler_nursery: The nursery to start handlers in, or None to use an
          internal nursery. Passed to :func:`serve_listeners`.

      peer_revocations (~trio.TLSPeerRevocations or None): Optional
          certificate revocation policy. When provided, only connections
          whose client certificate is still approved after the TLS handshake
          have their ``handler`` started; handshake failures and rejections
          close only that connection. Revoking a certificate cancels the
          handlers running for that certificate (including ones waiting in
          :func:`trio.sleep_forever`) and closes their streams, while the
          listener and handlers for other certificates keep running. The
          context must use ``ssl.CERT_REQUIRED``. The same policy instance
          may be shared across listeners and services in one
          :func:`trio.run`.

      task_status: This function can be used with ``nursery.start``.

    Returns:
      This function only returns when cancelled.

    """
    listeners = await trio.open_ssl_over_tcp_listeners(
        port,
        ssl_context,
        host=host,
        https_compatible=https_compatible,
        backlog=backlog,
        peer_revocations=peer_revocations,
    )
    if peer_revocations is None:
        await trio.serve_listeners(
            handler,
            listeners,
            handler_nursery=handler_nursery,
            task_status=task_status,
        )
    else:
        await trio.serve_listeners(
            partial(
                _serve_ssl_over_tcp_connection,
                handler=handler,
                policy=peer_revocations,
            ),
            listeners,
            handler_nursery=handler_nursery,
            task_status=task_status,
        )
