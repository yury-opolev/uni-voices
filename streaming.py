import logging

import anyio
from fastapi.responses import StreamingResponse

logger = logging.getLogger("uni-voices")


class ClosingStreamingResponse(StreamingResponse):
    """Close a suspended body even when ASGI send/disconnect bypasses its finally."""

    def __init__(self, content, closer, **kwargs):
        super().__init__(content, **kwargs)
        self._closer = closer

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await anyio.to_thread.run_sync(self._closer)


def response_body(iterator, first, encode):
    async def body():
        try:
            if first is not None:
                data = encode(first)
                if data:
                    yield data
            while True:
                chunk = await anyio.to_thread.run_sync(lambda: next(iterator, None))
                if chunk is None:
                    break
                data = encode(chunk)
                if data:
                    yield data
        except Exception:
            logger.exception("synthesis aborted mid-stream")
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(iterator.close)

    return body()
