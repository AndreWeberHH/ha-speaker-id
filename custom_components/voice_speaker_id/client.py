"""Client of the local comparison service."""

from typing import Any
from urllib.parse import quote

from aiohttp import ClientError, ClientSession, ClientTimeout

from .const import REQUEST_SECONDS


class SpeakerServiceError(Exception):
    """The service did not answer as expected."""


class SpeakerClient:
    """Talks to the app over the internal network."""

    def __init__(self, session: ClientSession, host: str, port: int, key: str) -> None:
        """Initialize."""
        self._session = session
        self._base = f"http://{host}:{port}"
        self._headers = {"Authorization": f"Bearer {key}"}

    async def _request(
        self, method: str, path: str, data: bytes | None = None
    ) -> dict[str, Any]:
        try:
            async with self._session.request(
                method,
                self._base + path,
                data=data,
                headers=self._headers,
                timeout=ClientTimeout(total=REQUEST_SECONDS),
            ) as response:
                if response.status != 200:
                    raise SpeakerServiceError(f"HTTP {response.status}")
                result = await response.json()
        except (ClientError, TimeoutError, ValueError) as err:
            raise SpeakerServiceError(type(err).__name__) from err
        if not isinstance(result, dict):
            raise SpeakerServiceError("unexpected answer")
        return result

    async def persons(self) -> dict[str, int]:
        """Return the known persons and their number of samples."""
        return (await self._request("GET", "/persons")).get("persons", {})

    async def quality(self) -> dict[str, Any]:
        """Return how well the stored samples separate."""
        return await self._request("GET", "/quality")

    async def identify(self, audio: bytes) -> dict[str, Any]:
        """Compare a voice."""
        return await self._request("POST", "/identify", audio)

    async def add_sample(self, person: str, audio: bytes) -> dict[str, Any]:
        """Store the voice print of a sample."""
        path = f"/persons/{quote(person, safe='')}/samples"
        return await self._request("POST", path, audio)

    async def remove(self, person: str) -> bool:
        """Delete a person."""
        result = await self._request("DELETE", f"/persons/{quote(person, safe='')}")
        return bool(result.get("removed"))

    async def rename(self, old: str, new: str) -> str:
        """Rename a person, return renamed, exists or not_found."""
        path = f"/persons/{quote(old, safe='')}/rename/{quote(new, safe='')}"
        return str((await self._request("POST", path)).get("result"))
