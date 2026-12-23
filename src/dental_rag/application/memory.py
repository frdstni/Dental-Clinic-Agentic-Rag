import re

from redis import Redis

_CONVERSATION_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
_RECENT_QUESTIONS = 4


class RedisChatMemory:
    def __init__(self, client: Redis, ttl_seconds: int) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def _key(conversation_id: str) -> str | None:
        if _CONVERSATION_ID.fullmatch(conversation_id):
            return f"dental-rag:chat:v1:{conversation_id}"
        return None

    def recent(self, conversation_id: str) -> tuple[str, ...]:
        key = self._key(conversation_id)
        if key is None:
            return ()
        values = self.client.lrange(key, -_RECENT_QUESTIONS, -1)
        if not isinstance(values, list):
            raise TypeError("Chat memory requires a synchronous Redis client")
        return tuple(value.decode() if isinstance(value, bytes) else value for value in values)

    def remember(self, conversation_id: str, query: str) -> None:
        key = self._key(conversation_id)
        if key is None:
            return
        with self.client.pipeline() as transaction:
            transaction.rpush(key, query)
            transaction.ltrim(key, -_RECENT_QUESTIONS, -1)
            transaction.expire(key, self.ttl_seconds)
            transaction.execute()

    def clear(self, conversation_id: str) -> None:
        key = self._key(conversation_id)
        if key is not None:
            self.client.delete(key)
