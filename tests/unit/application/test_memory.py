from unittest.mock import MagicMock
from uuid import uuid4

from dental_rag.application.memory import RedisChatMemory


def test_memory_expires_limits_and_clears_one_conversation() -> None:
    redis = MagicMock()
    memory = RedisChatMemory(redis, 120)
    conversation = str(uuid4())
    key = f"dental-rag:chat:v1:{conversation}"
    redis.lrange.return_value = [b"first", "second"]
    assert memory.recent(conversation) == ("first", "second")
    redis.lrange.assert_called_once_with(key, -4, -1)
    memory.remember(conversation, "third")
    transaction = redis.pipeline.return_value.__enter__.return_value
    transaction.rpush.assert_called_once_with(key, "third")
    transaction.ltrim.assert_called_once_with(key, -4, -1)
    transaction.expire.assert_called_once_with(key, 120)
    transaction.execute.assert_called_once()
    memory.clear(conversation)
    redis.delete.assert_called_once_with(key)


def test_invalid_conversation_never_accesses_redis() -> None:
    redis = MagicMock()
    memory = RedisChatMemory(redis, 120)
    assert memory.recent("invalid") == ()
    memory.remember("invalid", "test")
    memory.clear("invalid")
    assert not redis.mock_calls
