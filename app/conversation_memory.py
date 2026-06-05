import json
from datetime import datetime, timezone

import redis

from app.config import REDIS_HOST, REDIS_PORT
from app.logging_config import setup_logger


logger = setup_logger(__name__)


class ConversationMemory:
    """
    Stores and retrieves conversation history from Redis.
    """

    def __init__(self):
        logger.info("Initializing Redis conversation memory...")
        logger.info(f"Redis host: {REDIS_HOST}")
        logger.info(f"Redis port: {REDIS_PORT}")

        self.redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )

        try:
            self.redis_client.ping()
            logger.info("Redis connection successful.")
        except redis.exceptions.RedisError as error:
            logger.error("Redis connection failed.")
            logger.error("Make sure Redis/Memurai is running.")
            raise error

    def _get_key(self, session_id: str) -> str:
        return f"conversation:{session_id}"

    def save_qa(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
    ) -> None:
        """
        Save question, answer, and sources in Redis.
        """

        logger.info("Saving question and answer to Redis...")

        key = self._get_key(session_id)

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "answer": answer,
            "sources": sources or [],
        }

        record_json = json.dumps(record)

        self.redis_client.rpush(key, record_json)

        logger.info(f"Saved Q&A to Redis key: {key}")
        logger.info(f"Current conversation length: {self.redis_client.llen(key)}")

    def get_history(self, session_id: str, limit: int = 5) -> list[dict]:
        """
        Get recent conversation history from Redis.
        """

        logger.info("Fetching conversation history from Redis...")

        key = self._get_key(session_id)

        records = self.redis_client.lrange(key, -limit, -1)

        history = [json.loads(record) for record in records]

        logger.info(f"Fetched {len(history)} conversation records from Redis key: {key}")

        return history

    def clear_history(self, session_id: str) -> None:
        """
        Clear history for one session.
        """

        key = self._get_key(session_id)
        self.redis_client.delete(key)

        logger.info(f"Cleared Redis conversation history for key: {key}")


if __name__ == "__main__":
    memory = ConversationMemory()

    session_id = "student_1"

    memory.save_qa(
        session_id=session_id,
        question="What is pure risk?",
        answer="Pure risk means there is a chance of loss or no loss, but no chance of gain.",
        sources=[],
    )

    history = memory.get_history(session_id=session_id)

    print(history)