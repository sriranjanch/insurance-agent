import redis

# Connect to Redis running inside Docker
redis_client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)

# Save one test value
redis_client.set("student_name", "RAG Student")

# Read the value back
value = redis_client.get("student_name")

print("Value from Redis:", value)