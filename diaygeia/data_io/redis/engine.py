import redis
import os


def create_redis_engine(logger):
    # Connect only to the configured host: REDIS_HOST (docker-compose sets "redis";
    # the default "localhost" is for running outside Docker). If it can't be used,
    # stop with a clear error instead of trying another host with the same password.
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_password = os.getenv("REDIS_PASSWORD") or None

    try:
        engine = redis.StrictRedis(host=redis_host, port=redis_port, password=redis_password, db=0)
        # Test connection
        engine.ping()
        logger.info(f"Redis engine created successfully at {redis_host}:{redis_port}")
        return engine
    except Exception as e:
        logger.error(f"Could not connect to Redis at {redis_host}:{redis_port} ({e}). "
                     "Check REDIS_HOST, REDIS_PORT and REDIS_PASSWORD.")
        raise
