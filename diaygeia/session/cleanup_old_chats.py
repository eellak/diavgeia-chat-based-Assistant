"""One-off cleanup when upgrading from a version older than October 2026.

Older versions kept each chat in Redis under the bare session id, with no expiry. The
current app keeps chats under ``session:<uuid>`` keys that expire after 24 h, and never
reads or removes the old ones. This counts them and, with ``--delete``, removes them.

A key counts as an old chat only if all of these hold, so keys that belong to other
applications sharing the same Redis are never touched:
  * it is not a current ``session:<uuid>`` key;
  * it has no expiry;
  * its value is a zlib-compressed JSON conversation with exactly this app's columns
    (user, utterance, time).

Run it in the app container, which has the Redis settings:
    docker compose exec streamlit python -m diaygeia.session.cleanup_old_chats            # count
    docker compose exec streamlit python -m diaygeia.session.cleanup_old_chats --delete   # delete
"""
import argparse
import json
import logging
import zlib

from diaygeia.data_io.redis.engine import create_redis_engine
from diaygeia.domain import Conversation
from diaygeia.session.manage_session import SESSION_KEY_PREFIX, _session_key


def _is_current_key(key: str) -> bool:
    if not key.startswith(SESSION_KEY_PREFIX):
        return False
    try:
        return _session_key(key[len(SESSION_KEY_PREFIX):]) == key
    except ValueError:
        return False


def is_old_chat(engine, key: bytes) -> bool:
    """True only for a chat stored by an older version of this app (see above)."""
    if _is_current_key(key.decode("utf-8", "replace")):
        return False
    if engine.ttl(key) != -1 or engine.type(key) != b"string":
        return False
    try:
        chat = json.loads(zlib.decompress(engine.get(key)))
    except Exception:  # not zlib-compressed JSON: not one of ours
        return False
    return (isinstance(chat, dict)
            and set(chat) == set(Conversation.column_names)
            and all(isinstance(column, dict) for column in chat.values()))


def main():
    parser = argparse.ArgumentParser(
        description="Count, or with --delete remove, chats left in Redis by older versions.")
    parser.add_argument("--delete", action="store_true",
                        help="delete the old chats (without it, they are only counted)")
    args = parser.parse_args()

    engine = create_redis_engine(logging.getLogger(__name__))
    scanned, old = 0, []
    for key in engine.scan_iter(count=1000):
        scanned += 1
        if is_old_chat(engine, key):
            old.append(key)

    if args.delete:
        for key in old:
            engine.delete(key)
        print(f"Scanned {scanned} keys: deleted {len(old)} old chat(s).")
    else:
        print(f"Scanned {scanned} keys: found {len(old)} old chat(s). "
              "Run again with --delete to remove them.")


if __name__ == "__main__":
    main()
