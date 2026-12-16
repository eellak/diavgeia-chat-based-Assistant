#!/usr/bin/env bash
# One-shot Elasticsearch setup, run by the `setup` service in docker-compose.yml each
# time the stack starts (every step is idempotent):
#   1. give Kibana's built-in `kibana_system` user its password (KIBANA_PASSWORD);
#   2. create the user `diaygeia_app` — read-only on the `diaygeia` index — for the app;
#   3. create the user `diaygeia_loader` — may create and fill only that index — for the
#      loading scripts.
# Passwords come from the environment. curl gets them on stdin and through a file
# descriptor, never as command-line arguments (which other local users can see in `ps`).
set -euo pipefail

ES_URL="http://elasticsearch:9200"
INDEX="diaygeia"
TRIES=60    # wait at most 60 × 5 s = 5 minutes for Elasticsearch

# The passwords go into JSON and into curl's config: refuse characters that would need
# escaping there (openssl rand -hex 24, as in .env.example, is always fine).
bad='["\[:space:][:cntrl:]]'
for var in ELASTIC_PASSWORD KIBANA_PASSWORD ES_APP_PASSWORD ES_LOADER_PASSWORD; do
  if [[ -z "${!var:-}" || "${!var}" =~ $bad ]]; then
    echo "setup: $var is empty or contains quotes, backslashes or spaces (see .env.example)" >&2
    exit 1
  fi
done

# es METHOD PATH JSON — call Elasticsearch as the `elastic` user.
es() {
  curl -sS --fail-with-body -X "$1" "$ES_URL$2" -H "Content-Type: application/json" \
       -K - --data-binary @/dev/fd/3 \
       3<<<"$3" <<<"user = \"elastic:${ELASTIC_PASSWORD}\""
}

echo "setup: waiting for Elasticsearch..."
for ((i = 1; ; i++)); do
  if es POST /_security/user/kibana_system/_password \
       "{\"password\":\"${KIBANA_PASSWORD}\"}" >/dev/null 2>&1; then
    break
  fi
  if (( i >= TRIES )); then
    echo "setup: Elasticsearch did not answer after $TRIES attempts — giving up" >&2
    exit 1
  fi
  sleep 5
done
echo "setup: kibana_system password set"

es PUT /_security/role/diaygeia_read \
  "{\"indices\":[{\"names\":[\"$INDEX\"],\"privileges\":[\"read\"]}]}"; echo
es PUT /_security/role/diaygeia_load \
  "{\"cluster\":[\"monitor\"],\"indices\":[{\"names\":[\"$INDEX\"],\"privileges\":[\"create_index\",\"delete_index\",\"write\",\"read\",\"view_index_metadata\",\"maintenance\"]}]}"; echo
es PUT /_security/user/diaygeia_app \
  "{\"password\":\"${ES_APP_PASSWORD}\",\"roles\":[\"diaygeia_read\"]}"; echo
es PUT /_security/user/diaygeia_loader \
  "{\"password\":\"${ES_LOADER_PASSWORD}\",\"roles\":[\"diaygeia_load\"]}"; echo
echo "setup: users diaygeia_app (read-only) and diaygeia_loader (index '$INDEX' only) are ready"
