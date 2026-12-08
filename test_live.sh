#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

echo "1. Testing POST ${BASE_URL}/api/chat"
curl -fsS -X POST "${BASE_URL}/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"user":"curl_test","history":[],"message":"Hi, my name is Taylor and I enjoy hiking."}'
echo ""

echo "2. Testing POST ${BASE_URL}/api/image"
IMAGE_RESP=$(curl -fsS -X POST "${BASE_URL}/api/image" \
  -H "Content-Type: application/json" \
  -d '{"user":"curl_test","prompt":"a minimalist mountain sunrise"}')
echo "${IMAGE_RESP}"

IMAGE_URL=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["url"])' "${IMAGE_RESP}")
echo "3. Verifying GET ${BASE_URL}${IMAGE_URL}"
curl -fsS -I "${BASE_URL}${IMAGE_URL}" | head -n 5
