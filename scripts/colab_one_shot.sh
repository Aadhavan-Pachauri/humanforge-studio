#!/usr/bin/env bash
set -x
git clone https://github.com/Aadhavan-Pachauri/humanforge-studio.git /content/humanforge-studio 2>&1 | tail -1
cd /content/humanforge-studio
pip install -q fastapi uvicorn aiohttp python-multipart 2>&1 | tail -1
mkdir -p /content/humanforge-studio/logs
AGENT_TOKEN=hf-train-2027 python3 -m uvicorn scripts.agent_bridge:app --host 127.0.0.1 --port 8791 &
sleep 3
curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o /content/cf
chmod +x /content/cf
nohup /content/cf tunnel --url http://127.0.0.1:8791 --no-autoupdate > /content/tunnel.log 2>&1 &
sleep 8
AGENT_URL=$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' /content/tunnel.log | head -1)
echo ""
echo "=============================================="
echo "AGENT URL: $AGENT_URL"
echo "TOKEN: hf-train-2027"
echo "=============================================="
echo "Paste BOTH lines to the agent. Testing..."
curl -s --max-time 10 -H "X-Agent-Token: hf-train-2027" "$AGENT_URL/status" | python3 -c "import json,sys; d=json.load(sys.stdin); print('GPU:', d.get('gpu','?'), '| disk:', d.get('disk_free_gb','?'), 'GB free')"
echo "=============================================="
