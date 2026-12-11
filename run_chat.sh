#!/bin/sh
# Serves chat_web/ on http://localhost:8000 and opens it (Ollama must be running).
# A local server is needed: Ollama rejects requests from pages opened as file://
cd "$(dirname "$0")/chat_web" || exit 1
(sleep 1 && python3 -m webbrowser "http://localhost:8000" >/dev/null) &
echo "Chat at http://localhost:8000  (Ctrl+C to stop)"
python3 -m http.server 8000 --bind 127.0.0.1
