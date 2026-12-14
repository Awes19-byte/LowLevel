#!/usr/bin/env python3
"""Local bridge for the course's chat bubble: answers questions with Claude via your Claude Code subscription.

    python3 course_chat_server.py          # then open llm-inference-course.html and click the bubble (bottom right)

How it stays cheap and safe:
  * Each question runs `claude -p` with ALL tools disabled (--tools ""), no MCP servers, and a short tutor system
    prompt instead of Claude Code's default one, from an empty working directory (no CLAUDE.md is loaded).
  * The page sends the section you are in (with markers for what is on your screen, the live state of on-screen
    figures and any text you selected). A section's text goes once per conversation; follow-ups resume the same
    Claude session and only send your new position, so earlier context is not re-sent (and it is prompt-cached).
  * It listens on 127.0.0.1 only and accepts requests only from file:// pages or localhost origins.
No API key is used: `claude` must be logged in with your subscription (run `claude` once and /login if needed).
Options: COURSE_CHAT_PORT (default 8765), COURSE_CHAT_EFFORT (e.g. low|medium|high; default: Claude Code's default).
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

PORT = int(os.environ.get('COURSE_CHAT_PORT', '8765'))
EFFORT = os.environ.get('COURSE_CHAT_EFFORT', '')
WORKDIR = pathlib.Path.home() / '.cache' / 'llm-course-chat'   # empty dir: no project context, own session list
MODELS = {'haiku', 'sonnet', 'opus'}
MAX_CONTEXT_CHARS = 100_000                                     # hard cap on what the page may attach
SYSTEM = (
    "You are a concise, expert tutor inside an interactive course on LLM inference and pre-training performance "
    "engineering. The learner is preparing for a Senior Performance Engineer (pre-training efficiency) interview at "
    "Aleph Alpha Research (NVIDIA B200 clusters, a TorchTitan-based stack, the Kolibri-1 MoE model).\n"
    "Messages may start with COURSE CONTEXT telling you exactly where the learner is:\n"
    "- WHERE: track › lesson › § section they are in; LESSON OUTLINE: the lesson's sections (sent once per lesson).\n"
    "- SECTION TEXT: the full section they are reading. ⟦ON SCREEN ▼⟧ … ⟦ON SCREEN ▲⟧ marks the part visible on their "
    "screen. [Figure: …] lines describe figures; 'Drill:' items are interview questions with the course's model answer "
    "(if marked collapsed, the learner may not have read it: do not volunteer it unless asked). A section's text is sent "
    "only once per conversation; later messages say it was already given and add ON SCREEN NOW with their new position.\n"
    "- LIVE FIGURE STATE: what the on-screen interactive figures show right now (animation step and caption, slider and "
    "selector values, readouts, labels drawn).\n"
    "- SELECTED TEXT: text the learner highlighted.\n"
    "Resolve 'this', 'here', 'the figure', 'this number' to the selected text first, then to what is on screen, then to "
    "the section. Ground your answer in the course text and stay consistent with its numbers and conventions; if it does "
    "not cover the question, answer from your own knowledge and say so briefly. Be precise with numbers and units and "
    "show short arithmetic when it helps. Default to compact answers (under ~250 words) unless asked to go deeper. Do not "
    "repeat the context back. Use Markdown: short paragraphs, lists, `inline code`, fenced code blocks with a language."
)


def ask_claude(question: str, context: str, model: str, session: str | None) -> dict:
    prompt = question if not context else f"COURSE CONTEXT\n{context}\n\nQUESTION\n{question}"
    cmd = ['claude', '-p', prompt, '--output-format', 'json', '--tools', '', '--strict-mcp-config',
           '--system-prompt', SYSTEM, '--model', model]
    if EFFORT:
        cmd += ['--effort', EFFORT]
    if session:
        cmd += ['--resume', session]
    proc = subprocess.run(cmd, cwd=WORKDIR, capture_output=True, text=True, timeout=600)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError((proc.stderr or proc.stdout or 'no output from claude').strip()[:600])
    if out.get('is_error'):
        raise RuntimeError(str(out.get('result') or 'claude reported an error')[:600])
    u = out.get('usage') or {}
    return {'answer': out.get('result', ''), 'session_id': out.get('session_id'),
            'usage': {'input': u.get('input_tokens', 0), 'cache_write': u.get('cache_creation_input_tokens', 0),
                      'cache_read': u.get('cache_read_input_tokens', 0), 'output': u.get('output_tokens', 0)}}


class Handler(BaseHTTPRequestHandler):
    server_version = 'CourseChat/1.0'

    def _origin_ok(self) -> str | None:
        origin = self.headers.get('Origin')
        if origin is None or origin == 'null':
            return origin or 'null'
        host = urlparse(origin).hostname
        return origin if host in ('localhost', '127.0.0.1') else None

    def _send(self, code: int, body: dict, origin: str | None):
        data = json.dumps(body).encode()
        self.send_response(code)
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Vary', 'Origin')
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        origin = self._origin_ok()
        self.send_response(204 if origin else 403)
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Access-Control-Max-Age', '600')
        self.end_headers()

    def do_GET(self):
        origin = self._origin_ok()
        if self.path.rstrip('/') == '/health':
            return self._send(200, {'ok': True, 'claude': bool(shutil.which('claude'))}, origin)
        self._send(404, {'error': 'not found'}, origin)

    def do_POST(self):
        origin = self._origin_ok()
        if not origin:
            return self._send(403, {'error': 'origin not allowed'}, None)
        if self.path.rstrip('/') != '/ask':
            return self._send(404, {'error': 'not found'}, origin)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            req = json.loads(self.rfile.read(min(n, 1_000_000)) or b'{}')
            question = str(req.get('question', '')).strip()
            if not question:
                return self._send(400, {'error': 'empty question'}, origin)
            context = str(req.get('context') or '')[:MAX_CONTEXT_CHARS]
            model = req.get('model') if req.get('model') in MODELS else 'sonnet'
            session = req.get('session_id') or None
            res = ask_claude(question, context, model, session)
            sys.stderr.write(f"[chat] {model} in={res['usage']['input']} cache_read={res['usage']['cache_read']} "
                             f"cache_write={res['usage']['cache_write']} out={res['usage']['output']}\n")
            self._send(200, res, origin)
        except subprocess.TimeoutExpired:
            self._send(504, {'error': 'Claude took too long (10 min timeout).'}, origin)
        except Exception as e:  # noqa: BLE001 - surface any failure to the chat panel
            self._send(500, {'error': str(e)}, origin)

    def log_message(self, fmt, *args):
        pass


def main():
    if not shutil.which('claude'):
        sys.exit('The `claude` CLI was not found on PATH. Install Claude Code and log in with your subscription.')
    WORKDIR.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'Course chat bridge on http://127.0.0.1:{PORT} (Claude Code subscription, tools disabled). Ctrl+C to stop.')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
