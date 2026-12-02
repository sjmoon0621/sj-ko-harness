"""SQLite 영구 저장소 — 대화·메시지·도구·요청 상태·설정의 원본."""
import json
import os
import re
import sqlite3
import threading
import time
import uuid


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS conversations(
  id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
  context_start_id INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  request_id TEXT, role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
  content TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'completed', meta_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id,id);
CREATE TABLE IF NOT EXISTS requests(
  id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  user_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  assistant_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  status TEXT NOT NULL, error TEXT, prompt_tokens INTEGER, gen_tokens INTEGER, sec REAL,
  created_at REAL NOT NULL, started_at REAL, finished_at REAL
);
CREATE INDEX IF NOT EXISTS requests_conversation ON requests(conversation_id,created_at);
CREATE TABLE IF NOT EXISTS tool_results(
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL REFERENCES requests(id) ON DELETE CASCADE,
  name TEXT NOT NULL, arg TEXT, result_json TEXT NOT NULL, position INTEGER NOT NULL, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tools_request ON tool_results(request_id,position);
CREATE TABLE IF NOT EXISTS settings(
  key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback(
  request_id TEXT PRIMARY KEY REFERENCES requests(id) ON DELETE CASCADE,
  verdict TEXT NOT NULL CHECK(verdict IN ('ok','route','retrieval','read')),
  expected_tool TEXT CHECK(expected_tool IS NULL OR expected_tool IN ('calc','clock','search','memo','schedule','none')),
  note TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL
);
PRAGMA user_version=3;
"""

# 답변 판정. 어느 단계에서 틀렸는지를 가른다 — 라우팅(도구 선택) · 검색(지문) · 읽기(지문은 맞는데 답이 틀림).
VERDICTS = ('ok', 'route', 'retrieval', 'read')
EXPECTED_TOOLS = ('calc', 'clock', 'search', 'memo', 'schedule', 'none')


def feedback_rows(db):
    """판정된 답 전부 — 질문·도구 호출·결과·답·판단·판정. 분류기 학습·평가셋의 원천.

    Store를 열면 진행 중 요청을 interrupted로 바꾸므로, 서버가 도는 중에 내보낼 때는
    읽기 전용 연결(row_factory=sqlite3.Row)을 넘겨 쓴다.
    """
    rows = db.execute(
        'SELECT f.*, r.conversation_id, r.created_at asked_at, u.content q, a.content answer, a.meta_json '
        'FROM feedback f JOIN requests r ON r.id=f.request_id '
        'JOIN messages u ON u.id=r.user_message_id JOIN messages a ON a.id=r.assistant_message_id '
        'ORDER BY r.created_at').fetchall()
    tools = db.execute(
        'SELECT request_id,name,arg,result_json FROM tool_results '
        'WHERE request_id IN (SELECT request_id FROM feedback) ORDER BY request_id,position').fetchall()
    by_request = {}
    for t in tools:
        by_request.setdefault(t['request_id'], dict(name=t['name'], arg=t['arg'] or '',
                                                    result=json.loads(t['result_json'])))
    out = []
    for r in rows:
        meta = json.loads(r['meta_json'] or '{}')
        out.append(dict(request_id=r['request_id'], conversation_id=r['conversation_id'], asked_at=r['asked_at'],
                        q=r['q'], tool=by_request.get(r['request_id']), answer=r['answer'],
                        ckpt=meta.get('ckpt'), mode=meta.get('mode'), decision=meta.get('decision'),
                        verdict=r['verdict'], expected_tool=r['expected_tool'], note=r['note'],
                        judged_at=r['updated_at']))
    return out


class Store:
    def __init__(self, path, defaults=None):
        self.path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.execute('PRAGMA journal_mode=WAL')
            prev_ver = self.db.execute('PRAGMA user_version').fetchone()[0]
            has_fb = self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'").fetchone()
            self.db.executescript(SCHEMA)
            if prev_ver < 3 and has_fb:
                self.db.executescript("""
                    PRAGMA foreign_keys=OFF;
                    CREATE TABLE feedback_v3(
                      request_id TEXT PRIMARY KEY REFERENCES requests(id) ON DELETE CASCADE,
                      verdict TEXT NOT NULL CHECK(verdict IN ('ok','route','retrieval','read')),
                      expected_tool TEXT CHECK(expected_tool IS NULL OR expected_tool IN ('calc','clock','search','memo','schedule','none')),
                      note TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL
                    );
                    INSERT INTO feedback_v3 SELECT request_id,verdict,expected_tool,note,created_at,updated_at FROM feedback;
                    DROP TABLE feedback;
                    ALTER TABLE feedback_v3 RENAME TO feedback;
                    PRAGMA foreign_keys=ON;
                    PRAGMA user_version=3;
                """)
            now = time.time()
            self.db.execute("UPDATE requests SET status='interrupted', error=COALESCE(error,'앱이 종료됨'), finished_at=? WHERE status IN ('queued','running','cancelling')", (now,))
            self.db.execute("UPDATE messages SET status='interrupted', updated_at=? WHERE role='assistant' AND status IN ('pending','running')", (now,))
            for key, value in (defaults or {}).items():
                self.db.execute('INSERT OR IGNORE INTO settings(key,value_json,updated_at) VALUES(?,?,?)',
                                (key, json.dumps(value, ensure_ascii=False), now))
            self.db.commit()

    def close(self):
        with self.lock:
            self.db.close()

    def setting(self, key, default=None):
        with self.lock:
            row = self.db.execute('SELECT value_json FROM settings WHERE key=?', (key,)).fetchone()
        return json.loads(row['value_json']) if row else default

    def settings(self):
        with self.lock:
            rows = self.db.execute('SELECT key,value_json FROM settings').fetchall()
        return {r['key']: json.loads(r['value_json']) for r in rows}

    def set_settings(self, values):
        now = time.time()
        with self.lock:
            self.db.executemany(
                'INSERT INTO settings(key,value_json,updated_at) VALUES(?,?,?) '
                'ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at',
                [(k, json.dumps(v, ensure_ascii=False), now) for k, v in values.items()])
            self.db.commit()

    def create_conversation(self, conversation_id=None, title='새 대화'):
        cid, now = str(conversation_id or uuid.uuid4()), time.time()
        with self.lock:
            self.db.execute('INSERT OR IGNORE INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)',
                            (cid, title or '새 대화', now, now))
            self.db.commit()
        return self.conversation(cid)

    def has_conversation(self, conversation_id):
        with self.lock:
            return self.db.execute('SELECT 1 FROM conversations WHERE id=?', (str(conversation_id),)).fetchone() is not None

    def list_conversations(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT c.*, (SELECT content FROM messages m WHERE m.conversation_id=c.id AND m.role='user' ORDER BY id DESC LIMIT 1) preview "
                'FROM conversations c ORDER BY updated_at DESC').fetchall()
        return [dict(id=r['id'], title=r['title'], created_at=r['created_at'], updated_at=r['updated_at'],
                     preview=r['preview'] or '') for r in rows]

    def rename_conversation(self, conversation_id, title):
        title = str(title).strip()[:120]
        if not title:
            raise ValueError('제목이 비었다')
        with self.lock:
            cur = self.db.execute('UPDATE conversations SET title=?,updated_at=? WHERE id=?',
                                  (title, time.time(), str(conversation_id)))
            self.db.commit()
        if not cur.rowcount:
            raise KeyError('대화가 없다')

    def resolve_conversation(self, reference):
        """ID를 우선하고, 제목은 정확히 하나가 일치할 때만 선택한다."""
        reference = str(reference).strip()
        if not reference:
            raise ValueError('대화 제목이나 ID가 필요하다')
        with self.lock:
            row = self.db.execute('SELECT id FROM conversations WHERE id=?', (reference,)).fetchone()
            if row:
                return row['id']
            rows = self.db.execute('SELECT id FROM conversations WHERE title=? ORDER BY updated_at DESC',
                                   (reference,)).fetchall()
        if not rows:
            raise ValueError('일치하는 대화가 없다: ' + reference)
        if len(rows) > 1:
            raise ValueError('같은 제목의 대화가 여러 개다. 대화 ID를 입력해 주세요')
        return rows[0]['id']

    def delete_conversation(self, conversation_id):
        cid = str(conversation_id)
        with self.lock:
            active = [r['id'] for r in self.db.execute(
                "SELECT id FROM requests WHERE conversation_id=? AND status IN ('queued','running','cancelling')", (cid,))]
            self.db.execute('DELETE FROM conversations WHERE id=?', (cid,))
            self.db.commit()
        return active

    def add_system(self, conversation_id, text):
        cid, now = str(conversation_id), time.time()
        self.create_conversation(cid)
        with self.lock:
            self.db.execute("INSERT INTO messages(conversation_id,role,content,status,created_at,updated_at) VALUES(?,'system',?,'completed',?,?)",
                            (cid, str(text), now, now))
            self.db.execute('UPDATE conversations SET updated_at=? WHERE id=?', (now, cid))
            self.db.commit()

    def clear_context(self, conversation_id):
        cid = str(conversation_id)
        with self.lock:
            row = self.db.execute('SELECT COALESCE(MAX(id),0)+1 n FROM messages WHERE conversation_id=?', (cid,)).fetchone()
            self.db.execute('UPDATE conversations SET context_start_id=?,updated_at=? WHERE id=?',
                            (row['n'], time.time(), cid))
            self.db.commit()

    def clear_conversation(self, conversation_id):
        """대화 행과 제목은 유지하고 그 안의 메시지·요청·도구 결과를 모두 지운다."""
        cid, now = str(conversation_id), time.time()
        with self.lock:
            with self.db:
                active = [r['id'] for r in self.db.execute(
                    "SELECT id FROM requests WHERE conversation_id=? AND status IN ('queued','running','cancelling')",
                    (cid,))]
                # messages 삭제가 requests를, requests 삭제가 tool_results를 cascade한다.
                self.db.execute('DELETE FROM messages WHERE conversation_id=?', (cid,))
                cur = self.db.execute(
                    'UPDATE conversations SET context_start_id=0,updated_at=? WHERE id=?', (now, cid))
        if not cur.rowcount:
            raise KeyError('대화가 없다')
        return active

    def start_request(self, conversation_id, request_id, text):
        cid, rid, now = str(conversation_id), str(request_id), time.time()
        if not text:
            raise ValueError('메시지가 비었다')
        with self.lock:
            with self.db:
                if self.db.execute('SELECT 1 FROM requests WHERE id=?', (rid,)).fetchone():
                    raise ValueError('이미 사용한 request_id다')
                row = self.db.execute('SELECT title FROM conversations WHERE id=?', (cid,)).fetchone()
                if row is None:
                    self.db.execute('INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)',
                                    (cid, text[:40], now, now))
                title = (row['title'] if row else '') or '새 대화'
                u = self.db.execute("INSERT INTO messages(conversation_id,request_id,role,content,status,created_at,updated_at) VALUES(?,?,'user',?,'completed',?,?)",
                                    (cid, rid, text, now, now)).lastrowid
                a = self.db.execute("INSERT INTO messages(conversation_id,request_id,role,content,status,created_at,updated_at) VALUES(?,?,'assistant','','pending',?,?)",
                                    (cid, rid, now, now)).lastrowid
                self.db.execute("INSERT INTO requests(id,conversation_id,user_message_id,assistant_message_id,status,created_at) VALUES(?,?,?,?, 'queued',?)",
                                (rid, cid, u, a, now))
                if title in ('새 대화', '새 채팅'):
                    self.db.execute('UPDATE conversations SET title=?,updated_at=? WHERE id=?', (text[:40], now, cid))
                else:
                    self.db.execute('UPDATE conversations SET updated_at=? WHERE id=?', (now, cid))
        return rid

    def set_running(self, request_id):
        now = time.time()
        with self.lock:
            self.db.execute("UPDATE requests SET status='running',started_at=? WHERE id=? AND status='queued'", (now, request_id))
            self.db.execute("UPDATE messages SET status='running',updated_at=? WHERE request_id=? AND role='assistant'", (now, request_id))
            self.db.commit()

    def add_tool(self, request_id, name, arg, result):
        with self.lock:
            row = self.db.execute('SELECT COALESCE(MAX(position),-1)+1 p FROM tool_results WHERE request_id=?', (request_id,)).fetchone()
            self.db.execute('INSERT INTO tool_results(request_id,name,arg,result_json,position,created_at) VALUES(?,?,?,?,?,?)',
                            (request_id, name, arg, json.dumps(result, ensure_ascii=False), row['p'], time.time()))
            self.db.commit()

    def update_text(self, request_id, text):
        with self.lock:
            self.db.execute("UPDATE messages SET content=?,updated_at=? WHERE request_id=? AND role='assistant'",
                            (text, time.time(), request_id))
            self.db.commit()

    def finish_request(self, request_id, status, text, error=None, meta=None):
        if status not in ('completed', 'interrupted', 'error'):
            raise ValueError('잘못된 요청 상태')
        now, meta = time.time(), dict(meta or {})
        if error:
            meta['error'] = str(error)
        with self.lock:
            self.db.execute("UPDATE messages SET content=?,status=?,meta_json=?,updated_at=? WHERE request_id=? AND role='assistant'",
                            (text, status, json.dumps(meta, ensure_ascii=False), now, request_id))
            self.db.execute('UPDATE requests SET status=?,error=?,prompt_tokens=?,gen_tokens=?,sec=?,finished_at=? WHERE id=?',
                            (status, error, meta.get('prompt_tokens'), meta.get('gen_tokens'), meta.get('sec'), now, request_id))
            self.db.execute('UPDATE conversations SET updated_at=? WHERE id=(SELECT conversation_id FROM requests WHERE id=?)',
                            (now, request_id))
            self.db.commit()

    def request_status(self, request_id):
        with self.lock:
            row = self.db.execute('SELECT status FROM requests WHERE id=?', (str(request_id),)).fetchone()
        return row['status'] if row else None

    def mark_cancelling(self, request_id):
        with self.lock:
            self.db.execute("UPDATE requests SET status='cancelling' WHERE id=? AND status IN ('queued','running')", (request_id,))
            self.db.commit()

    def context_turns(self, conversation_id):
        cid = str(conversation_id)
        with self.lock:
            row = self.db.execute('SELECT context_start_id FROM conversations WHERE id=?', (cid,)).fetchone()
            boundary = row['context_start_id'] if row else 0
            rows = self.db.execute(
                "SELECT u.content user_text,a.content assistant_text FROM requests r "
                'JOIN messages u ON u.id=r.user_message_id JOIN messages a ON a.id=r.assistant_message_id '
                "WHERE r.conversation_id=? AND r.status='completed' AND u.id>=? ORDER BY u.id", (cid, boundary)).fetchall()
        return [(role, text) for r in rows for role, text in (('user', r['user_text']), ('assistant', r['assistant_text']))]

    def context_records(self, conversation_id):
        """완료된 턴과 도구 호출 원문. Session이 현재 모델 토크나이저로 다시 인코딩한다."""
        cid = str(conversation_id)
        with self.lock:
            row = self.db.execute('SELECT context_start_id FROM conversations WHERE id=?', (cid,)).fetchone()
            boundary = row['context_start_id'] if row else 0
            rows = self.db.execute(
                "SELECT r.id request_id,u.content user_text,a.content assistant_text FROM requests r "
                'JOIN messages u ON u.id=r.user_message_id JOIN messages a ON a.id=r.assistant_message_id '
                "WHERE r.conversation_id=? AND r.status='completed' AND u.id>=? ORDER BY u.id", (cid, boundary)).fetchall()
            tools = self.db.execute(
                'SELECT request_id,name,arg,result_json FROM tool_results '
                "WHERE request_id IN (SELECT id FROM requests WHERE conversation_id=? AND status='completed') "
                'ORDER BY request_id,position', (cid,)).fetchall()
        by_request = {}
        for item in tools:
            by_request.setdefault(item['request_id'], dict(
                name=item['name'], arg=item['arg'] or '', result=json.loads(item['result_json'])))
        return [dict(user=item['user_text'], assistant=item['assistant_text'],
                     tool=by_request.get(item['request_id'])) for item in rows]

    def conversation(self, conversation_id):
        cid = str(conversation_id)
        with self.lock:
            conv = self.db.execute('SELECT * FROM conversations WHERE id=?', (cid,)).fetchone()
            if conv is None:
                return None
            rows = self.db.execute('SELECT * FROM messages WHERE conversation_id=? ORDER BY id', (cid,)).fetchall()
            tools = self.db.execute('SELECT * FROM tool_results WHERE request_id IN (SELECT id FROM requests WHERE conversation_id=?) ORDER BY request_id,position', (cid,)).fetchall()
            marks = {r['request_id']: self._feedback_dict(r) for r in self.db.execute(
                'SELECT * FROM feedback WHERE request_id IN (SELECT id FROM requests WHERE conversation_id=?)', (cid,))}
        by_request = {}
        for t in tools:
            by_request.setdefault(t['request_id'], []).append(dict(name=t['name'], arg=t['arg'], result=json.loads(t['result_json'])))
        items = []
        for r in rows:
            if r['role'] == 'user':
                items.append(dict(type='user', text=r['content'], status=r['status'], request_id=r['request_id']))
            elif r['role'] == 'system':
                items.append(dict(type='sys', text=r['content'], status=r['status']))
            else:
                meta = json.loads(r['meta_json'] or '{}')
                items.append(dict(type='bot', text=r['content'], status=r['status'], complete=r['status'] == 'completed',
                                  request_id=r['request_id'], tools=by_request.get(r['request_id'], []), meta=meta,
                                  feedback=marks.get(r['request_id'])))
        return dict(id=conv['id'], title=conv['title'], context_start_id=conv['context_start_id'], items=items)

    @staticmethod
    def _feedback_dict(row):
        return dict(verdict=row['verdict'], expected_tool=row['expected_tool'], note=row['note'],
                    updated_at=row['updated_at'])

    def set_feedback(self, request_id, verdict, expected_tool=None, note=''):
        """완료된 답에 판정을 남긴다. verdict=None이면 지운다. route는 정답 도구가 있어야 분류기 데이터가 된다."""
        rid = str(request_id or '')
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError('판정은 {} 중 하나여야 한다'.format('/'.join(VERDICTS)))
        if verdict == 'route':
            if expected_tool not in EXPECTED_TOOLS:
                raise ValueError('라우팅 판정에는 정답 도구({})가 필요하다'.format('/'.join(EXPECTED_TOOLS)))
        elif expected_tool is not None:
            raise ValueError('정답 도구는 라우팅 판정에만 쓴다')
        note = str(note or '')[:2000]
        now = time.time()
        with self.lock:
            row = self.db.execute('SELECT status FROM requests WHERE id=?', (rid,)).fetchone()
            if row is None:
                raise KeyError('요청이 없다')
            if row['status'] != 'completed':
                raise ValueError('완료된 답에만 판정을 남길 수 있다')
            if verdict is None:
                self.db.execute('DELETE FROM feedback WHERE request_id=?', (rid,))
            else:
                self.db.execute(
                    'INSERT INTO feedback(request_id,verdict,expected_tool,note,created_at,updated_at) VALUES(?,?,?,?,?,?) '
                    'ON CONFLICT(request_id) DO UPDATE SET verdict=excluded.verdict,expected_tool=excluded.expected_tool,'
                    'note=excluded.note,updated_at=excluded.updated_at', (rid, verdict, expected_tool, note, now, now))
            self.db.commit()
            saved = self.db.execute('SELECT * FROM feedback WHERE request_id=?', (rid,)).fetchone()
        return self._feedback_dict(saved) if saved else None

    def feedback_rows(self):
        with self.lock:
            return feedback_rows(self.db)

    def last_context(self, conversation_id):
        with self.lock:
            row = self.db.execute(
                "SELECT meta_json FROM messages WHERE conversation_id=? AND role='assistant' "
                "AND status='completed' ORDER BY id DESC LIMIT 1", (str(conversation_id),)).fetchone()
        if not row:
            return None
        meta = json.loads(row['meta_json'] or '{}')
        return meta.get('ctx')

    def export_conversation(self, conversation_id, format='md'):
        conversation = self.conversation(conversation_id)
        if conversation is None:
            raise KeyError('대화가 없다')
        fmt = str(format or 'md').lower()
        if fmt == 'markdown':
            fmt = 'md'
        if fmt not in ('md', 'json'):
            raise ValueError('/export 형식은 md 또는 json이어야 한다')
        safe = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', '-', conversation['title']).strip('. -') or 'conversation'
        raw = safe.encode('utf-8')[:180]
        while raw:
            try:
                safe = raw.decode('utf-8'); break
            except UnicodeDecodeError:
                raw = raw[:-1]
        safe = safe.rstrip('. -') or 'conversation'
        if fmt == 'json':
            content = json.dumps(conversation, ensure_ascii=False, indent=2) + '\n'
            return dict(format='json', filename=safe + '.json', mime='application/json', content=content)
        lines = ['# ' + conversation['title'], '']
        for item in conversation['items']:
            if item['type'] == 'user':
                lines += ['## 사용자', '', item.get('text') or '', '']
            elif item['type'] == 'bot':
                label = '어시스턴트'
                if item.get('status') == 'interrupted': label += ' (중단됨)'
                if item.get('status') == 'error': label += ' (오류)'
                lines += ['## ' + label, '', item.get('text') or '', '']
                for tool in item.get('tools') or []:
                    input_text = str(tool.get('arg') or '')
                    result_text = json.dumps(tool.get('result'), ensure_ascii=False, indent=2)
                    input_fence = '`' * max(3, max((len(x) for x in re.findall(r'`+', input_text)), default=0) + 1)
                    result_fence = '`' * max(3, max((len(x) for x in re.findall(r'`+', result_text)), default=0) + 1)
                    lines += ['### 도구: ' + str(tool.get('name') or ''), '',
                              '**입력**', '', input_fence + 'text', input_text, input_fence, '',
                              '**결과**', '', result_fence + 'json', result_text, result_fence, '']
            elif item['type'] == 'sys':
                lines += ['## 시스템', '', item.get('text') or '', '']
        return dict(format='md', filename=safe + '.md', mime='text/markdown',
                    content='\n'.join(lines).rstrip() + '\n')

    def import_local(self, conversations):
        if self.setting('local_import_done', False):
            return 0
        if not isinstance(conversations, list) or len(conversations) > 500:
            raise ValueError('가져올 대화 형식이 잘못됐다')
        for old in conversations:
            if not isinstance(old, dict) or not old.get('id') or not isinstance(old.get('items') or [], list):
                raise ValueError('가져올 대화 형식이 잘못됐다')
            int(old.get('contextStart') or 0)
            for item in old.get('items') or []:
                if not isinstance(item, dict) or not isinstance(item.get('tools') or [], list):
                    raise ValueError('가져올 메시지 형식이 잘못됐다')
                if any(not isinstance(tool, dict) for tool in item.get('tools') or []):
                    raise ValueError('가져올 도구 형식이 잘못됐다')
        imported, created = 0, []
        try:
            for old in conversations:
                if self.has_conversation(old['id']):
                    continue
                cid = str(old['id'])
                self.create_conversation(cid, str(old.get('title') or '새 대화')[:120])
                created.append(cid)
                boundary_index = int(old.get('contextStart') or 0)
                ids = []
                pending = None
                items = old.get('items') or []
                for i, item in enumerate(items):
                    if item.get('type') == 'user':
                        pending = str(item.get('text') or '')
                    elif item.get('type') == 'bot' and pending is not None:
                        rid = str(uuid.uuid4()); self.start_request(cid, rid, pending)
                        for tool in item.get('tools') or []:
                            self.add_tool(rid, str(tool.get('name') or 'tool'), tool.get('arg'), tool.get('result'))
                        status = 'completed' if item.get('complete') is True or (item.get('complete') is None and item.get('meta') and not str(item.get('meta')).startswith('오류:')) else 'interrupted'
                        self.finish_request(rid, status, str(item.get('text') or ''), meta={})
                        pending = None
                    elif item.get('type') == 'sys':
                        self.add_system(cid, str(item.get('text') or ''))
                    if i + 1 == boundary_index:
                        with self.lock:
                            row = self.db.execute('SELECT COALESCE(MAX(id),0)+1 n FROM messages WHERE conversation_id=?', (cid,)).fetchone()
                            ids.append(row['n'])
                if ids:
                    with self.lock:
                        self.db.execute('UPDATE conversations SET context_start_id=? WHERE id=?', (ids[-1], cid)); self.db.commit()
                imported += 1
        except Exception:
            for cid in created:
                self.delete_conversation(cid)
            raise
        self.set_settings({'local_import_done': True})
        return imported
