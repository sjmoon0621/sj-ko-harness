"""메모·일정 도구 (notes/38). 결과 문자열은 SFT 데이터(src/sft/make_extra_sft.py tool_jobs)와 같은 꼴이어야 한다.

모델은 사용자의 때 표현을 그대로 옮기고("다음 주 화요일 오후 3시"), 날짜 계산은 여기서 한다.
때를 못 읽거나 시각이 없으면 저장하지 않고 '날짜를 모르겠음'을 돌려준다 → 모델이 되묻는다. 지우기는 없다.
"""
import datetime
import re
import sqlite3
from contextlib import closing

WEEK = '월화수목금토일'
RANGES = ('오늘', '내일', '이번 주', '다음 주', '이번 달')
MAX_RESULT_CHARS = 300


def _clip(text, limit=MAX_RESULT_CHARS):
    if len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + '…'


def _date(expr, now):
    """(날짜, 남은 글) 또는 None. 날짜 표현이 없으면 (None, expr)."""
    today = now.date()
    for word, off in (('오늘', 0), ('내일', 1), ('모레', 2), ('글피', 3)):
        if expr.startswith(word):
            return today + datetime.timedelta(days=off), expr[len(word):]
    m = re.match(r'(\d{1,3})일\s*(?:뒤|후)', expr)
    if m:
        return today + datetime.timedelta(days=int(m[1])), expr[m.end():]
    m = re.match(r'(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?!\d)', expr)
    if m:
        try:
            d = datetime.date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
        return d, expr[m.end():]
    m = re.match(r'(?:(\d{4})년\s*)?(\d{1,2})월\s*(\d{1,2})일', expr)
    if m:
        year = int(m[1]) if m[1] else today.year
        try:
            d = datetime.date(year, int(m[2]), int(m[3]))
            if not m[1] and d < today:
                d = d.replace(year=year + 1)
        except ValueError:
            return None
        return d, expr[m.end():]
    m = re.match(r'(?:(이번|다음)\s*주\s*)?([월화수목금토일])요일', expr)
    if m:
        wd = WEEK.index(m[2])
        if m[1]:
            d = today - datetime.timedelta(days=today.weekday()) + datetime.timedelta(days=wd + (7 if m[1] == '다음' else 0))
        else:
            d = today + datetime.timedelta(days=(wd - today.weekday()) % 7)
        return d, expr[m.end():]
    return None, expr


def parse_when(expr, now):
    """때 표현 → datetime. 못 읽거나 시각이 없으면 None."""
    got = _date(expr.strip(), now)
    if got is None:
        return None
    d, rest = got
    m_named = re.fullmatch(r'\s*(정오|자정)(?:에)?\s*', rest)
    if m_named:
        h = 12 if m_named[1] == '정오' else 0
        return datetime.datetime.combine(d or now.date(), datetime.time(h, 0))
    m = re.fullmatch(r'\s*(오전|오후|아침|저녁|밤|새벽|낮)?\s*(\d{1,2})시(?:\s*(반)|\s*(\d{1,2})분)?(?:에)?\s*', rest)
    if not m:
        return None
    half, h, mi = m[1], int(m[2]), 30 if m[3] else int(m[4] or 0)
    if half in ('오후', '저녁', '밤', '낮') and h < 12 and not (half == '낮' and h >= 10):
        h += 12
    elif half in ('오전', '새벽', '밤') and h == 12:
        h = 0
    elif half is None and 1 <= h <= 6:          # 그냥 "3시"는 오후로 본다 — 바꾼 시각이 결과에 보인다
        h += 12
    if h > 23 or mi > 59:
        return None
    return datetime.datetime.combine(d or now.date(), datetime.time(h, mi))


def fmt_dt(d, short=False):
    head = '{:02d}-{:02d}'.format(d.month, d.day) if short else d.strftime('%Y-%m-%d')
    return '{} ({}) {:02d}:{:02d}'.format(head, WEEK[d.weekday()], d.hour, d.minute)


def range_of(text, now):
    """일정 목록 범위 → (시작, 끝) 또는 None."""
    day = datetime.timedelta(days=1)
    today = datetime.datetime.combine(now.date(), datetime.time())
    week = today - day * today.weekday()
    if text == '오늘':
        return today, today + day
    if text == '내일':
        return today + day, today + day * 2
    if text == '이번 주':
        return week, week + day * 7
    if text == '다음 주':
        return week + day * 7, week + day * 14
    if text == '이번 달':
        first = today.replace(day=1)
        return first, (first + day * 32).replace(day=1)
    got = _date(text, now)
    if got is None or got[0] is None or got[1].strip():
        return None
    start = datetime.datetime.combine(got[0], datetime.time())
    return start, start + day


class Organizer:
    def __init__(self, path, now=datetime.datetime.now):
        self.path, self.now = path, now
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS memos(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, created_at REAL NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, when_ts REAL NOT NULL, '
                       'text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL)')

    def _run(self, sql, args=()):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            cur = db.execute(sql, args)
            return cur.lastrowid, cur.fetchall()

    def __call__(self, name, arg):
        action, _, rest = arg.strip().partition(' ')
        rest = rest.strip()
        handler = getattr(self, '_{}_{}'.format(name, action), None) if re.fullmatch(r'[a-z]+', action) else None
        if name not in ('memo', 'schedule') or handler is None:
            raise ValueError('모르는 동작: {} {}'.format(name, action))
        return handler(rest)

    def _memo_rows(self, rows):
        if not rows:
            return '메모 없음'
        return _clip('\n'.join('#{} {} ({})'.format(i, t, datetime.datetime.fromtimestamp(ts).strftime('%m-%d'))
                               for i, t, ts in rows))

    def _memo_add(self, text):
        if not text:
            raise ValueError('메모 내용이 비었다')
        i, _ = self._run('INSERT INTO memos(text, created_at) VALUES(?,?)', (text, self.now().timestamp()))
        return _clip('저장함 #{} {}'.format(i, text))

    def _memo_find(self, word):
        if not word:
            raise ValueError('찾을 말이 비었다')
        return self._memo_rows(self._run('SELECT id,text,created_at FROM memos WHERE instr(text,?)>0 ORDER BY id DESC LIMIT 5', (word,))[1])

    def _memo_list(self, _):
        return self._memo_rows(self._run('SELECT id,text,created_at FROM memos ORDER BY id DESC LIMIT 5')[1])

    def _schedule_add(self, rest):
        when, sep, text = (x.strip() for x in rest.partition('|'))
        if not sep or not when or not text:
            raise ValueError('일정은 "때 | 할 일"이어야 한다')
        d = parse_when(when, self.now())
        if d is None:
            return _clip('날짜를 모르겠음: ' + when)
        i, _ = self._run('INSERT INTO events(when_ts, text, created_at) VALUES(?,?,?)', (d.timestamp(), text, self.now().timestamp()))
        return _clip('추가함 #{} {} {}'.format(i, fmt_dt(d), text))

    def _schedule_list(self, text):
        span = range_of(text or '이번 주', self.now())
        if span is None:
            return _clip('날짜를 모르겠음: ' + text)
        rows = self._run('SELECT id,when_ts,text FROM events WHERE done=0 AND when_ts>=? AND when_ts<? ORDER BY when_ts LIMIT 5',
                         (span[0].timestamp(), span[1].timestamp()))[1]
        if not rows:
            return '일정 없음'
        return _clip('\n'.join('#{} {} {}'.format(i, fmt_dt(datetime.datetime.fromtimestamp(ts), short=True), t)
                               for i, ts, t in rows))

    def _schedule_done(self, ref):
        m = re.fullmatch(r'#?(\d+)', ref)
        rows = self._run('SELECT text FROM events WHERE id=?', (int(m[1]),))[1] if m else []
        if not rows:
            return '일정 없음'
        self._run('UPDATE events SET done=1 WHERE id=?', (int(m[1]),))
        return _clip('완료 #{} {}'.format(m[1], rows[0][0]))

    # ── UI 전용 조회·완료 토글·삭제 (모델 도구에서는 호출 불가, notes/38) ──
    def list_memos(self, limit=100):
        rows = self._run('SELECT id,text,created_at FROM memos ORDER BY id DESC LIMIT ?', (int(limit),))[1]
        return [dict(id=i, text=t, created_at=ts,
                     date=datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M')) for i, t, ts in rows]

    def delete_memo(self, memo_id):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            cur = db.execute('DELETE FROM memos WHERE id=?', (int(memo_id),))
            return cur.rowcount > 0

    def list_events(self, include_done=True, limit=100):
        sql = 'SELECT id,when_ts,text,done,created_at FROM events '
        if not include_done:
            sql += 'WHERE done=0 '
        sql += 'ORDER BY done ASC, when_ts ASC LIMIT ?'
        rows = self._run(sql, (int(limit),))[1]
        return [dict(id=i, when_ts=wt, when=fmt_dt(datetime.datetime.fromtimestamp(wt)),
                     text=t, done=bool(done), created_at=ct) for i, wt, t, done, ct in rows]

    def set_event_done(self, event_id, done=True):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            cur = db.execute('UPDATE events SET done=? WHERE id=?', (1 if done else 0, int(event_id)))
            return cur.rowcount > 0

    def delete_event(self, event_id):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            cur = db.execute('DELETE FROM events WHERE id=?', (int(event_id),))
            return cur.rowcount > 0
