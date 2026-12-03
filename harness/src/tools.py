"""도구 3종 — calc · clock · search — 와 하네스 라우터.

도구는 "호출이 짧고 정형 · 호출 여부가 문장에서 그대로 읽힘"을 기준으로 골랐다
(notes/24 §5). calc 결과는 300자 이내이고 search는 300자 조각으로 찾은 문단을 최대 1,000자까지
반환한다. 모델이 짊어지는 판단을 최소화하는 것이 원칙이라, 도구 SFT 전에는 라우터가 정규식으로
도구를 고르고 모델은 결과를 읽어 답만 한다.
"""
import ast
import datetime
import math
import operator
import os
import re

import _paths                                    # noqa: F401
from bm25 import BM25, query_terms, terms_of
from index import Passages, top_passages

# ── calc ─────────────────────────────────────────────────────────────
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
EXPR = re.compile(r'[\d\s.,+\-*/×÷^()]+')
_OPERATOR = re.compile(r'[+\-*/×÷^]')
_DATE = re.compile(r'^\d{4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2}$')
_PHONE = re.compile(r'^0\d{1,2}-\d{3,4}-\d{4}$')
_YEAR_RANGE = re.compile(r'^(?:1[0-9]|20)\d{2}-(?:1[0-9]|20)\d{2}$')
_HYPHEN_PAIR = re.compile(r'^\d+(?:\.\d+)?-\d+(?:\.\d+)?$')
_RANGE_SUFFIX = re.compile(
    r'^\s*(?:학년|반|층|호|명|개|원|살|세|분|초|시간|일|주|월|년|번|장|권|쪽|페이지|위|등|단계|시즌|화|회|(?:km|cm|mm|kg|mg|m|g)(?![a-zA-Z]))'
)
_KO_ARITH = re.compile(
    r'(?<!\d)(-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:더하기|빼기|곱하기|나누기)\s*-?\d+(?:,\d{3})*(?:\.\d+)?)+)'
)
_KO_OPS = (('더하기', '+'), ('빼기', '-'), ('곱하기', '*'), ('나누기', '/'))
MAX_EXPR_CHARS = 200
MAX_AST_DEPTH = 16
MAX_INT_BITS = 4096
MAX_RESULT_CHARS = 300


def _checked(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('숫자가 아닌 결과')
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise ValueError('중간값이 너무 크다')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('유한하지 않은 결과')
    return value


def _valid_expr(node):
    """실행하지 않고 산술 AST 형태만 확인한다. 실행 오류는 calc가 짧은 결과로 돌려준다."""
    if isinstance(node, ast.Expression):
        return _valid_expr(node.body)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _valid_expr(node.left) and _valid_expr(node.right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _valid_expr(node.operand)
    return False


def _ev(node, depth=0):
    if depth > MAX_AST_DEPTH:
        raise ValueError('식이 너무 깊다')
    if isinstance(node, ast.Expression):
        return _ev(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _checked(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _ev(node.left, depth + 1), _ev(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 64:
                raise ValueError('지수가 너무 크다')
            if isinstance(left, int) and isinstance(right, int) and right > 0 \
                    and left.bit_length() * right > MAX_INT_BITS:
                raise ValueError('중간값이 너무 크다')
        return _checked(_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _checked(_OPS[type(node.op)](_ev(node.operand, depth + 1)))
    raise ValueError('허용되지 않은 식')


def calc(expr):
    """산술식 → 결과 문자열. eval 대신 ast로 숫자·사칙·거듭제곱만 허용한다."""
    if len(expr) > MAX_EXPR_CHARS:
        return '계산 불가 (식이 너무 김)'
    e = expr.replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
    e = re.sub(r'\s+', '', e)
    try:
        v = _ev(ast.parse(e, mode='eval'))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as x:
        return '계산 불가 ({})'.format(x.__class__.__name__)
    if isinstance(v, (int, float)) and abs(v) > 1e30:        # (9^64)^64 같은 식 — 결과가 수천 자리면 문맥을 잡아먹는다
        return '계산 불가 (결과가 너무 큼)'
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    out = '{:,}'.format(v) if isinstance(v, int) else '{:,.6g}'.format(v)
    return out if len(out) <= MAX_RESULT_CHARS else '계산 불가 (결과가 너무 김)'


def find_expr(text):
    """문장 안의 산술식. 연산자가 있고 숫자가 둘 이상인 것만. 날짜·전화번호·연도/단위 범위는 제외한다."""
    best = None
    for m in EXPR.finditer(text):
        raw = m.group()
        s = raw.strip(' \t\r\n.,')
        if len(s) > MAX_EXPR_CHARS or _DATE.fullmatch(s) or _PHONE.fullmatch(s) or _YEAR_RANGE.fullmatch(s):
            continue
        if _HYPHEN_PAIR.fullmatch(s):
            tail = text[m.start() + raw.find(s) + len(s):]
            if _RANGE_SUFFIX.match(tail) and not re.search(r'계산|빼기|차이', text):
                continue
        if not (_OPERATOR.search(s) and len(re.findall(r'\d+(?:\.\d+)?', s)) >= 2):
            continue
        normalized = s.replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
        try:
            tree = ast.parse(normalized, mode='eval')
        except SyntaxError:
            continue
        if not _valid_expr(tree):
            continue
        if best is None or len(s) > len(best):
            best = s
    if best is not None:
        return best
    m = _KO_ARITH.search(text)
    if m:
        s = m.group(1)
        for word, sym in _KO_OPS:
            s = s.replace(word, sym)
        s = re.sub(r'\s+', '', s).replace(',', '')
        if len(s) <= MAX_EXPR_CHARS:
            try:
                if _valid_expr(ast.parse(s, mode='eval')):
                    return s
            except SyntaxError:
                pass
    return None


# ── clock ────────────────────────────────────────────────────────────
_WD = '월화수목금토일'
CLOCK_WORDS = re.compile(
    r'(?:지금|현재)(?:은|는)?\s*(?:시간|시각|날짜|몇\s*시|며칠|몇\s*일|무슨\s*요일|요일)'
    r'|오늘(?:은|이)?\s*(?:날짜|며칠|몇\s*일|무슨\s*요일|요일)'
    r'|(?:^|\s)몇\s*시(?:야|예요|에요|인가|지|\?|\s|$)'
)


def clock():
    n = datetime.datetime.now()
    return '{} ({}) {:02d}:{:02d}'.format(n.strftime('%Y-%m-%d'), _WD[n.weekday()], n.hour, n.minute)


# ── search ───────────────────────────────────────────────────────────
_SENT = re.compile(r'(?<=[.!?。])\s+|\n+')
_OVERVIEW_CUE = re.compile(
    r'누구|뭐(?:야|예요|에요|지|죠|냐|\?|$)|무엇|설명|정의|뜻|의미|개념|(?:이|)란(?:\s|\?|$)'
    r'|어떤\s*(?:사람|인물|곳|것|개념|나라|도시|동물|식물|현상|이론)'
)
_PAREN_QUAL = re.compile(r'\(([^)]+)\)\s*$')


def is_overview_query(q, title=''):
    """'누구야/뭐야/설명해줘' 같은 개요 질문이거나 질문 핵심어가 제목과 거의 같으면 True."""
    qt = set(query_terms(q))
    tt = set(terms_of(None, title)) if title else set()
    extra = qt - tt
    if not extra and qt:
        return True
    if _OVERVIEW_CUE.search(q):
        # 제목에 있는 낱말(또는 '도날드/도널드' 같은 표기 변형) 외 구체적 속성어가 거의 없으면 개요 질문
        return len(extra) <= 2
    return False


def homonym_penalty(q, title):
    """질문에 괄호 속 구분어('1948년'·'드라마' 등)가 없으면 동명이인·매체 문서 점수를 낮춘다."""
    m = _PAREN_QUAL.search(title or '')
    if not m:
        return 1.0
    qual = m.group(1)
    q_norm = re.sub(r'\s+', '', q).lower()
    for tok in re.findall(r'[가-힣]{2,}|[a-zA-Z]{2,}|\d{3,}', qual):
        if tok.lower() in q_norm:
            return 1.0
    return 0.72


def compress_passage(q, passage, keep=3):
    """질문과 겹치는 핵심 2-gram 수로 문장을 골라 원래 순서로 잇는다 (학습 없는 추출 압축)."""
    if not keep or keep <= 0:
        return passage
    sents = [s.strip() for s in _SENT.split(passage) if s.strip()]
    if len(sents) <= keep:
        return passage
    qt = set(query_terms(q))
    if not qt:
        return ' '.join(sents[:keep])
    top = sorted(range(len(sents)), key=lambda i: (-len(qt & set(terms_of(None, sents[i]))), i))[:keep]
    return ' '.join(sents[i] for i in sorted(top))


class Search:
    def __init__(self, d=None):
        d = d or _paths.config()['index_dir']
        if not os.path.exists(os.path.join(d, 'bm25_terms.json')):
            raise FileNotFoundError('색인이 없다: {} (harness/src/index.py로 만든다)'.format(d))
        self.index_dir = d
        self.bm, self.ps = BM25.load(d), Passages(d)
        self._title_to_doc = {}
        for di, title in enumerate(self.ps.titles):
            key = re.sub(r'\s+', '', title).lower()
            if len(key) >= 2 and key not in self._title_to_doc:
                self._title_to_doc[key] = di

    def close(self):
        self.ps.close()

    def title_matches(self, q):
        """질문 안에 정확히 등장하는 위키 제목의 문서 번호 목록 (긴 제목·괄호 없는 대표 문서 우선)."""
        words = [w for w in re.findall(r'[가-힣]+|[a-zA-Z]+|\d+', q)]
        cands = []
        for i in range(len(words)):
            acc = ''
            for j in range(i, min(i + 4, len(words))):
                acc += words[j]
                for form in (acc, re.sub(r'(?:에서|까지|부터|으로|은|는|이|가|을|를|의|와|과|에|로|도|만)$', '', acc)):
                    key = form.lower()
                    if len(key) >= 2 and key in self._title_to_doc:
                        di = self._title_to_doc[key]
                        primary = 0 if '(' in self.ps.titles[di] else 1
                        cands.append((len(key), primary, di))
        seen, out = set(), []
        for _, _, di in sorted(cands, key=lambda x: (-x[0], -x[1])):
            if di not in seen:
                seen.add(di)
                out.append(di)
        return out

    def doc_first_passage(self, d):
        import numpy as np
        lo, hi = np.searchsorted(self.ps.doc, [d, d + 1])
        return int(lo) if lo < hi else None

    def __call__(self, q, k=3):
        """[(title, text, score)] 상위 k."""
        terms = query_terms(q)
        raw = top_passages(self.bm, self.ps, terms, max(k * 4, 12))
        if not raw:
            return []
        exact = set(self.title_matches(q)[:2])
        scored = []
        for p, s in raw:
            d = int(self.ps.doc[p])
            title = self.ps.titles[d]
            adj = s * homonym_penalty(q, title)
            if d in exact and '(' not in title:
                adj *= 1.45
            scored.append((adj, p, d, s))
        scored.sort(key=lambda item: -item[0])
        out, seen_docs = [], set()
        for _, p, d, s in scored:
            if d in seen_docs:
                continue
            seen_docs.add(d)
            title = self.ps.titles[d]
            if is_overview_query(q, title):
                lead = self.doc_first_passage(d)
                if lead is not None:
                    p = lead
            t, x = self.ps[p]
            out.append((t, x, s))
            if len(out) == k:
                break
        return out


# ── 멀티턴 후속 질문 검색어 보완 ─────────────────────────────────────
_FOLLOWUP_PRONOUN = re.compile(
    r'(?:^|\s)(?:'
    r'그\s*(?:사람|인물|분|녀|것|곳|나라|도시|지역|영화|드라마|책|곡|노래|회사|기업|단체|사건|전쟁|시대|이론|작품|배우|가수|감독|선수|대통령|왕|장군|학자|작가|모델|제품)'
    r'|이\s*(?:사람|인물|분|것|곳|나라|도시|영화|책|사건|이론|작품)'
    r'|그녀의?|그의|그것|그게|그건|그걸|거기|그곳|그때|당시'
    r')(?:은|는|이|가|을|를|의|에서|에|도|만|으로|로)?(?=\s|\?|$)'
)
_FOLLOWUP_LEAD = re.compile(r'^(?:그럼|그러면|그런데|근데|그리고|그\s*외에|또|추가로|혹시|아\s*그럼)\s+')
_FOLLOWUP_ATTR = {
    '나이', '몇살', '살', '출생', '출생지', '고향', '생일', '생년', '사망', '사망일', '죽', '태어났', '태어난',
    '키', '신장', '체중', '몸무게', '혈액형', '국적', '직업', '소속', '학력', '출신', '학교', '대학',
    '가족', '부모', '아버지', '어머니', '배우자', '아내', '남편', '자녀', '아들', '딸', '결혼', '이혼',
    '업적', '대표작', '작품', '저서', '수상', '경력', '임기', '재임', '정당', '별명', '본명',
    '인구', '수도', '면적', '위치', '기후', '언어', '화폐', '통화', '시차', '역사', '유래', '기원',
    '원인', '이유', '배경', '과정', '결과', '영향', '의의', '특징', '성격', '종류', '분류', '구조', '원리',
    '시기', '연도', '년도', '날짜', '기간', '장소', '크기', '무게', '길이', '높이', '속도', '온도', '가격',
    '성분', '효능', '효과', '부작용', '증상', '치료', '예방', '방법', '용도', '사용법', '뜻', '의미', '정의',
    '개봉', '발매', '출시', '창립', '설립', '설립자', '창업자', '감독', '주연', '작가', '저자', '작곡가',
    '어디', '언제', '누구', '무엇', '얼마', '얼마나', '몇', '왜', '어떻게', '무슨', '어느',
}
_FOLLOWUP_PRED = re.compile(
    r'^(?:태어|출생|사망|죽|결혼|이혼|개봉|발매|출시|설립|창립|시작|끝|일어|발생|위치|만들|발명|발견|제안|주장|저술|집필|당선|취임|퇴임|우승|수상|있|없|하|되|됐|돼|했|였|었|이|가|의|에|도|만)'
)
_TOPIC_PARTICLE = re.compile(r'([가-힣a-zA-Z0-9·.\-]{2,}(?:\s+[가-힣a-zA-Z0-9·.\-]{1,})?)(?:은|는|이|가|이란|란)\s+')
_PAREN_TAIL = re.compile(r'\s*\([^)]*\)\s*$')


def _extract_topic(records):
    """최근 대화 이력(최대 3턴)에서 검색 대상 주제어를 뽑는다. 직전 search 결과 제목 우선."""
    if not records:
        return ''
    for rec in reversed(records[-3:]):
        tool = rec.get('tool') if isinstance(rec, dict) else None
        if isinstance(tool, dict) and tool.get('name') == 'search':
            res = tool.get('result') or []
            if res:
                first = res[0]
                title = first.get('title', '') if isinstance(first, dict) else (first[0] if len(first) else '')
                title = _PAREN_TAIL.sub('', str(title or '')).strip()
                if len(title) >= 2:
                    return title
    last_u = records[-1].get('user', '') if isinstance(records[-1], dict) else ''
    m = _TOPIC_PARTICLE.match(last_u.strip())
    if m:
        cand = m.group(1).strip()
        if len(cand) >= 2 and cand not in _FOLLOWUP_ATTR and not _FOLLOWUP_PRONOUN.match(cand):
            return cand
    return ''


def _is_attr_only(text):
    """문장에 새로운 고유명사/주어 없이 속성어·의문사·서술어만 있는지 판정한다."""
    body = _FOLLOWUP_LEAD.sub('', text.strip())
    words = re.findall(r'[가-힣]{2,}|[a-zA-Z]{2,}', body)
    if not words or len(words) > 5:
        return False
    for w in words:
        base = re.sub(r'(?:에서는|에서|까지|부터|으로|은|는|이|가|을|를|의|와|과|에|로|도|만|이야|야|예요|에요|인가요|인가|입니까|니|냐|지|죠)$', '', w)
        if not base or len(base) < 2:
            continue
        if base in _FOLLOWUP_ATTR or w in _FOLLOWUP_ATTR or _FOLLOWUP_PRED.match(base):
            continue
        return False
    return True


def resolve_followup_query(msg, records):
    """멀티턴 대명사·주어 생략 후속 질문에 직전 주제어를 붙여 독립 검색어로 만든다."""
    text = (msg or '').strip()
    if not text or not records or route(text) is not None or not wants_search(text):
        return text
    topic = _extract_topic(records)
    if not topic:
        return text
    t_norm = re.sub(r'\s+', '', topic).lower()
    m_norm = re.sub(r'\s+', '', text).lower()
    if t_norm in m_norm:
        return text
    # 1) 명시적 지시어/대명사 ('그 사람은', '그의', '거기' 등) 치환
    if _FOLLOWUP_PRONOUN.search(text):
        cleaned = _FOLLOWUP_PRONOUN.sub(' ', text)
        cleaned = _FOLLOWUP_LEAD.sub('', cleaned).strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return '{} {}'.format(topic, cleaned).strip()
    # 2) 주어 생략된 짧은 속성/후속 질문 ('그럼 언제 태어났어?', '출생지가 어디야?', '인구는 얼마야?')
    if len(text) <= 32 and _is_attr_only(text):
        cleaned = _FOLLOWUP_LEAD.sub('', text).strip()
        return '{} {}'.format(topic, cleaned).strip()
    return text


# ── 라우터 (도구 SFT 전: 하네스가 고른다) ───────────────────────────
# search는 BM25 점수만으로 못 가른다 — 잡담 10개 16~29 vs 사실 질문 10개 28~56으로 27~29가 겹친다
# ("고마워"의 2-gram '고마'가 제목과 정확히 맞아 29). 질문 단서를 같이 요구하면 사실 10/10 · 잡담 오탐 1/10.
QUESTION_CUE = re.compile(
    r'누구|언제|어디|무엇|뭐|얼마|어떻|왜|몇|어느|무슨|\?'
    r'|설명(?:해|하|해줘)|알려(?:줘|주|달라)|정의|뜻|의미|개념|(?:이|)란\s*(?:무엇|뭐)'
)


def wants_search(msg):
    return bool(QUESTION_CUE.search(msg))


def route(msg):
    """(도구 이름, 인자) 또는 None. search는 점수 문턱을 loop에서 본다."""
    e = find_expr(msg)
    if e:
        return 'calc', e
    if CLOCK_WORDS.search(msg) and not re.search(r'\d{3,}', msg):
        return 'clock', ''
    return None
