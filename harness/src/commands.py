"""`/` 명령 — CLI와 웹 UI가 같은 코드를 쓴다.

`/`로 시작하는 줄은 모델에 보내지 않고 하네스 상태를 바꾼다 (로컬 명령). 프롬프트 확장형은 없다 —
소형 모델일수록 제어는 하네스가 갖는 게 맞다.
"""
import glob
import math
import os
import re

import _paths                                    # noqa: F401
from gen import LM

# (이름, 인자, 설명) — CLI와 직접 입력에서 지원하는 기존 명령
COMMANDS = [
    ('help', '', '명령 목록'),
    ('clear', '', '현재 대화 내용 지우기'),
    ('tools', '[calc|clock|search|memo|schedule on|off]', '도구 허용 설정 (호출은 자동 — 명령으로 부르지 않는다)'),
    ('rag', '<문턱>', 'search가 지문을 붙이는 BM25 최소 점수'),
    ('k', '<n>', 'search 지문 개수'),
    ('compress', '<n>', '검색 문단 압축 문장 수 (0=원문 전체)'),
    ('assist', 'on|off', 'auto 모드 자동 검색 보조'),
    ('system', '[지침|off]', 'system 프롬프트 설정 (<|system|> 지원 모델)'),
    ('hist', '<n>', '모델에 넣는 이전 턴 수 (run24는 0 권장)'),
    ('ctx', '', '마지막 턴의 문맥 사용량 · 실제 프롬프트'),
    ('temp', '<t>', '샘플링 온도'),
    ('n', '<n>', '최대 생성 토큰'),
    ('rep', '<r>', '반복 페널티 (생성 토큰만)'),
    ('model', '<ckpt>', '체크포인트 교체'),
    ('models', '', '체크포인트 목록'),
    ('quit', '', '종료 (CLI)'),
]

# 웹의 기본 palette는 대화 작업에 집중한다. 수치·도구 명령은 CLI와 직접 입력에서 계속 지원한다.
PALETTE_COMMANDS = [
    ('help', '', '명령 목록'), ('new', '', '새 대화 시작'), ('resume', '', '저장된 대화 열기'),
    ('rename', '', '현재 대화 이름 변경'), ('export', '', '현재 대화 Markdown 내보내기'),
    ('context', '', '마지막 실제 프롬프트와 토큰 정보'), ('model', '', '모델 선택'),
    ('clear', '', '현재 대화 내용 지우기'),
]

HELP = """/help              이 도움말
/clear             현재 대화 내용 지우기
/tools             도구 허용 설정 · /tools calc off (호출 자체는 자동)
/rag <문턱>        search가 지문을 붙이는 BM25 최소 점수 (현재 {rag_min})
/k <n>             search 지문 개수 (현재 {rag_k})
/compress <n>      검색 문단 압축 문장 수, 0=원문 전체 (현재 {rag_compress})
/assist on|off     auto 모드 자동 검색 보조 (현재 {search_assist})
/system [지침|off] system 프롬프트 설정 (현재 {system_summary})
/hist <n>          모델에 넣는 이전 턴 수 (현재 {keep_turns}; run24는 단일 턴 학습이라 0 권장)
/ctx               마지막 턴의 문맥 사용량과 실제로 모델에 들어간 user 턴
/temp <t> /n <n> /rep <r>   샘플링 (현재 temp {temp} · n {n} · rep {rep})
/model <ckpt>      체크포인트 교체 (/models 로 목록)
/quit"""


def state(sess, lm, models_dir=None):
    sys_prompt = getattr(sess, 'system_prompt', '') or ''
    supports_sys = bool(getattr(lm, 'supports_system', False) or isinstance((getattr(lm, 'special', None) or {}).get('system'), int))
    return dict(ready=True, model=lm.info(), ckpt=lm.ckpt, mode=sess.mode, commands=COMMANDS,
                models=models(models_dir),
                tools=dict(sess.tools), rag_min=sess.rag_min, rag_k=sess.rag_k,
                rag_compress=sess.rag_compress, search_assist=sess.search_assist,
                system_prompt=sys_prompt, supports_system=supports_sys,
                system_summary=(sys_prompt[:24] + '…' if len(sys_prompt) > 24 else (sys_prompt or '없음')),
                keep_turns=sess.keep_turns, block=lm.block, **sess.gen)


def _ggufs(pattern):
    """메타 파일이 있는 GGUF만 (없으면 하네스가 토크나이저를 모른다)."""
    return [p for p in glob.glob(pattern) if os.path.exists(os.path.splitext(p)[0] + '.meta.json')]


def _model_sort_key(path):
    """폴더(런) 순 → 같은 폴더에서는 snap(숫자순)→best→last→final 뒤에 .gguf(기본 선택 우선)."""
    parent = os.path.basename(os.path.dirname(path))
    base = os.path.basename(path)
    low = base.lower()
    if low.endswith('.gguf'):
        rank = (4, 0, low)
    elif low == 'final.pt':
        rank = (3, 0, low)
    elif low == 'last.pt':
        rank = (2, 0, low)
    elif low == 'best.pt':
        rank = (1, 0, low)
    else:
        m = _STEP_SNAP.match(os.path.splitext(base)[0])
        rank = (0, int(m.group(1)), low) if m else (0, 0, low)
    return (parent, rank)


def models(models_dir=None):
    """models_dir 안의 체크포인트(.pt · .gguf). 개발 runs에서만 기존 SFT 폴더 필터를 유지한다."""
    d = models_dir or _paths.config()['models_dir']
    nested = sorted(glob.glob(os.path.join(d, '*/*.pt')) + _ggufs(os.path.join(d, '*/*.gguf')),
                    key=_model_sort_key)
    dev_runs = not _paths.FROZEN and os.path.realpath(d) == os.path.realpath(os.path.join(_paths.ROOT, 'runs'))
    out = [p for p in nested if not dev_runs or 'sft' in os.path.basename(os.path.dirname(p)).lower()]
    out += sorted(glob.glob(os.path.join(d, '*.pt')) + _ggufs(os.path.join(d, '*.gguf')),
                  key=lambda p: (1 if p.endswith('.gguf') else 0, os.path.basename(p)))
    return out


_RUN_DIR = re.compile(r'^(\d+)_(?:(\d{6})_)?(.+)$')
_SIZE_TOK = re.compile(r'(?:^|[_-])(\d+(?:\.\d+)?[mMbB])(?=$|[_-])')
_STEP_SNAP = re.compile(r'^snap_(\d+)$', re.IGNORECASE)
_ALPHA_TOK = re.compile(r'^alpha(\d{3})$', re.IGNORECASE)
_GGUF_STEP = re.compile(r'(?:^|[_-])s(\d+)(?=$|[_-])', re.IGNORECASE)
_GGUF_QUANT = re.compile(r'(?:^|[_-])(q\d(?:_[0kK](?:_[mslMSL])?)?|f16|bf16|f32)(?=$|[_-])', re.IGNORECASE)


def _fmt_step(n):
    n = int(n)
    if n >= 1000 and n % 1000 == 0:
        return '{}k'.format(n // 1000)
    if n >= 1000 and n % 100 == 0:
        return '{:.1f}k'.format(n / 1000)
    return str(n)


def _variant_label(base):
    low = base.lower()
    stem, ext = os.path.splitext(base)
    if low == 'best.pt':
        return 'best'
    if low == 'last.pt':
        return 'last'
    if low == 'final.pt':
        return 'final'
    m = _STEP_SNAP.match(stem)
    if m:
        return _fmt_step(m.group(1))
    m = _ALPHA_TOK.match(stem)
    if m:
        return 'α=0.' + m.group(1)[1:]
    if stem == 'v4_loop_boundary_protected':
        return '반복루프 억제'
    if stem == 'v4_numbers_terminal_protected':
        return '숫자만 지시'
    if ext.lower() == '.gguf':
        parts = []
        ms = _GGUF_STEP.search(stem)
        if ms:
            parts.append(_fmt_step(ms.group(1)))
        mq = _GGUF_QUANT.search(stem)
        if mq:
            q = mq.group(1).upper()
            parts.append('Q8' if q == 'Q8_0' else q)
        return ' '.join(parts) if parts else stem
    return stem


def _clean_run_desc(raw):
    text = _SIZE_TOK.sub('', raw)
    text = re.sub(r'(?:^|[_-])\d+ep(?=$|[_-])', '', text, flags=re.IGNORECASE)
    text = re.sub(r'[_-]+', ' ', text).strip()
    replacements = [
        (r'\bsft\s+tool\s+auto\b', '도구 auto'),
        (r'\bsft\s+tool\s+forced\b', '도구 forced'),
        (r'\bsft\s+rag\b', 'RAG'),
        (r'\bastra\s+edit\s+v4\b', 'v4 가중치 편집'),
        (r'\bastra\s+interp\b', '가중치 보간'),
        (r'\bsft\b', 'SFT'),
        (r'\brag\b', 'RAG'),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', text).strip()


def model_label(path):
    """체크포인트 경로를 사람이 읽기 쉬운 이름으로 정리한다."""
    parts = os.path.normpath(str(path)).split(os.sep)
    if len(parts) < 2:
        return os.path.basename(str(path))
    parent, base = parts[-2], parts[-1]
    m = _RUN_DIR.match(parent)
    if m:
        run_no, _, rest = m.groups()
        sm = _SIZE_TOK.search(rest)
        size = sm.group(1).upper() if sm else ''
        desc = _clean_run_desc(rest)
        variant = _variant_label(base)
        head = ' · '.join(x for x in (size, desc) if x)
        detail = 'run{} · {}'.format(int(run_no), variant)
        return '{} ({})'.format(head, detail) if head else detail
    return parent if base == 'best.pt' else '{}/{}'.format(parent, base)


def resolve_model(spec, models_dir=None):
    """경로 · 번호(1부터) · 이름 일부로 체크포인트 절대경로를 찾는다."""
    raw = str(spec or '').strip()
    if not raw:
        raise ValueError('모델 경로가 필요하다')
    expanded = os.path.expanduser(raw)
    candidates = [expanded] if os.path.isabs(expanded) else [
        os.path.join(_paths.ROOT, expanded),
        os.path.join(models_dir or _paths.config()['models_dir'], expanded),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    available = models(models_dir)
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(available):
            return os.path.abspath(available[idx])
        raise ValueError('모델 번호가 범위를 벗어났다 (1~{})'.format(len(available)))
    needle = raw.lower()
    matched = [p for p in available
               if needle in model_label(p).lower()
               or needle in os.path.basename(os.path.dirname(p)).lower()
               or needle in os.path.basename(p).lower()]
    if len(matched) == 1:
        return os.path.abspath(matched[0])
    if len(matched) > 1:
        preview = '\n'.join('  {}. {}'.format(available.index(p) + 1, model_label(p)) for p in matched[:10])
        raise ValueError('여러 모델이 일치한다. 번호나 더 긴 이름을 입력해 주세요:\n' + preview)
    raise ValueError('모델 파일이 없다: ' + raw)


def ctx(sess, lm, conversation_id=None):
    L = sess.last_for(conversation_id)
    if not L:
        return '아직 턴이 없다'
    block, ckpt = L.get('block', lm.block), L.get('ckpt', getattr(lm, 'ckpt', ''))
    head = '프롬프트 {}토큰 + 생성 {}토큰 / 문맥 {} · 이력 {}턴 · 도구 {}'.format(
        L['prompt_tokens'], L['gen_tokens'], block, L['turns_used'], L['tool'] or '없음')
    if ckpt:
        head += '\n체크포인트 ' + str(ckpt)
    decision = L.get('decision')
    if isinstance(decision, dict):
        flags = [name for name in ('fallback', 'abstained') if decision.get(name)]
        head += '\n분류 {} → {}{}'.format(
            decision.get('backend') or 'unknown', decision.get('label') or 'unknown',
            (' · ' + ', '.join(flags)) if flags else '')
        if decision.get('reason'):
            head += '\n분류 근거 ' + str(decision['reason'])
    if L.get('prompt_display'):
        shown = L['prompt_display']
    else:
        prompt_turns = L.get('prompt_turns') or [('user', L['user_turn'])]
        role_names = {'system': '시스템', 'user': '사용자', 'assistant': '어시스턴트'}
        shown = '\n\n'.join('[{}]\n{}'.format(role_names.get(role, role), text)
                             for role, text in prompt_turns)
    return head + '\n── 마지막 요청의 실제 입력 ──\n' + shown


def _finite(value, name, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError('{}는 숫자여야 한다'.format(name))
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError('{}는 {}~{}여야 한다'.format(name, low, high))
    return number


def _integer(value, name, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError('{}는 정수여야 한다'.format(name))
    if str(number) != str(value).strip() or not low <= number <= high:
        raise ValueError('{}는 {}~{}의 정수여야 한다'.format(name, low, high))
    return number


def apply(line, sess, lm, conversation_id=None, models_dir=None):
    """(lm, 메시지). lm은 /model로 바뀔 수 있다. /quit은 EOFError."""
    if not isinstance(line, str) or not line.startswith('/'):
        raise ValueError('명령은 /로 시작해야 한다')
    raw = line[1:].strip()
    if not raw:
        return lm, '? /help'
    cmd, _, argstr = raw.partition(' ')
    argstr = argstr.strip()
    args = argstr.split()
    g = sess.gen
    if cmd in ('help', 'clear', 'ctx', 'models', 'quit', 'exit', 'q') and args:
        raise ValueError('/{}에는 인자가 없다'.format(cmd))
    if cmd == 'help':
        return lm, HELP.format(**state(sess, lm))
    if cmd == 'clear':
        sess.clear(conversation_id); return lm, '이력 비움'
    if cmd == 'tools':
        if args:
            if len(args) != 2 or args[0] not in sess.tools or args[1] not in ('on', 'off'):
                raise ValueError('사용법: /tools calc|clock|search|memo|schedule on|off')
            if args[1] == 'on':
                if args[0] == 'search' and sess.search is None:
                    raise ValueError('검색 색인이 없어 search를 켤 수 없다')
                if args[0] in ('memo', 'schedule') and sess.organizer is None:
                    raise ValueError('저장소가 없어 {}를 켤 수 없다'.format(args[0]))
            sess.tools[args[0]] = args[1] == 'on'
        return lm, ' · '.join('{} {}'.format(k, 'on' if v else 'off') for k, v in sess.tools.items()) \
            + '  (모드 {})'.format(sess.mode)
    if cmd == 'rag' and args:
        if len(args) != 1: raise ValueError('사용법: /rag <문턱>')
        sess.rag_min = _finite(args[0], 'rag 문턱', 0, 1000000); return lm, 'rag 문턱 {}'.format(sess.rag_min)
    if cmd == 'k' and args:
        if len(args) != 1: raise ValueError('사용법: /k <n>')
        sess.rag_k = _integer(args[0], '지문 개수', 1, 5); return lm, '지문 {}개'.format(sess.rag_k)
    if cmd == 'compress' and args:
        if len(args) != 1: raise ValueError('사용법: /compress <0~6>')
        sess.rag_compress = _integer(args[0], '문장 압축', 0, 6)
        return lm, ('문장 압축 끔' if sess.rag_compress == 0 else '문단당 상위 {}문장 압축'.format(sess.rag_compress))
    if cmd == 'assist':
        if args:
            if len(args) != 1 or args[0] not in ('on', 'off'):
                raise ValueError('사용법: /assist on|off')
            sess.search_assist = args[0] == 'on'
        return lm, '자동 검색 보조 ' + ('on' if sess.search_assist else 'off')
    if cmd == 'system':
        if not argstr:
            cur = getattr(sess, 'system_prompt', '') or ''
            return lm, ('system: ' + cur) if cur else 'system 지침 없음'
        if argstr.lower() in ('off', 'none', 'clear'):
            sess.system_prompt = ''
            return lm, 'system 지침 비움'
        if len(argstr) > 2000:
            raise ValueError('system 지침은 2,000자 이하여야 한다')
        sess.system_prompt = argstr
        note = '' if isinstance((getattr(lm, 'special', None) or {}).get('system'), int) \
            else ' (주의: 현재 모델은 <|system|> 미지원)'
        return lm, 'system 지침 설정됨' + note
    if cmd == 'hist' and args:
        if len(args) != 1: raise ValueError('사용법: /hist <n>')
        sess.keep_turns = _integer(args[0], '이력 턴 수', 0, 100); return lm, '이력 {}턴'.format(sess.keep_turns)
    if cmd in ('temp', 'n', 'rep') and args:
        if len(args) != 1: raise ValueError('사용법: /{} <값>'.format(cmd))
        if cmd == 'n':
            g[cmd] = _integer(args[0], '생성 토큰', 1, lm.block - 2)
        elif cmd == 'temp':
            g[cmd] = _finite(args[0], 'temperature', 0.05, 5.0)
        else:
            g[cmd] = _finite(args[0], '반복 페널티', 1.0, 5.0)
        return lm, str(g)
    if cmd in ('rag', 'k', 'compress', 'hist', 'temp', 'n', 'rep'):
        raise ValueError('/{} 값이 필요하다'.format(cmd))
    if cmd == 'ctx':
        return lm, ctx(sess, lm, conversation_id)
    if cmd == 'models':
        found = models(models_dir)
        cur = os.path.abspath(getattr(lm, 'ckpt', '') or '')
        return lm, '\n'.join('{:>2}. {}{}'.format(i + 1, model_label(p),
                                                  '  (사용 중)' if os.path.abspath(p) == cur else '')
                             for i, p in enumerate(found)) or '검색된 모델이 없다'
    if cmd == 'model' and argstr:
        p = resolve_model(argstr, models_dir)
        old_lm = lm
        lm = LM(p, lm.dev); sess.lm = lm
        sess.mode = getattr(lm, 'tool_mode', None) or 'legacy'
        sess.gen['n'] = min(sess.gen['n'], lm.block - 2)
        sess._last.clear()
        if old_lm is not None and old_lm is not lm and hasattr(old_lm, 'close'):
            old_lm.close()
        return lm, model_label(p) + ' · ' + lm.info()
    if cmd == 'model':
        raise ValueError('/model 경로가 필요하다')
    if cmd in ('quit', 'exit', 'q'):
        raise EOFError
    return lm, '? /help'
