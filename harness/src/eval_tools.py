"""도구 SFT 평가 — forced(run26) vs auto(run27) 비교용.   (notes/24 §5 · harness-structure.png)

    .venv/bin/python harness/src/eval_tools.py --ckpt runs/26_…/best.pt --route router
    .venv/bin/python harness/src/eval_tools.py --ckpt runs/27_…/best.pt --route self      # auto 모델만
    .venv/bin/python harness/src/eval_tools.py --ckpt runs/27_…/best.pt --route router

비교 조건 (같은 데이터, loss 위치만 다름):
    A  run26(forced) + router  도식대로. 도구는 하네스가 고른다 (지금은 정규식·BM25 임시판, 나중엔 Jev/분류기)
    B  run27(auto)   + router  A와 비교 → 도구 선택까지 배우게 하면 읽기가 손해 보는가
    C  run27(auto)   + self    B와 비교 → 모델이 고르는 게 라우터보다 나은가

데이터: data/sft/tool_eval.jsonl (calc 60 · 말숫자 한 단계 40 · 두 단계 20 · clock 40 · none 10, 훈련에 없음)
        + data/sft/rag_eval.jsonl 앞 --n-search개 (search, 훈련에 없음)

| 지표 | 무엇을 | 방법 |
|---|---|---|
| 라우팅 | 도구를 맞게 골랐나 (none은 안 부르면 정답) | router: tools.route + 질문 단서 + BM25 문턱 / self: 모델의 첫 토큰 |
| 식 | calc 식을 맞게 썼나 (Sub Model 역할) | [tool]+calc까지 주고 식 생성 → 계산값이 정답과 같나. 라우팅과 무관 |
| 읽기 | 결과를 답에 옮기나 | 정답 호출·결과를 넣고 답만 생성 (teacher forcing) → 핵심 값 포함 |
| 종단 | 라우팅 → 식/검색 → 실행 → 답 | 실제 하네스처럼 한 턴 |

이 파일의 run_turn()이 하네스 forced·auto 모드의 참조 구현이다 (harness/TOOL_FORMAT.md).
"""
import argparse
import json
import os
import re
import time

import _paths                                    # noqa: F401
from gen import LM
from tools import calc, clock, route, wants_search, Search

TOOLS = ('calc', 'clock', 'search')
RAG_MIN = 25.0                                   # loop.Session.rag_min과 같은 값


def gen_ids(lm, ids, n, stop):
    n = max(8, min(n, lm.block - len(ids) - 1))
    return list(lm.generate(ids, n=n, temp=0.0001, top_k=1, rep=1.0, stop=stop))


def strip(lm, ids):
    return lm.decode([t for t in ids if t not in lm.special.values()]).strip()


# ── 라우팅
def route_router(q, search):
    """하네스 임시 라우터 (분류기 자리). 이름만 정하고 인자는 모델/하네스가 채운다."""
    r = route(q)
    if r:
        return r[0]
    if search is not None and wants_search(q):
        hits = search(q, 1)
        if hits and hits[0][2] >= RAG_MIN:
            return 'search'
    return None


def run_turn(lm, q, search, mode, n_ans=160):
    """한 턴. (도구, 인자, 결과, 답)을 돌려준다.

    router: 하네스가 도구를 고르고 [tool]+encode(name)을 넣는다. calc면 모델이 ' 식'<|end|>를 쓰고,
            search면 하네스가 ' 질문'을, clock은 인자 없음. → 실행 → [result] 결과 [end] → 답 생성
    self:   <|assistant|> 뒤를 모델이 쓴다. 첫 토큰이 <|tool|>이면 이름·인자까지 모델이 쓴다.
    """
    sp, tok = lm.special, lm.tok
    ids = lm.encode_chat([('user', q)])
    if mode == 'router':
        name = route_router(q, search)
        if name is None:
            return None, None, None, strip(lm, gen_ids(lm, ids, n_ans, {sp['eot'], sp['user']}))
        call = [sp['tool']] + tok.encode(name)
        if name == 'calc':
            arg_ids = gen_ids(lm, ids + call, 48, {sp['end'], sp['eot'], sp['user']})
            arg = lm.decode(arg_ids).strip()
        elif name == 'search':
            arg_ids, arg = tok.encode(' ' + q), q
        else:
            arg_ids, arg = [], ''
        call += arg_ids + [sp['end']]
    else:
        out = gen_ids(lm, ids, 64, {sp['end'], sp['eot'], sp['user']})
        if not out or out[0] != sp['tool']:
            rest = out + gen_ids(lm, ids + out, n_ans, {sp['eot'], sp['user']}) if len(out) == 64 else out
            return None, None, None, strip(lm, rest)
        name, _, arg = lm.decode(out[1:]).strip().partition(' ')
        if name not in TOOLS or len(out) >= 64:
            return '?', lm.decode(out[1:])[:60], None, ''
        call = out + [sp['end']]
    if name == 'calc':
        result = calc(arg)
    elif name == 'clock':
        result = clock()
    else:
        hits = search(arg, 1) if search else []
        result = '《{}》 {}'.format(hits[0][0], hits[0][1]) if hits else '(검색 결과 없음)'
    ids2 = ids + call + [sp['result']] + tok.encode(result) + [sp['end']]
    return name, arg, result, strip(lm, gen_ids(lm, ids2, n_ans, {sp['eot'], sp['user'], sp['tool']}))


def write_expr(lm, q):
    """식 지표: [tool]+calc까지 주고 식만 생성."""
    sp = lm.special
    ids = lm.encode_chat([('user', q)]) + [sp['tool']] + lm.tok.encode('calc')
    return lm.decode(gen_ids(lm, ids, 48, {sp['end'], sp['eot'], sp['user']})).strip()


def read_answer(lm, q, call, result, n_ans=160):
    """읽기 지표: 정답 호출·결과를 넣고 답만 생성 (teacher forcing)."""
    sp, tok = lm.special, lm.tok
    name, _, arg = call.partition(' ')
    ids = (lm.encode_chat([('user', q)]) + [sp['tool']] + tok.encode(name) + (tok.encode(' ' + arg) if arg else [])
           + [sp['end'], sp['result']] + tok.encode(result) + [sp['end']])
    return strip(lm, gen_ids(lm, ids, n_ans, {sp['eot'], sp['user'], sp['tool']}))


# ── 판정
def nums(s):
    return re.findall(r'\d+', s.replace(',', ''))


def key_ok(tool, gold_a, got, q=''):
    got_n = got.replace(',', '')
    if tool == 'calc':
        return bool(nums(gold_a)) and nums(gold_a)[-1] in got_n
    if tool == 'clock':
        ks = nums(gold_a) + re.findall(r'[월화수목금토일]요일', gold_a)
        return bool(ks) and all(k in got_n for k in ks)
    keys = [w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', gold_a) if w not in q]
    return bool(keys) and sum(w in got for w in keys) >= len(keys) / 2


def e2e_ok(tool, result, ans, gold_a, q):
    if tool == 'calc':
        return result.replace(',', '') in ans.replace(',', '')
    if tool == 'clock':                                   # 실행 시각이 정답과 다르니 결과의 일·시 중 하나를 옮겼나
        n = nums(result)
        return any(k.lstrip('0') and k.lstrip('0') in ans for k in n[2:4])
    return key_ok('search', gold_a, ans, q)


def group(r):
    t = r.get('tool', 'none')
    if t == 'calc' and r.get('word'):
        return 'calc-말{}단계'.format(r.get('step', 1))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--route', default='router', choices=['router', 'self'])
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--n-search', type=int, default=100)
    ap.add_argument('--show', type=int, default=2, help='묶음별 예시 몇 개 출력')
    ap.add_argument('--out', help='결과 JSON 경로')
    a = ap.parse_args()
    lm = LM(a.ckpt, a.device)
    assert 'tool' in lm.special, '도구 토큰이 없는 체크포인트'
    rows = [json.loads(l) for l in open(os.environ.get('TOOL_EVAL', os.path.join(_paths.ROOT, 'data/sft/tool_eval.jsonl')), encoding='utf-8')]
    for r in [json.loads(l) for l in open(os.path.join(_paths.ROOT, 'data/sft/rag_eval.jsonl'), encoding='utf-8')][:a.n_search]:
        rows.append(dict(kind='tool', tool='search', q=r['q'], call='search ' + r['q'].strip(),
                         result='《{}》 {}'.format(r['title'], ' '.join(r['passage'].split())), a=r['a']))
    try:
        search = Search()
    except FileNotFoundError as e:
        search = None; print('색인 없음 — search 라우팅·종단 불가:', e)
    print(lm.info(), '· 라우팅', a.route); print('평가 {}개'.format(len(rows)), flush=True)

    stat, shown, t0 = {}, {}, time.time()
    for i, r in enumerate(rows):
        tool, g = r.get('tool', 'none'), group(r)
        q = r.get('q') or r.get('question')
        s = stat.setdefault(g, dict(n=0, route=0, expr=0, read=0, e2e=0))
        s['n'] += 1
        name, arg, result, ans = run_turn(lm, q, search, a.route)
        if tool == 'none':
            s['route'] += name is None
            continue
        s['route'] += name == tool
        if tool == 'calc':
            ex = write_expr(lm, q)
            s['expr'] += calc(ex).replace(',', '') == r['result'].replace(',', '')
        got = read_answer(lm, q, r['call'], r['result'])
        s['read'] += key_ok(tool, r['a'], got, q)
        s['e2e'] += name == tool and result is not None and e2e_ok(tool, result, ans, r['a'], q)
        if shown.get(g, 0) < a.show:
            shown[g] = shown.get(g, 0) + 1
            print('\n[{}] {}\n  라우팅 {} · 인자 {!r} → {}\n  종단: {!r}\n  읽기: {!r}\n  정답: {!r}'.format(
                g, q, name, (arg or '')[:40], (result or '')[:50], ans[:90], got[:90], r['a'][:90]), flush=True)
        if (i + 1) % 50 == 0:
            print('  {}/{} · {:.1f}분'.format(i + 1, len(rows), (time.time() - t0) / 60), flush=True)

    print('\n{}  · 라우팅 {}'.format(os.path.basename(os.path.dirname(os.path.abspath(a.ckpt))), a.route))
    print('{:<12} {:>4} {:>8} {:>8} {:>8} {:>8}'.format('묶음', 'n', '라우팅', '식', '읽기', '종단'))
    for g, s in stat.items():
        f = lambda k: '{:7.1f}%'.format(s[k] / s['n'] * 100)
        print('{:<12} {:>4} {:>8} {:>8} {:>8} {:>8}'.format(
            g, s['n'], f('route'), f('expr') if g.startswith('calc') else '-',
            f('read') if g != 'none' else '-', f('e2e') if g != 'none' else '-'))
    print('{:.1f}분'.format((time.time() - t0) / 60))
    if a.out:
        json.dump(dict(ckpt=a.ckpt, route=a.route, stat=stat), open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
