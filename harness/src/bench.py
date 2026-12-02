"""하네스 이득 벤치 — 같은 문항에서 "모델 단독" vs "모델 + 하네스 기법"을 나란히 잰다.

    .venv/bin/python harness/src/bench.py --ckpt runs/27_sft-tool-auto_75M/best.pt --device mps
    .venv/bin/python harness/src/bench.py --ckpt ... --n 20 --cond bare,gold     # 1~2분 점검

왜 따로 만드나: eval_tools.py는 도구 SFT 레시피(forced vs auto)를 비교하는 평가다. 여기서는 모델은 고정하고
**하네스가 바꾸는 것(지문을 어떻게 주나, 어떻게 디코딩하나)** 만 바꿔서, 각 기법이 몇 점을 더하는지 한 표로 본다.
측정 결과 병목은 읽기다 (run27: 정답 지문을 줘도 33%, 검색 경유 26% — 검색 손실 ~7점, 읽기 손실 ~67점).

조건 (CONDS에 한 줄씩 추가해 늘린다)
| 조건 | 모델에 주는 것 | 무엇을 보나 |
|---|---|---|
| bare | 질문만, 도구 토큰 금지 | 외운 지식만으로 — 하네스 이득의 기준선 |
| gold | 정답 지문 전체 (teacher forcing) | 읽기 상한. 검색이 완벽할 때 |
| bm25 | 검색 상위 1개 문단 (라우팅은 search로 고정) | 검색 + 읽기. 라우팅 오류는 빼고 본다 |
| gold_x · bm25_x | 문단 전체. 단 답은 지문·질문에 나온 토큰으로만 생성 (gen.allow) | B2 복사 제약의 느슨한 판. 지어내기를 막으면 나아지나 |
| gold_c · bm25_c | 위 문단에서 질문과 글자 2-gram이 많이 겹치는 문장 --keep개만 (원래 순서) | B1 지문 압축. 읽을 범위를 줄이면 나아지나 |

판정은 eval_tools.key_ok (정답의 2글자 이상 낱말 중 질문에 없는 것의 절반 이상이 답에 있으면 정답)과 같다.
문항 세트 (--set)
  rag   data/sft/rag_eval.jsonl 200개 (훈련에 없음). 질문이 지문 문장을 바꿔 쓴 것이라 BM25가 쉽게 찾는다
        — 검색 난도가 실제보다 낮다. 지문 177/200이 사전학습 코퍼스에 있다.
  facts data/sft/facts_eval.jsonl 에서 사실마다 첫 질문 하나. "태양계에서 가장 큰 행성은?" 같은 짧은 자연 질문.
        정답 지문이 없어 gold 조건은 못 쓴다. 같은 사실이 SFT(사실 7,200)에 있어 bare는 '외운 것'을 잰다.
판정 한계: key_ok는 정답 문장 낱말의 절반을 요구해 "세종대왕이 창제한"처럼 맞는 짧은 답을 떨어뜨린다.
정답 첫 어절(조사 제거)을 핵심어로 쓰는 방법은 facts 답이 주제어로 시작해("곡셈은 …") 오판이 더 많았다.
제대로 고치려면 문항마다 핵심어 주석이 필요하다. 그전까지 절대값은 낮게 나오고 조건 간 비교만 유효하다.
두 세트 모두 오염이 있으므로 절대값보다 조건 간 차이로 읽는다.
"""
import argparse
import json
import math
import os
import re
import time

import _paths                                    # noqa: F401
from gen import LM
from tools import Search
from eval_tools import gen_ids, strip, key_ok, read_answer


def fmt_result(title, passage):
    return '《{}》 {}'.format(title, ' '.join(passage.split()))


def ans_bare(lm, r, search):
    sp = lm.special
    saved = lm.ban
    lm.ban = list(saved) + [sp['tool']]          # 도구를 못 부르게 해서 외운 답만 낸다
    try:
        out = gen_ids(lm, lm.encode_chat([('user', r['q'])]), 160, {sp['eot'], sp['user']})
    finally:
        lm.ban = saved
    return strip(lm, out), None


def ans_gold(lm, r, search):
    return read_answer(lm, r['q'], 'search ' + r['q'].strip(), fmt_result(r['title'], r['passage'])), r['title']


def ans_bm25(lm, r, search):
    hits = search(r['q'], 1)
    if not hits:
        return read_answer(lm, r['q'], 'search ' + r['q'].strip(), '(검색 결과 없음)'), None
    t, x, _ = hits[0]
    return read_answer(lm, r['q'], 'search ' + r['q'].strip(), fmt_result(t, x)), t


KEEP = 3
SENT = re.compile(r'(?<=[.!?。])\s+|\n+')


def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def compress(q, passage, keep=None):
    """질문과 겹치는 2-gram 수로 문장을 골라 원래 순서로 잇는다. 학습 없는 추출 요약."""
    keep = keep or KEEP
    sents = [s.strip() for s in SENT.split(passage) if s.strip()]
    if len(sents) <= keep:
        return passage
    qb = bigrams(q)
    top = sorted(range(len(sents)), key=lambda i: -len(qb & bigrams(sents[i])))[:keep]
    return ' '.join(sents[i] for i in sorted(top))


def ans_gold_c(lm, r, search):
    return read_answer(lm, r['q'], 'search ' + r['q'].strip(),
                       fmt_result(r['title'], compress(r['q'], r['passage']))), r['title']


def ans_bm25_c(lm, r, search):
    hits = search(r['q'], 1)
    if not hits:
        return read_answer(lm, r['q'], 'search ' + r['q'].strip(), '(검색 결과 없음)'), None
    t, x, _ = hits[0]
    return read_answer(lm, r['q'], 'search ' + r['q'].strip(), fmt_result(t, compress(r['q'], x))), t


def read_copy(lm, q, result, n_ans=160):
    """read_answer와 같은 입력. 답 토큰을 지문·질문을 인코딩했을 때 나오는 토큰으로 제한한다.

    같은 낱말도 앞 공백 유무에 따라 BPE 분할이 달라지므로 어절마다 ' '+어절 형태도 넣는다.
    """
    sp, tok = lm.special, lm.tok
    ids = (lm.encode_chat([('user', q)]) + [sp['tool']] + tok.encode('search') + tok.encode(' ' + q.strip())
           + [sp['end'], sp['result']] + tok.encode(result) + [sp['end']])
    allow = set(tok.encode(result)) | set(tok.encode(q))
    for w in (result + ' ' + q).split():
        allow |= set(tok.encode(' ' + w))
    stop = {sp['eot'], sp['user'], sp['tool']}
    allow |= stop
    n = max(8, min(n_ans, lm.block - len(ids) - 1))
    out = list(lm.generate(ids, n=n, temp=0.0001, top_k=1, rep=1.0, stop=stop, allow=allow))
    return strip(lm, out)


def ans_gold_x(lm, r, search):
    return read_copy(lm, r['q'], fmt_result(r['title'], r['passage'])), r['title']


def ans_bm25_x(lm, r, search):
    hits = search(r['q'], 1)
    if not hits:
        return read_copy(lm, r['q'], '(검색 결과 없음)'), None
    t, x, _ = hits[0]
    return read_copy(lm, r['q'], fmt_result(t, x)), t


CONDS = {
    'bare': ans_bare,
    'gold': ans_gold,
    'bm25': ans_bm25,
    'gold_c': ans_gold_c,
    'bm25_c': ans_bm25_c,
    'gold_x': ans_gold_x,
    'bm25_x': ans_bm25_x,
}


def load_rows(name):
    path = os.path.join(_paths.ROOT, 'data/sft/{}_eval.jsonl'.format(name))
    raw = [json.loads(l) for l in open(path, encoding='utf-8')]
    if name == 'rag':
        return raw
    seen, rows = set(), []
    for r in raw:
        if r['fact_id'] not in seen:
            seen.add(r['fact_id'])
            rows.append(dict(q=r['question'], a=r['answer'], title=None, passage=None))
    return rows


def main():
    global KEEP
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--cond', default=','.join(CONDS), help='쉼표로 구분: ' + ','.join(CONDS))
    ap.add_argument('--set', default='rag', choices=['rag', 'facts'])
    ap.add_argument('--keep', type=int, default=KEEP, help='압축 조건에서 남길 문장 수')
    ap.add_argument('--out', help='결과 폴더 (summary.json + rows.jsonl). 기본 runs/bench/<체크포인트>')
    a = ap.parse_args()
    KEEP = a.keep
    conds = a.cond.split(',')
    for c in conds:
        if c not in CONDS:
            ap.error('알 수 없는 조건: ' + c)

    lm = LM(a.ckpt, a.device)
    assert 'tool' in lm.special, '도구 토큰이 없는 체크포인트 (run26 이후만)'
    if a.set == 'facts' and any(c.startswith('gold') for c in conds):
        ap.error('facts 세트에는 정답 지문이 없다 — gold 조건 제외')
    rows = load_rows(a.set)
    rows = rows[::max(1, len(rows) // a.n)][:a.n]          # facts는 주제 순으로 정렬돼 있어 고르게 뛰어 뽑는다
    search = Search() if any(c.startswith('bm25') for c in conds) else None
    out_dir = a.out or os.path.join(_paths.ROOT, 'runs', 'bench', lm.name, a.set)
    os.makedirs(out_dir, exist_ok=True)
    print(lm.info(), '· 문항', len(rows), '· 조건', conds, flush=True)

    ok = {c: 0 for c in conds}
    hit = 0
    t0 = time.time()
    with open(os.path.join(out_dir, 'rows.jsonl'), 'w', encoding='utf-8') as f:
        for i, r in enumerate(rows):
            rec = dict(i=i, q=r['q'], a=r['a'], title=r['title'])
            for c in conds:
                ans, used = CONDS[c](lm, r, search)
                good = key_ok('search', r['a'], ans, r['q'])
                ok[c] += good
                rec[c] = dict(ans=ans, ok=good, title=used)
                if c in ('bm25', 'bm25_c') and c == next(x for x in conds if x.startswith('bm25')):
                    hit += used == r['title']
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if (i + 1) % 20 == 0:
                print('  {}/{} · {:.1f}분 · '.format(i + 1, len(rows), (time.time() - t0) / 60)
                      + ' '.join('{} {}'.format(c, ok[c]) for c in conds), flush=True)

    n = len(rows)
    print('\n{} · 문항 {}'.format(lm.name, n))
    print('{:<10} {:>6} {:>8} {:>10}'.format('조건', '정답', '정확도', '95% 구간'))
    summary = dict(ckpt=a.ckpt, set=a.set, n=n, conds={})
    for c in conds:
        p = ok[c] / n
        half = 1.96 * math.sqrt(p * (1 - p) / n)          # 정규근사. 조건 간 차이가 이보다 작으면 잡음일 수 있다
        print('{:<10} {:>6} {:>7.1f}% {:>9}'.format(c, ok[c], p * 100, '±{:.1f}'.format(half * 100)))
        summary['conds'][c] = dict(ok=ok[c], acc=p, ci95=half)
    if any(c.startswith('bm25') for c in conds):
        print('검색 적중(상위 1개 제목 = 정답 제목): {}/{}'.format(hit, n))
        summary['bm25_title_hit'] = hit
    print('{:.1f}분 → {}'.format((time.time() - t0) / 60, out_dir))
    summary['minutes'] = (time.time() - t0) / 60
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
