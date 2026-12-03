"""하네스 벤치마크 v2 — 검색기 · 지문 압축을 바꿔 가며 같은 문항에서 "찾았나 · 넘겼나 · 맞혔나"를 함께 잰다.

    .venv/bin/python harness/src/bench2.py --ckpt runs/27_sft-tool-auto_75M/best.pt                 # 전 세트 · 기본 조건
    .venv/bin/python harness/src/bench2.py --ckpt ... --sets B --cond bare,bm25,hybrid --n 20      # 빠른 점검
    .venv/bin/python harness/src/bench2.py --retrieval-only                                         # 모델 없이 검색만

bench.py(v1)와 무엇이 다른가
| | v1 | v2 |
|---|---|---|
| 문항 | rag_eval(지문 낱말 그대로) · facts(SFT에서 외운 답) | **B: SFT에 없는 위키 문서에서 새로 만든 자연 질문** + A·C(기존, 비교용) |
| 판정 | 정답 문장 낱말 절반 (짧게 맞힌 답 탈락) | 문항별 **정답 핵심어**(별칭 허용). 핵심어마다 별칭 하나라도 답에 있으면 통과 |
| 검색 | BM25 하나 | bm25 · hybrid · rerank 교체 (retrieve.py) |
| 지표 | 정답률 | 문서 적중 · **넘긴 지문에 정답이 있나** · 정답률 · 질문당 시간 · 기준 조건 대비 McNemar |

세트 (data/bench/)
| 세트 | 문항 | 정답 지문 | 무엇을 보나 |
|---|---|---|---|
| B | v2_setB_S/L.jsonl (토막글 · 긴 문서, 후보 v2_candidates.jsonl) | 있음 | 본 지표. 검색·읽기 개선이 여기서 보여야 한다 |
| A | wiki_gold_eval_v2 facts 200 (+ v2_keys_AC 핵심어) | 없음 | 회귀 확인. 답을 SFT에서 외웠다 — 하네스가 외운 답을 망치지 않나 |
| C_stub · C_rag | wiki_gold_eval_v2 stub_haiku 90 · rag_eval 200 | C_rag만 있음 | 이전 결과와 이어 보기. 질문이 지문 낱말을 써서 검색이 쉽다 |

조건: bare(도구 금지, 외운 답) · gold(정답 문단) · bm25 · hybrid · rerank, 이름 뒤 `_c`는 지문 압축
(질문과 2-gram이 많이 겹치는 문장 --keep개만, bench.compress). 검색 조건은 모두 상위 1개 문단을 넘기고
라우팅은 search로 고정한다(라우팅 오류는 따로 잰다). 생성은 탐욕(temp≈0)이라 결정적 — 반복 실행 대신
Wilson 구간과 짝 McNemar로 판단한다.
"""
import argparse
import json
import math
import os
import re
import time

import _paths                                    # noqa: F401

ROOT = _paths.ROOT
BENCH = os.path.join(ROOT, 'data/bench')
SETS = ('B', 'A', 'C_stub', 'C_rag')
COND_ALL = ('bare', 'gold', 'gold_c', 'bm25', 'bm25_c', 'hybrid', 'hybrid_c', 'rerank', 'rerank_c')
COND_DEFAULT = COND_ALL
REF = 'bm25'


def norm(s):
    return re.sub(r'[\s,·]', '', s or '')


def keys_ok(text, keys):
    t = norm(text)
    return bool(keys) and all(any(norm(a) and norm(a) in t for a in el) for el in keys)


def clean_keys(keys, q):
    """질문에 들어 있는 별칭은 뺀다 — 남겨 두면 질문을 따라 적기만 해도 통과한다. 빈 항목이 생기면 문항을 버린다(None)."""
    qn, out = norm(q), []
    for el in keys or []:
        kept = [a for a in el if norm(a) and norm(a) not in qn]
        if not kept:
            return None
        out.append(kept)
    return out or None


def load_sets(names):
    out = {}
    if 'B' in names:
        cand = {json.loads(l)['cid']: json.loads(l) for l in open(os.path.join(BENCH, 'v2_candidates.jsonl'), encoding='utf-8')}
        rows = []
        for part in ('S', 'L'):
            path = os.path.join(BENCH, 'v2_setB_{}.jsonl'.format(part))
            for line in open(path, encoding='utf-8'):
                r = json.loads(line)
                keys = None if r.get('skip') else clean_keys(r.get('keys'), r.get('q', ''))
                if not keys:
                    continue
                c = cand[r['cid']]
                rows.append(dict(id=r['cid'], q=r['q'], keys=keys, gold=r.get('gold') or [c['title']],
                                 passage=c['paragraph'], title=c['title'], kind=c['kind'], pos=c['para_pos']))
        out['B'] = rows
    if {'A', 'C_stub', 'C_rag'} & set(names):
        v2 = [json.loads(l) for l in open(os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'), encoding='utf-8')]
        rag = [json.loads(l) for l in open(os.path.join(ROOT, 'data/sft/rag_eval.jsonl'), encoding='utf-8')]
        for line in open(os.path.join(BENCH, 'v2_keys_AC.jsonl'), encoding='utf-8'):
            k = json.loads(line)
            k['keys'] = clean_keys(k.get('keys'), k.get('q', ''))
            if k['set'] not in names or not k['keys']:
                continue
            if k['src_file'] == 'rag_eval.jsonl':
                s = rag[k['row']]
                row = dict(id='rag-{}'.format(k['row']), q=s['q'], keys=k['keys'], gold=[s['title']],
                           passage=s['passage'], title=s['title'], kind='rag', pos='-')
            else:
                s = v2[k['row']]
                row = dict(id='v2-{}'.format(k['row']), q=s['q'], keys=k['keys'], gold=s['gold'],
                           passage=None, title=s['gold'][0], kind=s.get('gold_kind'), pos='-')
            out.setdefault(k['set'], []).append(row)
    return out


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar(b, c):
    """정확 이항 McNemar 양측 p (b: 기준 틀림→조건 맞음, c: 기준 맞음→조건 틀림)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


class Runner:
    def __init__(self, lm, retrievers, keep):
        self.lm, self.ret, self.keep = lm, retrievers, keep

    def answer(self, cond, r):
        from bench import ans_bare, compress, fmt_result
        from eval_tools import read_answer
        if cond == 'bare':
            return ans_bare(self.lm, r, None)[0], None, None
        base, comp = cond.split('_')[0], cond.endswith('_c')
        if base == 'gold':
            title, passage = r['title'], r['passage']
        else:
            hits = self.ret[base](r['q'], 1)
            if not hits:
                return read_answer(self.lm, r['q'], 'search ' + r['q'].strip(), '(검색 결과 없음)'), None, ''
            title, passage, _ = hits[0]
        given = compress(r['q'], passage, self.keep) if comp else passage
        ans = read_answer(self.lm, r['q'], 'search ' + r['q'].strip(), fmt_result(title, given))
        return ans, title, given


def build_retrievers(conds):
    bases = {c.split('_')[0] for c in conds} - {'bare', 'gold'}
    if not bases:
        return {}
    from tools import Search
    import retrieve
    s = Search(os.path.join(ROOT, 'harness/data/wiki_ko_20261001'))
    out = {'bm25': s}
    if bases & {'hybrid', 'rerank'}:
        out['hybrid'] = retrieve.Hybrid(s)
        out['rerank'] = (retrieve.CrossRerank(out['hybrid']) if retrieve.rerank_available()
                         else retrieve.Rerank(out['hybrid']))
    return out


def report(name, rows, conds, out):
    lines = ['## {} · {}문항'.format(name, len(rows)),
             '{:<10} {:>6} {:>7} {:>14} {:>8} {:>8} {:>7}  {}'.format(
                 '조건', '정답', '정답률', '95% 구간', '지문적중', '문서적중', '초/문항', 'vs ' + REF)]
    summ = {}
    for c in conds:
        rs = [x[c] for x in rows if c in x]
        n = len(rs)
        k = sum(x['ok'] for x in rs)
        lo, hi = wilson(k, n)
        ph = [x['pass_hit'] for x in rs if x['pass_hit'] is not None]
        dh = [x['doc_hit'] for x in rs if x['doc_hit'] is not None]
        sec = sum(x['sec'] for x in rs) / max(1, n)
        cmp_ = ''
        if c != REF and all(REF in x for x in rows):
            b = sum((not x[REF]['ok']) and x[c]['ok'] for x in rows)
            w = sum(x[REF]['ok'] and not x[c]['ok'] for x in rows)
            cmp_ = '+{} −{} p={:.3f}'.format(b, w, mcnemar(b, w))
        fmt = lambda v: '{:.1f}%'.format(100 * sum(v) / len(v)) if v else '-'
        lines.append('{:<10} {:>6} {:>6.1f}% {:>14} {:>8} {:>8} {:>7.2f}  {}'.format(
            c, k, 100 * k / max(1, n), '{:.1f}~{:.1f}'.format(100 * lo, 100 * hi), fmt(ph), fmt(dh), sec, cmp_))
        summ[c] = dict(n=n, ok=k, acc=k / max(1, n), ci95=[lo, hi], pass_hit=(sum(ph) / len(ph)) if ph else None,
                       doc_hit=(sum(dh) / len(dh)) if dh else None, sec=sec)
    text = '\n'.join(lines)
    print(text, flush=True)
    out.write(text + '\n\n')
    return summ


def retrieval_only(sets, out_dir):
    from tools import Search
    import retrieve
    s = Search(os.path.join(ROOT, 'harness/data/wiki_ko_20261001'))
    hy = retrieve.Hybrid(s)
    rr = retrieve.CrossRerank(hy) if retrieve.rerank_available() else retrieve.Rerank(hy)
    T = hy.ps.titles
    res = {}
    for name, rows in sets.items():
        acc = {m: {1: 0, 5: 0, 'pass': 0} for m in ('bm25', 'hybrid', 'rerank')}
        for r in rows:
            bd, _ = hy.bm25_docs(r['q'])
            order = hy.ranked(r['q'])[0]
            for m, docs in (('bm25', bd), ('hybrid', order)):
                tt = [T[d] for d in docs]
                for k in (1, 5):
                    acc[m][k] += any(t in r['gold'] for t in tt[:k])
            for m, fn in (('bm25', s), ('hybrid', hy), ('rerank', rr)):
                hits = fn(r['q'], 1)
                acc[m]['pass'] += bool(hits) and keys_ok(hits[0][1], r['keys'])
            top = rr(r['q'], 5)
            acc['rerank'][1] += bool(top) and top[0][0] in r['gold']
            acc['rerank'][5] += any(t in r['gold'] for t, _, _ in top)
        n = len(rows)
        res[name] = {m: {kk: v / n for kk, v in d.items()} for m, d in acc.items()}
        print('{} · {}문항'.format(name, n))
        for m, d in acc.items():
            print('  {:<7} 문서 R@1 {:5.1f}%  R@5 {:5.1f}%  상위1 문단에 정답 {:5.1f}%'.format(
                m, 100 * d[1] / n, 100 * d[5] / n, 100 * d['pass'] / n), flush=True)
    json.dump(res, open(os.path.join(out_dir, 'retrieval.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--sets', default=','.join(SETS))
    ap.add_argument('--cond', default=','.join(COND_DEFAULT))
    ap.add_argument('--n', type=int, default=0, help='세트별 앞에서 n개만 (0이면 전부)')
    ap.add_argument('--keep', type=int, default=3, help='압축 조건에서 남길 문장 수')
    ap.add_argument('--retrieval-only', action='store_true')
    ap.add_argument('--out', help='결과 폴더. 기본 runs/bench2/<체크포인트 이름>')
    a = ap.parse_args()
    names = a.sets.split(',')
    sets = load_sets(names)
    if a.n:
        sets = {k: v[::max(1, len(v) // a.n)][:a.n] for k, v in sets.items()}

    if a.retrieval_only:
        out_dir = a.out or os.path.join(ROOT, 'runs/bench2/retrieval')
        os.makedirs(out_dir, exist_ok=True)
        retrieval_only(sets, out_dir)
        return

    from gen import LM
    if not a.ckpt:
        ap.error('--ckpt가 필요하다 (--retrieval-only가 아니면)')
    conds = a.cond.split(',')
    for c in conds:
        if c not in COND_ALL:
            ap.error('알 수 없는 조건: ' + c)
    lm = LM(a.ckpt, a.device)
    runner = Runner(lm, build_retrievers(conds), a.keep)
    out_dir = a.out or os.path.join(ROOT, 'runs/bench2', lm.name)
    os.makedirs(out_dir, exist_ok=True)
    print(lm.info(), '· 세트', {k: len(v) for k, v in sets.items()}, '· 조건', conds, flush=True)

    summary = dict(ckpt=a.ckpt, keep=a.keep, sets={})
    t_all = time.time()
    with open(os.path.join(out_dir, 'report.md'), 'w', encoding='utf-8') as rep:
        for name, rows in sets.items():
            recs = []
            with open(os.path.join(out_dir, 'rows_{}.jsonl'.format(name)), 'w', encoding='utf-8') as f:
                for i, r in enumerate(rows):
                    rec = dict(id=r['id'], q=r['q'], keys=r['keys'], gold_docs=r['gold'], kind=r['kind'], pos=r['pos'])
                    for c in conds:
                        if c.startswith('gold') and not r['passage']:
                            continue
                        t = time.time()
                        ans, title, given = runner.answer(c, r)
                        rec[c] = dict(ans=ans, ok=keys_ok(ans, r['keys']), title=title,
                                      doc_hit=None if title is None else title in r['gold'],
                                      pass_hit=None if given is None else keys_ok(given, r['keys']),
                                      sec=time.time() - t)
                    recs.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    if (i + 1) % 20 == 0:
                        print('  {} {}/{} · {:.1f}분'.format(name, i + 1, len(rows), (time.time() - t_all) / 60), flush=True)
            summary['sets'][name] = report(name, recs, [c for c in conds if any(c in x for x in recs)], rep)
    summary['minutes'] = (time.time() - t_all) / 60
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('{:.1f}분 → {}'.format(summary['minutes'], out_dir))


if __name__ == '__main__':
    main()
