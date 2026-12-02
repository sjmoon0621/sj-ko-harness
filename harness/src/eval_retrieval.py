"""검색만 따로 — 정답 문서를 몇 위 안에 찾나 (Recall@k · MRR). 모델은 안 쓴다.

    .venv/bin/python harness/src/eval_retrieval.py --index harness/data/wiki_ko_20261001
    .venv/bin/python harness/src/eval_retrieval.py --index harness/data/wiki_ko          # 옛 색인과 비교

문항: data/sft/wiki_gold_eval.jsonl (facts_eval 짧은 자연 질문 200개 + 손으로 확정한 정답 문서 제목, notes/27).
정답 문서가 여러 개면 그중 하나만 찾아도 맞다. 순위는 **문서 단위** — 문단 결과에서 같은 문서는 처음 나온 것만 센다.
gold_kind(정답 문서가 토막글 / 긴 문서 / 색인에 없음)별로 따로 보고한다 — 요약 vs 원문 임베딩 편향 확인용 (notes/27 §3).
"""
import argparse
import collections
import json
import os

import _paths                                    # noqa: F401
from tools import Search

KS = (1, 5, 20)


def rank_docs(search, q, k):
    titles = []
    for t, _, _ in search(q, k * 4):
        if t not in titles:
            titles.append(t)
            if len(titles) == k:
                break
    return titles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True)
    ap.add_argument('--eval', default=os.path.join(_paths.ROOT, 'data/sft/wiki_gold_eval.jsonl'))
    ap.add_argument('--out', help='문항별 결과 jsonl')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.eval, encoding='utf-8')]
    search = Search(a.index)
    hit = collections.defaultdict(lambda: collections.Counter())
    rr = collections.defaultdict(float)
    n = collections.Counter()
    recs = []
    for r in rows:
        ranked = rank_docs(search, r['q'], max(KS))
        pos = next((i + 1 for i, t in enumerate(ranked) if t in r['gold']), None)
        for g in ('전체', r['gold_kind']):
            n[g] += 1
            for k in KS:
                hit[g][k] += pos is not None and pos <= k
            rr[g] += 1 / pos if pos else 0
        recs.append(dict(q=r['q'], gold=r['gold'], kind=r['gold_kind'], pos=pos, top5=ranked[:5]))
    print('{} · 문항 {}'.format(a.index, len(rows)))
    print('{:<10} {:>4} '.format('묶음', 'n') + ''.join('{:>8}'.format('R@{}'.format(k)) for k in KS) + '{:>8}'.format('MRR'))
    for g in ['전체'] + sorted(k for k in n if k != '전체'):
        print('{:<10} {:>4} '.format(g, n[g]) + ''.join('{:>7.1f}%'.format(hit[g][k] / n[g] * 100) for k in KS)
              + '{:>8.3f}'.format(rr[g] / n[g]))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
