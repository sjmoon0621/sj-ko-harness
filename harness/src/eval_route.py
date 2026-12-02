"""라우팅만 따로 — 훈련 템플릿 밖 질문 74개 (data/sft/route_eval.jsonl, 손으로 씀).

    .venv/bin/python harness/src/eval_route.py --ckpt runs/27_sft-tool-auto_75M/best.pt

eval_tools.py의 라우팅은 평가 질문이 훈련 템플릿과 같은 틀이라 "틀을 알아보는가"만 잰다.
여기는 말투·어순·단위를 바꾸고, 숫자·시간 단어가 있지만 다른 도구이거나 도구가 필요 없는 질문(tricky)을 섞었다.
비교: router(하네스 임시 라우터: 정규식·질문 단서·BM25 25) vs self(auto 모델의 첫 토큰). 생성은 이름까지만.
"""
import argparse
import collections
import json
import os

import _paths                                    # noqa: F401
from gen import LM
from tools import Search
from eval_tools import route_router, TOOLS

LABELS = ['calc', 'clock', 'search', 'none']


def route_self(lm, q):
    sp = lm.special
    ids = lm.encode_chat([('user', q)])
    out = list(lm.generate(ids, n=6, temp=0.0001, top_k=1, rep=1.0, stop={sp['end'], sp['eot'], sp['user']}))
    if not out or out[0] != sp['tool']:
        return 'none'
    name = lm.decode(out[1:]).strip().split(' ')[0]
    return name if name in TOOLS else '?'


def report(title, rows, pred):
    print('\n== {}'.format(title))
    ok = sum(p == r['tool'] for r, p in zip(rows, pred))
    print('전체 {:.1f}% ({}/{})'.format(ok / len(rows) * 100, ok, len(rows)))
    for tag in ('plain', 'tricky'):
        idx = [i for i, r in enumerate(rows) if r['tag'] == tag]
        k = sum(pred[i] == rows[i]['tool'] for i in idx)
        print('  {:<6} {:.1f}% ({}/{})'.format(tag, k / len(idx) * 100, k, len(idx)))
    print('  정답\\예측 ' + ''.join('{:>8}'.format(l) for l in LABELS + ['?']))
    for g in LABELS:
        c = collections.Counter(p for r, p in zip(rows, pred) if r['tool'] == g)
        print('  {:<9}'.format(g) + ''.join('{:>8}'.format(c.get(l, 0)) for l in LABELS + ['?']))
    miss = [(r, p) for r, p in zip(rows, pred) if p != r['tool']]
    for r, p in miss:
        print('    ✗ [{}→{}] {}'.format(r['tool'], p, r['q']))
    return ok / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(_paths.ROOT, 'data/sft/route_eval.jsonl'), encoding='utf-8')]
    search = Search()
    report('router (하네스 임시 라우터)', rows, [route_router(r['q'], search) or 'none' for r in rows])
    lm = LM(a.ckpt, a.device)
    if lm.special.get('tool') is not None:
        report('self ({})'.format(lm.name), rows, [route_self(lm, r['q']) for r in rows])


if __name__ == '__main__':
    main()
