"""벤치마크 v2 세트 B 재료 — 새 문항을 만들 위키 문단 표본을 뽑는다.

    .venv/bin/python harness/src/bench2_sample.py            # → data/bench/v2_candidates.jsonl

왜: 기존 평가셋은 (1) facts 200개의 답이 전부 SFT 사실 데이터에 있어 모델이 외운 것이고,
(2) rag_eval·stub_haiku는 지문 낱말을 그대로 쓴 질문이라 BM25가 쉽게 찾는다. 검색·읽기 개선을 재려면
SFT에 없는 문서에서 새로 만든 자연 질문이 필요하다. 이 스크립트는 그 문서·문단만 고른다(질문은 사람/교사가 쓴다).

고르는 규칙
| 묶음 | 문서 길이 | 문단 |
|---|---|---|
| 토막글 | 600~1,500자 | 문서 전체에서 150~700자 문단 하나 |
| 긴 문서 | 4,000자 이상 | 절반은 첫 문단, 절반은 뒤쪽 문단 (첫 문단만 쓰면 너무 쉽다) |
빼는 것: 기존 평가셋(wiki_gold_eval_v2·rag_eval)의 정답 문서, SFT 사실 데이터 답에 제목이 나오는 문서,
연도·날짜 제목, 목록형 문서(줄 대부분이 짧은 항목), 한글 비율 60% 미만 문단.
"""
import argparse
import json
import os
import random
import re

import _paths                                    # noqa: F401

ROOT = _paths.ROOT
WIKI = os.path.join(ROOT, 'data/cleaned/kowiki_20261001/wiki_ko.jsonl')
OUT = os.path.join(ROOT, 'data/bench/v2_candidates.jsonl')


def excluded_titles():
    ex = set()
    for name in ('wiki_gold_eval_v2.jsonl', 'wiki_gold_eval.jsonl'):
        for line in open(os.path.join(ROOT, 'data/sft', name), encoding='utf-8'):
            ex.update(json.loads(line)['gold'])
    for line in open(os.path.join(ROOT, 'data/sft/rag_eval.jsonl'), encoding='utf-8'):
        ex.add(json.loads(line)['title'])
    return ex


def facts_text():
    out = []
    for line in open(os.path.join(ROOT, 'data/sft/facts_train.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        out.append(r.get('answer', '') + ' ' + r.get('question', ''))
    return '\n'.join(out)


def hangul_ratio(s):
    letters = re.findall(r'[가-힣A-Za-z]', s)
    return sum('가' <= c <= '힣' for c in letters) / max(1, len(letters))


def listy(text):
    lines = [l for l in text.split('\n') if l.strip()]
    return len(lines) >= 6 and sum(len(l) < 40 for l in lines) / len(lines) > 0.5


def paragraphs(text):
    return [p.strip() for p in re.split(r'\n\s*\n', text) if 150 <= len(p.strip()) <= 700]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per', type=int, default=120, help='묶음별 후보 수 (만들다 버릴 몫 포함)')
    ap.add_argument('--seed', type=int, default=20261031)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    ex, ftxt = excluded_titles(), facts_text()
    pools = {'토막글': [], '긴 문서': []}
    with open(WIKI, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            n, t = r['n_chars'], r['title']
            kind = '토막글' if 600 <= n <= 1500 else '긴 문서' if n >= 4000 else None
            if not kind or t in ex or re.fullmatch(r'[\d년월일 ]+', t) or listy(r['text']):
                continue
            pools[kind].append(r)

    out = []
    for kind, pool in pools.items():
        rng.shuffle(pool)
        picked = 0
        for r in pool:
            if picked == a.per:
                break
            if len(r['title']) >= 2 and r['title'] in ftxt:
                continue
            ps = [p for p in paragraphs(r['text']) if hangul_ratio(p) >= 0.6]
            if not ps:
                continue
            if kind == '긴 문서' and picked % 2 == 1 and len(ps) > 1:
                pi = rng.randrange(1, len(ps))
            else:
                pi = 0
            out.append({'cid': '{}-{}'.format('S' if kind == '토막글' else 'L', picked), 'doc_id': r['id'],
                        'title': r['title'], 'kind': kind, 'n_chars': r['n_chars'],
                        'para_pos': 'lead' if pi == 0 else 'later', 'paragraph': ps[pi]})
            picked += 1
        print('{}: 후보 풀 {:,}편 → {}개'.format(kind, len(pool), picked))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('->', a.out, len(out))


if __name__ == '__main__':
    main()
