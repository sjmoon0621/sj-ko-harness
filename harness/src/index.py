"""위키 ko → 문단(≤1,000자) 단위 BM25 색인.   (하네스 `search` 도구의 지식 베이스)

    .venv/bin/python -u harness/src/index.py                 # 전체 (65,937편, 몇 분)
    .venv/bin/python -u harness/src/index.py --limit 2000    # 빠른 확인
    .venv/bin/python -u harness/src/index.py --query "광합성 과정"   # 색인 검색해 보기
    .venv/bin/python -u harness/src/index.py --wiki data/cleaned/kowiki_20261001/wiki_ko.jsonl \
        --out harness/data/wiki_ko_20261001         # 2026-10 전체 위키 (673,097편, 12분, 3.2GB)

출력: harness/data/wiki_ko/
    passages.txt      문단(≤1,000자) 한 줄씩 — 모델에 넣을 지문
    passages.npz      문단의 바이트 오프셋 · 문서 번호
    chunks.npy        검색 조각(≤300자) → 문단 번호   (BM25의 문서 = 조각)
    titles.json       문서 번호 → 제목
    bm25_*.npy, bm25_terms.json

**작은 조각으로 찾고, 그 조각이 속한 문단을 준다 (small-to-big, 2026-09-23).**
    문단: 빈 줄로 나눈 뒤 1,000자를 넘으면 문장 단위로 잘라 담고, 80자 미만 조각은 앞에 붙인다.
    조각: 각 문단을 같은 규칙으로 300자 단위로 다시 나눈다. 조각은 한 문단 안에만 있다.
검색은 조각으로 하고, 돌려주는 건 문단이다. RAG 평가 200문항 실측:

    | 방식                   | 정답 문서 | 근거 절반+ | 근거 전부 | 지문 길이 중앙값 |
    | 300자 조각을 그대로    | 82.5%     | 77.5%      | 55.5%     | ≤300자           |
    | 1,000자 문단으로 검색  | 69.5%     | 69.0%      | 49.5%     | 425자            |
    | 300자로 찾고 문단 반환 | 82.5%     | 82.0%      | 60.0%     | 688자            |

짧은 조각은 질문과 무관한 단어가 적어 BM25 순위가 정확하고, 긴 문단은 답 근거가 잘리지 않는다.
돌려주는 문단 길이(688자)가 RAG-SFT 훈련 지문(위키 문단 600~1,000자, 중앙값 693)과 맞는다 —
300자 조각만 줄 때는 훈련 질문의 66%가 답 근거를 300자 밖에 두고 있었다.
검색 단어에는 제목도 넣는다 — "지미 카터는 언제 태어났어"가 본문에 '카터'만 있는 조각도 찾도록.
"""
import argparse
import json
import os
import re
import time

import numpy as np

import _paths                                    # noqa: F401  (src/ 경로)
from bpe import BPE
from bm25 import BM25, build, terms_of

WIKI = os.path.join(_paths.ROOT, 'data/cleaned/wiki_v5/wiki_ko.jsonl')
TOKENIZER = os.path.join(_paths.ROOT, 'data/tokenizer/bpe_v5.json')
OUT = os.path.join(_paths.HDATA, 'wiki_ko')          # --terms에 따라 접미사가 붙는다
SENT = re.compile(r'(?<=[.?!。])\s+')


def _hard_chunks(text, max_chars):
    """문장 구분자가 없는 긴 덩어리도 max_chars 이하로 자른다."""
    out = []
    while len(text) > max_chars:
        cut = text.rfind(' ', 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        out.append(text)
    return out


def passages(text, max_chars=1000, min_chars=80):
    if max_chars < 1:
        raise ValueError('max_chars는 1 이상이어야 한다')
    out = []
    for para in text.split('\n\n'):
        para = ' '.join(para.split())
        if not para:
            continue
        chunks = [para] if len(para) <= max_chars else []
        if not chunks:                           # 긴 문단은 문장으로 채운다
            cur = ''
            for sentence in SENT.split(para):
                for s in _hard_chunks(sentence, max_chars):
                    if cur and len(cur) + 1 + len(s) > max_chars:
                        chunks.append(cur); cur = s
                    else:
                        cur = (cur + ' ' + s).strip()
            if cur:
                chunks.append(cur)
        for c in chunks:
            if out and len(c) < min_chars and len(out[-1]) + 1 + len(c) <= max_chars:
                out[-1] += ' ' + c                # 짧은 조각은 앞에 붙인다
            else:
                out.append(c)
    return out


class Passages:
    """passages.txt를 통째로 안 읽고 오프셋으로 한 줄씩 꺼낸다. ps[i]는 **문단** i.
    ps.parent[c]는 검색 조각 c가 속한 문단 번호 (chunks.npy가 없는 옛 색인이면 항등)."""
    def __init__(self, d):
        z = np.load(os.path.join(d, 'passages.npz'))
        self.off, self.doc = z['off'], z['doc']
        cp = os.path.join(d, 'chunks.npy')
        self.parent = np.load(cp) if os.path.exists(cp) else np.arange(len(self.doc), dtype=np.int32)
        with open(os.path.join(d, 'titles.json'), encoding='utf-8') as f:
            self.titles = json.load(f)
        self.f = open(os.path.join(d, 'passages.txt'), 'rb')
        self._fd = self.f.fileno()

    def close(self):
        if getattr(self, 'f', None) is not None:
            self.f.close()
            self.f = None
            self._fd = None

    def __len__(self):
        return len(self.doc)

    def __getitem__(self, i):
        start = int(self.off[i])
        size = int(self.off[i + 1] - start)
        if hasattr(os, 'pread') and self._fd is not None:
            raw = os.pread(self._fd, size, start)
        else:
            self.f.seek(start)
            raw = self.f.read(size)
        return self.titles[self.doc[i]], raw.decode('utf-8').rstrip('\n')


def build_index(a):
    tok = BPE.load(TOKENIZER)
    global OUT; OUT = OUT + ('' if a.terms == 'bigram' else '_' + a.terms)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    titles, off, doc, parent = [], [0], [], []
    ptxt = open(os.path.join(OUT, 'passages.txt'), 'wb')

    def gen():
        with open(WIKI, encoding='utf-8') as f:
            for di, line in enumerate(f):
                if a.limit and di >= a.limit:
                    break
                r = json.loads(line)
                titles.append(r['title'])
                tt = terms_of(tok, r['title'], a.terms)
                for p in passages(r['text'], a.max_chars):
                    b = (p + '\n').encode('utf-8')
                    pi = len(doc)
                    ptxt.write(b); off.append(off[-1] + len(b)); doc.append(di)
                    for c in passages(p, a.chunk_chars):      # 문단 안에서만 자른다 — 조각 → 문단이 하나로 정해진다
                        parent.append(pi)
                        yield tt + terms_of(tok, c, a.terms)
                if (di + 1) % 5000 == 0:
                    print("  {:,}편 · {:,}문단 · {:.1f}분".format(di + 1, len(doc), (time.time() - t0) / 60), flush=True)

    bm = build(gen(), os.path.join(OUT, '_tmp.bin'))
    ptxt.close()
    np.savez(os.path.join(OUT, 'passages.npz'), off=np.array(off, dtype=np.int64), doc=np.array(doc, dtype=np.int32))
    np.save(os.path.join(OUT, 'chunks.npy'), np.array(parent, dtype=np.int32))
    json.dump(titles, open(os.path.join(OUT, 'titles.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    bm.save(OUT)
    n = len(doc)
    print("\n색인 완료 · 문서 {:,} · 문단 {:,} · 검색 조각 {:,} · 단어 {:,} · postings {:,} · {:.1f}분".format(
        len(titles), n, len(parent), len(bm.vocab), len(bm.post_doc), (time.time() - t0) / 60))
    print("문단 길이 평균 {:.0f}자 · 단어 수 평균 {:.0f}".format(
        (off[-1] / max(1, n)) / 1.5, bm.avg))       # 한글 1자 ≈ 1.5바이트(UTF-8 3바이트·공백 섞임) 대략


def top_passages(bm, ps, terms, k):
    """조각으로 BM25 → 문단으로 올려 중복 제거. [(문단 번호, 그 문단 최고 조각 점수)] 상위 k."""
    out, seen = [], set()
    for c, s in bm.search(terms, k * 4):
        p = int(ps.parent[c])
        if p not in seen:
            seen.add(p); out.append((p, s))
            if len(out) == k:
                break
    return out


def query(q, k=5, mode='bigram'):
    tok = BPE.load(TOKENIZER)
    d = OUT + ('' if mode == 'bigram' else '_' + mode)
    bm = BM25.load(d); ps = Passages(d)
    terms = terms_of(tok, q, mode)
    print("단어:", terms)
    t0 = time.time()
    hits = top_passages(bm, ps, terms, k)
    print("검색 {:.1f}ms".format((time.time() - t0) * 1000))
    for i, (p, s) in enumerate(hits):
        title, text = ps[p]
        print("\n[{}] {:.2f}  《{}》 ({}자)\n    {}".format(i + 1, s, title, len(text), text[:300]))


def main():
    global WIKI, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='문서 수 제한 (빠른 확인용)')
    ap.add_argument('--max-chars', type=int, default=1000, help='돌려줄 문단 상한')
    ap.add_argument('--chunk-chars', type=int, default=300, help='검색 조각 상한')
    ap.add_argument('--query', help='색인을 만들지 않고 검색만')
    ap.add_argument('-k', type=int, default=5)
    ap.add_argument('--terms', default='bigram', choices=['bigram', 'bpe'], help='단어 단위. bigram=글자 2-gram, bpe=BPE 토큰')
    ap.add_argument('--wiki', default=WIKI, help='입력 문서 JSONL (한 줄 = {title, text})')
    ap.add_argument('--out', default=OUT, help='색인 폴더')
    a = ap.parse_args()
    WIKI, OUT = a.wiki, a.out
    if a.query:
        query(a.query, a.k, a.terms)
    else:
        build_index(a)


if __name__ == '__main__':
    main()
