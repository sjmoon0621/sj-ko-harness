"""검색기 교체판 — BM25(지금 앱) · 혼합(BM25 + 75M 임베딩, RRF) · 혼합 + 문단 재정렬.

    import retrieve
    hy = retrieve.Hybrid(Search())               # [(title, text, score)] — Search와 같은 모양
    rr = retrieve.Rerank(hy)

세 검색기 모두 Search와 같은 호출 모양 `(q, k) -> [(title, text, score)]`이라 loop.py·bench2.py에서 바꿔 끼운다.

────────────────────────────────────────────────────────────────
혼합 (Hybrid)
────────────────────────────────────────────────────────────────
문서 순위 둘을 RRF(Σ 1/(60+순위))로 섞는다. eval_hybrid75.py(notes/32 §5, 67만 편 R@1 52.1%)와 같은 규칙:
  BM25 순위  = 300자 조각 검색 결과를 문서로 올려 처음 등장 순 (깊이 100)
  임베딩 순위 = 75M 임베딩(stubC) 질문 벡터 · 문서 벡터(data/wikisum/c75, 요약/원문 앞부분 256토큰) 내적 (깊이 100)
문서를 고른 뒤 넘길 문단: BM25가 그 문서에서 찾은 문단이 있으면 그 최고 점수 문단, 없으면(임베딩으로만 찾은 문서)
그 문서 문단 중 질문과 글자 2-gram이 가장 많이 겹치는 문단. 벡터 행 i = 색인 문서 번호 i (둘 다 위키 jsonl 순서).

────────────────────────────────────────────────────────────────
재정렬 (Rerank) — 1차안
────────────────────────────────────────────────────────────────
혼합 상위 n_docs개 문서에서 문서당 후보 문단 최대 per_doc개를 모아, 같은 75M 임베딩으로 질문·문단을 인코딩해
코사인 순으로 다시 줄 세운다. 학습이 필요 없는 bi-encoder 재정렬이다. 임베딩은 문서(요약) 단위로 학습돼서
문단 단위 비교에는 맞지 않을 수 있다 — 교차 인코더 리랭커를 따로 학습할지는 이 결과를 보고 정한다.
"""
import collections
import os
import re

import numpy as np
import torch

import _paths                                    # noqa: F401
from bm25 import query_terms
from index import top_passages
from tools import homonym_penalty, is_overview_query

RRF_K = 60
DEPTH = 100
DENSE_MIN = 0.67
DENSE_BM25_FLOOR = 0.62
DOT_CHUNK = 65536
EMB_CKPT = 'runs/embed_75M_stubC/last.pt'
EMB_VECS = 'data/wikisum/c75'


def _resolve_asset(path):
    return path if os.path.isabs(path) else os.path.join(_paths.ROOT, path)


def hybrid_available(search, ckpt=EMB_CKPT, vecs=EMB_VECS):
    """현재 색인과 짝이 맞는 임베딩 체크포인트·문서 벡터가 로컬에 있는지 확인한다."""
    if search is None:
        return False
    ckpt_path = _resolve_asset(ckpt)
    vecs_path = os.path.join(_resolve_asset(vecs), 'vecs.npy')
    if not (os.path.isfile(ckpt_path) and os.path.isfile(vecs_path)):
        return False
    try:
        v = np.load(vecs_path, mmap_mode='r')
        return v.ndim == 2 and len(v) == len(search.ps.titles)
    except Exception:
        return False


def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


class Encoder:
    """75M 임베딩 질문·문단 인코더 (train_embed.load_base + eval_embed75.encode_ours와 같은 규칙)."""
    def __init__(self, ckpt=EMB_CKPT, device='cpu'):
        import sys
        src_dir = os.path.join(_paths.ROOT, 'src')
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from train_embed import load_base, batch_ids, embed
        self._batch_ids, self._embed = batch_ids, embed
        ck, self.tok, self.model = load_base(_resolve_asset(ckpt), device)
        self.model.eval()
        self.dev = device
        e = ck.get('embed') or {}
        self.qp, self.ql = e.get('q_prefix', '질문: '), e.get('q_len', 64)
        self.dp, self.dl = e.get('d_prefix', '문서: '), e.get('d_len', 256)

    @torch.no_grad()
    def encode(self, texts, query):
        prefix, n = (self.qp, self.ql) if query else (self.dp, self.dl)
        idx, mask = self._batch_ids(self.tok, texts, prefix, n, self.dev)
        return self._embed(self.model, idx, mask).float().cpu().numpy()


class Hybrid:
    def __init__(self, search, encoder=None, vecs=EMB_VECS, depth=DEPTH, dense_min=DENSE_MIN):
        self.search, self.depth, self.dense_min = search, depth, dense_min
        self.bm, self.ps = search.bm, search.ps
        self.enc = encoder or Encoder()
        vecs_path = os.path.join(_resolve_asset(vecs), 'vecs.npy')
        v = np.load(vecs_path, mmap_mode='r')
        if len(v) != len(self.ps.titles):
            raise ValueError('문서 벡터 {}개 ≠ 색인 문서 {}개'.format(len(v), len(self.ps.titles)))
        # float16 mmap을 그대로 유지하고 질의 시 청크 내적한다 (RAM ~1.4GB 복사 방지).
        self.vecs = v
        self._last_bm25 = 0.0
        self._last_cos = 0.0

    def close(self):
        self.vecs = None

    def doc_passages(self, d):
        lo, hi = np.searchsorted(self.ps.doc, [d, d + 1])
        return range(int(lo), int(hi))

    def bm25_docs(self, q):
        docs, best = [], {}
        self._last_bm25 = 0.0
        for p, s in top_passages(self.bm, self.ps, query_terms(q), self.depth * 4):
            if not docs:
                self._last_bm25 = float(s)
            d = int(self.ps.doc[p])
            if d not in best:
                best[d] = p
                docs.append(d)
                if len(docs) == self.depth:
                    break
        return docs, best

    def _dot_all(self, qv):
        n = len(self.vecs)
        if self.vecs.dtype == np.float32:
            return self.vecs @ qv
        scores = np.empty(n, dtype=np.float32)
        for i in range(0, n, DOT_CHUNK):
            scores[i:i + DOT_CHUNK] = self.vecs[i:i + DOT_CHUNK].astype(np.float32) @ qv
        return scores

    def dense_docs(self, q, qv=None):
        qv = self.enc.encode([q], True)[0] if qv is None else qv
        n = len(self.vecs)
        if n == 0:
            self._last_cos = 0.0
            return [], qv
        s = self._dot_all(qv)
        k = min(self.depth, n)
        if k >= n:
            top = np.argsort(-s)
        else:
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
        self._last_cos = float(s[top[0]]) if len(top) else 0.0
        return [int(i) for i in top], qv

    def ranked(self, q):
        """(RRF 문서 순서, BM25 최고 문단 dict, 질문 벡터, RRF 점수 dict)."""
        bdocs, best = self.bm25_docs(q)
        ddocs, qv = self.dense_docs(q)
        sc = collections.defaultdict(float)
        for r in (bdocs, ddocs):
            for i, d in enumerate(r):
                sc[d] += 1 / (RRF_K + i + 1)
        for d in list(sc):
            pen = homonym_penalty(q, self.ps.titles[d])
            if pen < 1.0:
                sc[d] *= pen
        matcher = getattr(self.search, 'title_matches', None)
        if callable(matcher):
            for rank, d in enumerate(matcher(q)[:2]):
                title = self.ps.titles[d]
                if '(' not in title and (d in sc or is_overview_query(q, title)):
                    sc[d] += (1.6 if rank == 0 else 0.8) / (RRF_K + 1)
        return sorted(sc, key=lambda d: -sc[d]), best, qv, sc

    def best_passage(self, d, q, best):
        ps = list(self.doc_passages(d))
        if not ps:
            return None
        title = self.ps.titles[d]
        if is_overview_query(q, title):
            return ps[0]
        if d in best:
            return best[d]
        qb = set(query_terms(q)) or bigrams(q)
        return max(ps, key=lambda p: (len(qb & bigrams(self.ps[p][1])), -p))

    def is_relevant(self, hits, rag_min):
        if not hits:
            return False
        return self._last_cos >= self.dense_min or (
            self._last_bm25 >= float(rag_min) and self._last_cos >= DENSE_BM25_FLOOR
        )

    def __call__(self, q, k=3):
        order, best, _, sc = self.ranked(q)
        out = []
        for d in order:
            p = self.best_passage(d, q, best)
            if p is None:
                continue
            t, x = self.ps[p]
            out.append((t, x, sc[d]))
            if len(out) == k:
                break
        return out


class Rerank:
    def __init__(self, hybrid, n_docs=8, per_doc=3):
        self.hy, self.n_docs, self.per_doc = hybrid, n_docs, per_doc

    def is_relevant(self, hits, rag_min):
        return self.hy.is_relevant(hits, rag_min)

    def close(self):
        self.hy.close()

    def candidates(self, q, order, best):
        qb, cand = bigrams(q), []
        for d in order[:self.n_docs]:
            ps = list(self.hy.doc_passages(d))
            ps.sort(key=lambda p: -len(qb & bigrams(self.hy.ps[p][1])))
            picked = ([best[d]] if d in best else []) + [p for p in ps if p != best.get(d)]
            cand += picked[:self.per_doc]
        return cand

    def __call__(self, q, k=3):
        order, best, qv, _ = self.hy.ranked(q)
        cand = self.candidates(q, order, best)
        if not cand:
            return []
        texts = [self.hy.ps[p] for p in cand]
        pv = self.hy.enc.encode(['{} {}'.format(t, x) for t, x in texts], False)
        cos = pv @ qv
        top = np.argsort(-cos)[:k]
        return [(texts[i][0], texts[i][1], float(cos[i])) for i in top]
