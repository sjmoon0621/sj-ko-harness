"""BM25 — 키워드 검색 점수표 (직접 구현, numpy만).

    score(D, Q) = Σ_q  IDF(q) · tf·(k1+1) / (tf + k1·(1 − b + b·|D|/avg|D|))
    IDF(q)      = ln(1 + (N − df + 0.5) / (df + 0.5))

세 직관: 질문 단어가 많이 나오면 관련(tf) · 이득은 포화(k1) · 희귀 단어 일치가 더 중요(IDF)
· 긴 문단은 우연히 맞을 확률이 높으니 깎음(b). 유도는 없다. 경험식.

단어 = 우리 BPE 토큰(공백 제거·소문자). "광합성은"·"광합성이"가 같은 조각 '광합성'을
공유하므로 띄어쓰기 단위보다 조사 문제가 덜하다. 임베딩 모델이 생기면 1차 후보 생성용으로 남는다.

저장 형식 (npz): 역색인을 "단어별로 정렬된 postings" 한 줄로 편다 — CSR과 같은 구조.
    term_off[t] : term_off[t+1]  →  post_doc(문단 id) · post_tf(그 문단 안 빈도)
"""
import json
import math
import os
import re

import numpy as np

K1, B = 1.5, 0.75
_PUNCT = re.compile(r'^[\W_]+$')
_WORD = re.compile(r'[가-힣]+|[a-zA-Z]+|\d+')
_QUERY_STOP = frozenset({
    '얼마나', '얼마', '무엇', '무엇이야', '무엇인가', '무엇인가요', '뭐', '뭐야', '뭐예요', '뭐에요', '뭐지',
    '뭔가', '뭔지', '누구', '누구야', '누구예요', '누구에요', '누구지', '누구인가', '누구인가요', '누군지', '누군가',
    '언제', '언제야', '언제지', '어디', '어디야', '어디서', '어디에', '어떻게', '어때', '어떠한', '어떤',
    '왜', '몇', '어느', '무슨', '알려줘', '알려주세요', '알려주', '설명해줘', '설명해', '설명해주세요', '가르쳐줘',
    '돼', '되나', '되니', '될까', '있어', '있나', '있니', '인가', '인가요', '인지', '일까', '이야', '이에요',
    '예요', '에요', '정도', '대해', '대해서', '관해', '관해서', '좀', '혹시', '진짜', '정말',
})
_JOSA = re.compile(
    r'(?:에서부터|으로부터|로부터|에서는|에서의|에서도|까지는|까지의|까지도|에게서|'
    r'에서|까지|부터|으로|로써|로서|처럼|만큼|보다|한테|에게|에는|에도|과는|와는|이란|라는|'
    r'은|는|이|가|을|를|의|와|과|에|로|도|만)$'
)


def terms_bpe(tok, text):
    """단어 = BPE 토큰(공백 제거·소문자). 구두점만인 토큰은 버린다."""
    out = []
    for i in tok.encode(text):
        s = tok.vocab[i].strip().lower()
        if s and not _PUNCT.match(s):
            out.append(s)
    return out


def terms_bigram(text):
    """단어 = 한글 어절의 글자 2-gram (+ 영문·숫자는 통째). Lucene CJK 방식.

    '카터는' → 카터·터는,  '지미' → 지미,  '1924' → 1924.
    형태소 분석기 없이 조사를 흘려보내는 표준적인 방법. BPE 토큰은 고유명사가
    글자 단위로 쪼개져('지','미','카','터') 흔한 글자끼리 맞아 버렸다.
    """
    out = []
    for w in _WORD.findall(text):
        if w[0] < '가' or w[0] > '힣':
            out.append(w.lower())
        elif len(w) == 1:
            out.append(w)
        else:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


def query_terms(text):
    """검색 질의용 2-gram. 색인의 terms_bigram 형식은 유지하되, 질의의 조사·구어 질문어를 빼서
    희귀 조사 2-gram('산까'·'울과'·'돼')이 핵심 명사를 덮어쓰는 현상을 줄인다."""
    out = []
    for w in _WORD.findall(text):
        if w in _QUERY_STOP:
            continue
        if '가' <= w[0] <= '힣' and len(w) >= 3:
            stem = _JOSA.sub('', w)
            if len(stem) >= 2:
                w = stem
        if w in _QUERY_STOP:
            continue
        if w[0] < '가' or w[0] > '힣':
            out.append(w.lower())
        elif len(w) == 1:
            out.append(w)
        else:
            out.extend(w[i:i + 2] for i in range(len(w) - 1))
    return out


def terms_of(tok, text, mode='bigram'):
    return terms_bigram(text) if mode == 'bigram' else terms_bpe(tok, text)


class BM25:
    def __init__(self, vocab, term_off, post_doc, post_tf, doc_len):
        self.vocab = vocab                          # term 문자열 리스트
        self.stoi = {t: i for i, t in enumerate(vocab)}
        self.term_off = term_off
        self.post_doc = post_doc
        self.post_tf = post_tf
        self.doc_len = doc_len.astype(np.float32)
        self.N = len(doc_len)
        self.avg = float(self.doc_len.mean())
        df = np.diff(term_off).astype(np.float64)
        self.idf = np.log(1 + (self.N - df + 0.5) / (df + 0.5)).astype(np.float32)

    # ── 검색
    def search(self, terms, k=10):
        """terms: terms_of() 결과. (문단 id, 점수) 상위 k."""
        if not terms or self.N == 0 or k <= 0:
            return []
        score = np.zeros(self.N, dtype=np.float32)
        for t in set(terms):
            ti = self.stoi.get(t)
            if ti is None:
                continue
            a, z = self.term_off[ti], self.term_off[ti + 1]
            docs, tf = self.post_doc[a:z], self.post_tf[a:z].astype(np.float32)
            norm = K1 * (1 - B + B * self.doc_len[docs] / self.avg)
            score[docs] += self.idf[ti] * tf * (K1 + 1) / (tf + norm)
        if k >= self.N:
            top = np.argsort(-score)
        else:
            top = np.argpartition(-score, k)[:k]
            top = top[np.argsort(-score[top])]
        return [(int(d), float(score[d])) for d in top if score[d] > 0]

    # ── 저장 / 불러오기
    #    postings(6.5억 바이트)는 .npy로 따로 두고 mmap으로 연다 — 8GB 노트북에서 모델과 같이 살려면
    #    질문에 나온 단어의 구간만 페이지인하는 게 낫다. npz는 mmap이 안 된다.
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        for k in ('term_off', 'post_doc', 'post_tf'):
            np.save(os.path.join(d, 'bm25_' + k + '.npy'), getattr(self, k))
        np.save(os.path.join(d, 'bm25_doc_len.npy'), self.doc_len.astype(np.int32))
        json.dump(self.vocab, open(os.path.join(d, 'bm25_terms.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False)

    @classmethod
    def load(cls, d):
        f = lambda k, mm: np.load(os.path.join(d, 'bm25_' + k + '.npy'), mmap_mode=mm)
        vocab = json.load(open(os.path.join(d, 'bm25_terms.json'), encoding='utf-8'))
        return cls(vocab, f('term_off', None), f('post_doc', 'r'), f('post_tf', 'r'), f('doc_len', None))

def build(term_lists, tmp_path):
    """term_lists: 문단마다 단어 리스트를 내는 이터러블.

    메모리를 아끼려고 두 단계로 간다 (8GB 노트북 기준):
      1. 문단 순서대로 (term, doc, tf)를 디스크 memmap에 쌓는다
      2. term으로 안정 정렬해 CSR로 편다
    """
    stoi, vocab = {}, []
    doc_len = []
    n_post = 0
    tmp = open(tmp_path, 'wb')
    for d, terms in enumerate(term_lists):
        ids = []
        for t in terms:
            i = stoi.get(t)
            if i is None:
                i = len(vocab); stoi[t] = i; vocab.append(t)
            ids.append(i)
        ids = np.array(ids, dtype=np.int32)
        doc_len.append(len(terms))
        if len(terms) == 0:
            continue
        u, c = np.unique(ids, return_counts=True)
        rec = np.empty(len(u), dtype=[('t', np.int32), ('d', np.int32), ('f', np.uint16)])
        rec['t'], rec['d'], rec['f'] = u, d, np.minimum(c, 65535)
        rec.tofile(tmp)
        n_post += len(u)
    tmp.close()
    rec = np.memmap(tmp_path, dtype=[('t', np.int32), ('d', np.int32), ('f', np.uint16)], mode='r')
    order = np.argsort(rec['t'], kind='stable')
    post_doc = np.ascontiguousarray(rec['d'][order])
    post_tf = np.ascontiguousarray(rec['f'][order])
    df = np.bincount(rec['t'], minlength=len(vocab))
    term_off = np.concatenate([[0], np.cumsum(df)]).astype(np.int64)
    del rec, order
    os.remove(tmp_path)
    return BM25(vocab, term_off, post_doc, post_tf, np.array(doc_len, dtype=np.int32))

