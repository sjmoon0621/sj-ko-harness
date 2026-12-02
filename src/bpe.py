"""
BPE 토크나이저 — 바닥부터

    # 훈련
    .venv/bin/python -u src/bpe.py train --vocab-size 8000

    # 확인
    .venv/bin/python src/bpe.py test -t "김독자는 성좌들의 시선을 느꼈다."

[[study_note/03-토큰과-임베딩]]에서 개념만 봤던 걸 실제로 돌린다.

────────────────────────────────────────────────────────────────
왜 글자(char) 기반인가 — GPT-2는 바이트(byte) 기반인데
────────────────────────────────────────────────────────────────
GPT-2는 UTF-8 바이트 256개에서 시작한다. 어떤 텍스트든 인코딩할 수 있는 대신,
한글 음절 하나가 **3바이트**라 "가"를 한 토큰으로 만드는 데만 병합을 써야 한다.
한국어 말뭉치에서는 초반 수천 번의 병합이 **음절을 다시 조립하는 데** 낭비된다.

우리는 **한글 음절을 기본 단위로** 시작한다. 병합 예산 전부를 형태소·어절에 쓸 수 있다.
대가: 학습 때 못 본 문자는 <unk>가 된다. (빈도 5회 미만은 어차피 제외하므로 실질 손해 없음)

────────────────────────────────────────────────────────────────
알고리즘 — 어절 빈도 기반 BPE
────────────────────────────────────────────────────────────────
말뭉치 716만 자를 매 병합마다 훑으면 느리다. 대신:

  1. 어절로 미리 쪼갠다 (pre-tokenize)      "그는 말했다" -> [" 그는", " 말했다"]
  2. 어절별 빈도를 센다                      {" 그는": 8123, ...}
  3. 각 어절을 글자 튜플로                   " 그는" -> (" 그", "는")
  4. 인접 쌍 빈도를 어절 빈도로 가중해 집계
  5. 최빈 쌍을 병합, **영향받은 어절만** 갱신

유니크 어절은 수십만 개뿐이라 716만 자를 훑는 것보다 훨씬 싸고, 결과는 완전히 같다.
"""
import argparse
import collections
import heapq
import json
import os
import re
import sys
import time

UNK = "<unk>"
EOT = "<|endoftext|>"
# 바이트 폴백 토큰 <0x00>~<0xFF>. 기본 문자에 없는 글자를 UTF-8 바이트로 쪼개 담는다.
# 이 256개가 vocab에 있으면 <unk>는 더 이상 생기지 않는다 (v5~). v3·v4에는 없다.
BYTE_TOK = ["<0x{:02X}>".format(b) for b in range(256)]
BYTE_SET = set(BYTE_TOK)

# 어절 분리 — 앞의 공백을 단어에 붙인다 (GPT-2 방식)
#   "말했다"(문장 첫머리)와 " 말했다"(문장 중간)를 다른 토큰으로 구분
#   -> 어절 경계 정보가 토큰 안에 담긴다
HANGUL = "가-힣ㄱ-ㅎㅏ-ㅣ"
SPLIT = re.compile(
    r" ?[" + HANGUL + r"]+"                      # 한글
    r"| ?[A-Za-z]+"                              # 라틴
    r"| ?[0-9]+"                                 # 숫자
    r"| ?[^\s" + HANGUL + r"A-Za-z0-9]+"         # 문장부호·한자·기호
    r"|\s+"                                      # 공백·개행 덩어리
)


def pretokenize(text):
    return SPLIT.findall(text)


class BPE:
    def __init__(self, merges=None, vocab=None):
        self.merges = merges or []                 # [(a, b), ...] 병합 순서
        self.vocab = vocab or []                   # id -> 토큰 문자열
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {tuple(p): i for i, p in enumerate(self.merges)}
        self._cache = {}
        self.byte_fallback = BYTE_TOK[0] in self.stoi      # v5~
        self._byte_val = {t: b for b, t in enumerate(BYTE_TOK)}

    # ────────────────────────────────────────────── 훈련
    @classmethod
    def train(cls, text, vocab_size, min_char_freq=5, verbose=True,
              no_digit_merge=False, byte_fallback=False):
        """no_digit_merge=True면 숫자가 든 쌍을 절대 병합하지 않는다.

        왜 필요한가 — bpe_v2(기본값 False)의 실측:

            37    -> '3','7'        123  -> '12','3'
            1000  -> '1','000'      45   -> ' 4','5'   (앞 공백이 붙는다)

        `123`이 두 토큰이고 `456`이 세 토큰이면 **자릿수가 대응되지 않는다.**
        받아올림을 배우려면 일의 자리끼리, 십의 자리끼리 맞물려야 하는데
        경계가 수마다 달라 알고리즘이 아니라 표를 외우게 된다.
        Llama 3가 숫자를 한 자리씩 쪼개는 이유가 이것이다.

        산술 데이터를 섞을 때는 반드시 켤 것. 끄면 데이터를 넣어도 학습되지 않는다.
        """
        word_freq = collections.Counter(pretokenize(text))
        if verbose:
            print("  어절 {:,}종 / {:,}개".format(
                len(word_freq), sum(word_freq.values())))

        # 기본 문자 — 희귀 문자는 <unk>로 (train_gpt.py와 같은 기준)
        char_freq = collections.Counter()
        for w, f in word_freq.items():
            for c in w:
                char_freq[c] += f
        base = sorted(c for c, f in char_freq.items() if f >= min_char_freq)
        keep = set(base)
        if verbose:
            print("  기본 문자 {:,}종 (빈도<{} 인 {}종 제외)".format(
                len(base), min_char_freq, len(char_freq) - len(base)))

        # 어절 -> 글자 튜플. 희귀 문자는 <unk> 또는 (폴백이면) UTF-8 바이트 토큰으로.
        # 바이트 토큰은 병합에 참여하지 않는다 — 안전망이지 어휘가 아니다 (SentencePiece와 같다).
        def expand(c):
            if c in keep:
                return (c,)
            if byte_fallback:
                return tuple(BYTE_TOK[b] for b in c.encode('utf-8'))
            return (UNK,)
        words, freqs = [], []
        for w, f in word_freq.items():
            words.append(tuple(t for c in w for t in expand(c)))
            freqs.append(f)

        # 쌍 빈도 + 역인덱스(쌍 -> 그 쌍을 가진 어절 번호)
        pair_cnt = collections.Counter()
        pair_at = collections.defaultdict(set)
        for i, syms in enumerate(words):
            f = freqs[i]
            for p in zip(syms, syms[1:]):
                pair_cnt[p] += f
                pair_at[p].add(i)

        heap = [(-c, p) for p, c in pair_cnt.items()]
        heapq.heapify(heap)

        n_extra = 256 if byte_fallback else 0
        n_merges = vocab_size - len(base) - n_extra - 2       # <unk>, <|endoftext|>
        if n_merges <= 0:
            sys.exit("vocab_size가 너무 작다. 기본 문자만 {}종.".format(len(base)))

        def digit_pair(p):
            return any(ch.isdigit() for ch in p[0] + p[1])

        def byte_pair(p):
            return p[0] in BYTE_SET or p[1] in BYTE_SET

        merges = []
        n_skip = 0
        for step in range(n_merges):
            best, cnt = None, 0
            while heap:                             # lazy deletion — 낡은 항목 건너뛰기
                negc, p = heapq.heappop(heap)
                if pair_cnt.get(p, 0) == -negc:
                    if no_digit_merge and digit_pair(p):
                        n_skip += 1                 # 버린다. 다시 올라와도 또 버린다.
                        continue
                    if byte_fallback and byte_pair(p):
                        continue                    # 바이트 토큰은 병합 안 함
                    best, cnt = p, -negc
                    break
            if best is None or cnt < 2:
                if verbose:
                    print("  병합 중단 — 남은 쌍 빈도 부족 (step {})".format(step))
                break
            if no_digit_merge and verbose and step == n_merges - 1:
                print("  숫자 쌍 {:,}회 거부 (한 자리씩 유지)".format(n_skip))

            merges.append(best)
            new_sym = best[0] + best[1]
            touched = set()

            for i in list(pair_at[best]):
                syms = words[i]
                if best not in set(zip(syms, syms[1:])):
                    continue                        # 역인덱스가 낡음
                f = freqs[i]
                for p in zip(syms, syms[1:]):       # 옛 쌍 제거
                    pair_cnt[p] -= f
                    if pair_cnt[p] <= 0:
                        pair_cnt.pop(p, None)
                    touched.add(p)

                out, j = [], 0                      # 실제 병합
                while j < len(syms):
                    if j < len(syms) - 1 and (syms[j], syms[j + 1]) == best:
                        out.append(new_sym)
                        j += 2
                    else:
                        out.append(syms[j])
                        j += 1
                syms = tuple(out)
                words[i] = syms

                for p in zip(syms, syms[1:]):       # 새 쌍 추가
                    pair_cnt[p] += f
                    pair_at[p].add(i)
                    touched.add(p)

            pair_at.pop(best, None)
            pair_cnt.pop(best, None)
            for p in touched:                       # 갱신된 쌍만 힙에 다시
                if p in pair_cnt:
                    heapq.heappush(heap, (-pair_cnt[p], p))

            if verbose and (step < 5 or (step + 1) % 1000 == 0):
                print("  병합 {:>5}: {!r} + {!r} -> {!r}  ({:,}회)".format(
                    step + 1, best[0], best[1], new_sym, cnt))

        vocab = [UNK, EOT] + base + (BYTE_TOK if byte_fallback else []) + [a + b for a, b in merges]
        return cls(merges, vocab)

    # ────────────────────────────────────────────── 인코딩
    def _encode_word(self, word):
        if word in self._cache:
            return self._cache[word]
        if self.byte_fallback:
            syms = []
            for c in word:
                if c in self.stoi:
                    syms.append(c)
                else:
                    syms.extend(BYTE_TOK[b] for b in c.encode('utf-8'))
        else:
            syms = [c if c in self.stoi else UNK for c in word]
        while len(syms) >= 2:
            # 병합 순서가 가장 이른(rank가 작은) 쌍부터 적용해야
            # 훈련 때와 같은 결과가 나온다
            at, best_rank = None, len(self.rank)
            for i, p in enumerate(zip(syms, syms[1:])):
                r = self.rank.get(p)
                if r is not None and r < best_rank:
                    at, best_rank = i, r
            if at is None:
                break
            syms[at:at + 2] = [syms[at] + syms[at + 1]]
        ids = [self.stoi.get(s, 0) for s in syms]
        self._cache[word] = ids
        return ids

    def encode(self, text):
        out = []
        for w in pretokenize(text):
            out.extend(self._encode_word(w))
        return out

    def decode(self, ids):
        if not self.byte_fallback:
            return "".join(self.vocab[i] if 0 <= i < len(self.vocab) else UNK
                           for i in ids)
        # 연속된 바이트 토큰을 모아 UTF-8로 되돌린다. 조각이 잘리면 U+FFFD.
        out, buf = [], []
        for i in ids:
            v = self.vocab[i] if 0 <= i < len(self.vocab) else UNK
            b = self._byte_val.get(v)
            if b is not None:
                buf.append(b)
            else:
                if buf:
                    out.append(bytes(buf).decode('utf-8', errors='replace')); buf = []
                out.append(v)
        if buf:
            out.append(bytes(buf).decode('utf-8', errors='replace'))
        return "".join(out)

    @property
    def eot_id(self):
        return 1

    @property
    def unk_ids(self):
        """<unk>를 품은 토큰 **전부**. id 0만이 아니다.

        _encode_word가 미지 문자를 문자열 "<unk>"로 바꾼 뒤 병합을 그대로
        적용하기 때문에, 연속된 미지 문자가 하나의 학습된 토큰이 된다:

            '튬튬'     -> [1373]  = '<unk><unk>'
            '國王面文'  -> [2819]  = '<unk><unk><unk><unk>'
            '한자(漢字)' -> ... 2472 = '(<unk><unk>)'

        bpe_v3(vocab 5,206) 기준 이런 토큰이 17개다. id 0만 세면 코퍼스의
        unk 비율을 0.120%로 보게 되는데 실제는 0.320%다 — **2.7배 과소평가.**
        생성에서 막을 때도 이 전부를 막아야 한다.
        """
        return [i for i, v in enumerate(self.vocab) if UNK in v]

    # ────────────────────────────────────────────── 저장 / 불러오기
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump({"merges": self.merges, "vocab": self.vocab},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        return cls([tuple(m) for m in d["merges"]], d["vocab"])


# ────────────────────────────────────────────────── CLI
SAMPLES = [
    "김독자는 성좌들의 시선을 느꼈다.",
    "[성좌, '심연의 흑염룡'이 경계합니다.]",
    "그럼 어떻게 할 생각이냐?",
    "진우는 조용히 게이트 안으로 걸어 들어갔다.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test"])
    ap.add_argument("--data", default="data/cleaned/webnovel/corpus.txt")
    ap.add_argument("--out", default="data/tokenizer/bpe.json")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--min-char-freq", type=int, default=5)
    ap.add_argument("-t", "--text", default=None)
    a = ap.parse_args()

    if a.cmd == "train":
        text = open(a.data, encoding="utf-8").read()
        print("말뭉치 {:,}자 · 목표 vocab {:,}\n".format(len(text), a.vocab_size))
        t0 = time.time()
        tok = BPE.train(text, a.vocab_size, a.min_char_freq)
        print("\n훈련 완료 {:.1f}분 · vocab {:,}".format(
            (time.time() - t0) / 60, len(tok.vocab)))
        tok.save(a.out)
        print("-> {}".format(a.out))

        ids = tok.encode(text)
        print("\n압축률: {:,}자 -> {:,}토큰 = {:.2f}자/토큰".format(
            len(text), len(ids), len(text) / len(ids)))
        print("char-level 대비 같은 block_size로 문맥 {:.2f}배\n".format(
            len(text) / len(ids)))
        for s in SAMPLES:
            print("  {}\n    -> {}".format(
                s, [tok.vocab[i] for i in tok.encode(s)]))
    else:
        tok = BPE.load(a.out)
        print("vocab {:,}\n".format(len(tok.vocab)))
        for s in ([a.text] if a.text else SAMPLES):
            ids = tok.encode(s)
            ok = "OK" if tok.decode(ids) == s else "왕복실패"
            print("  {}\n    {}자 -> {}토큰 [{}]: {}".format(
                s, len(s), len(ids), ok, [tok.vocab[i] for i in ids]))


if __name__ == "__main__":
    main()
