"""모델 로드 + 샘플링 루프 (KV 캐시 · 생성 토큰만 반복 페널티 · <unk> 금지 · 허용 집합).

serve.py의 generate()를 하네스용으로 다시 쓴 것. 달라진 점:
  - KV 캐시 사용 (model_v2.generate와 같은 방식). 22M이라도 500토큰이면 캐시 없이는 135,460 토큰-순전파.
  - `allow`: 호출 전체에 허용할 토큰 집합을 제한하는 최소 훅. 단계별 문법 상태 머신은 아직 없다.
  - 토큰을 하나씩 yield 한다 (CLI에서 흘려 보여주기 위해).

페널티는 **생성한 토큰만** 깎는다. 프롬프트(지문)까지 깎으면 지문의 답을 못 베껴 와서 RAG가 죽는다
(run24 실측, serve.py 주석). CTRL 방식: 음수 logit은 곱하고 양수는 나눈다.
"""
import atexit
import codecs
import json
import os

import numpy as np
import torch
from torch.nn import functional as F

import _paths                                    # noqa: F401
from bpe import BPE
from model_v2 import GPTv2


class GenerationCancelled(Exception):
    pass


def checkpoint_tool_mode(ck, special, vocab_size):
    """체크포인트 도구 규격을 검증한다. tool_mode가 없으면 기존 텍스트 주입 모델이다."""
    mode = ck.get('tool_mode')
    if mode is None:
        return 'legacy'
    if mode not in ('forced', 'auto'):
        raise ValueError('알 수 없는 tool_mode: {}'.format(mode))
    required = ('user', 'assistant', 'eot', 'tool', 'end', 'result')
    for key in required:
        value = special.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < vocab_size:
            raise ValueError('도구 모델 특수 토큰이 없거나 범위를 벗어났다: ' + key)
    if len({special[key] for key in required}) != len(required):
        raise ValueError('도구 모델 특수 토큰 ID가 겹친다')
    return mode


def _resolve_device(device):
    if isinstance(device, str) and device.startswith('cuda') and torch.cuda.is_available():
        return device
    if device == 'mps' and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def _ckpt_name(ckpt):
    abs_path = os.path.abspath(ckpt)
    base = os.path.basename(abs_path)
    stem = os.path.splitext(base)[0]
    parent = os.path.basename(os.path.dirname(abs_path))
    if base == 'best.pt' and parent:
        return parent
    return '{}-{}'.format(parent, stem) if parent and parent not in ('models', 'runs') else stem


class LM:
    """LM(경로, 장치). 경로가 .gguf면 llama.cpp 엔진(GGUFLM)으로 만들어진다 — 호출부는 구분하지 않는다."""
    def __new__(cls, ckpt=None, *args, **kwargs):
        if cls is LM and str(ckpt).endswith('.gguf'):
            cls = GGUFLM
        return super().__new__(cls)

    def __init__(self, ckpt, device='cpu'):
        dev = _resolve_device(device)
        # last.pt 등 옵티마이저가 포함된 큰 체크포인트를 GPU/MPS에 통째로 올리지 않도록 CPU에서 로드 후 모델만 옮긴다.
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        if not isinstance(ck, dict) or not isinstance(ck.get('cfg'), dict) or not isinstance(ck.get('tokenizer'), dict):
            raise ValueError('체크포인트 metadata가 없다')
        meta, cfg = ck['tokenizer'], ck['cfg']
        if meta.get('kind') != 'bpe' or cfg.get('arch') != 'v2':
            raise ValueError('하네스는 arch v2 + BPE 체크포인트만 지원한다')
        for key in ('n_layer', 'n_embd', 'n_head', 'block_size', 'vocab_size'):
            if not isinstance(cfg.get(key), int) or cfg[key] <= 0:
                raise ValueError('잘못된 모델 설정: ' + key)
        if not isinstance(meta.get('vocab'), list) or not isinstance(meta.get('merges'), list):
            raise ValueError('잘못된 BPE tokenizer metadata')
        if len(meta['vocab']) != cfg['vocab_size']:
            raise ValueError('tokenizer/model vocab 크기가 다르다')
        special = ck.get('special') or {}
        for key in ('user', 'assistant', 'eot'):
            value = special.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < cfg['vocab_size']:
                raise ValueError('필수 특수 토큰이 없거나 범위를 벗어났다: ' + key)
        if len({special['user'], special['assistant'], special['eot']}) != 3:
            raise ValueError('user/assistant/eot 토큰 ID가 겹친다')
        tool_mode = checkpoint_tool_mode(ck, special, cfg['vocab_size'])
        if not isinstance(ck.get('model'), dict):
            raise ValueError('모델 state_dict가 없다')
        self.tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
        self.model = GPTv2(cfg, drop=0.0)
        self.model.load_state_dict(ck['model'])
        del ck
        self.model = self.model.to(dev)
        self.model.eval()
        self.dev, self.tdev, self.cfg, self.ckpt = dev, dev, cfg, ckpt
        self.block = cfg['block_size']
        self.special = special
        self.tool_mode = tool_mode
        self.ban = self.tok.unk_ids
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.name = _ckpt_name(ckpt)
        self._kv_ids = []
        self._kv_caches = None

    @property
    def supports_system(self):
        v = self.special.get('system')
        return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < self.cfg['vocab_size']

    def close(self):
        self._kv_ids = []
        self._kv_caches = None
        if getattr(self, 'dev', 'cpu') == 'mps' and hasattr(torch, 'mps'):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        elif isinstance(getattr(self, 'dev', 'cpu'), str) and self.dev.startswith('cuda') and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def info(self):
        c = self.cfg
        return "{} · {:.1f}M · {}층 {}차원 · vocab {:,} · 문맥 {} · {}".format(
            self.name, self.n_params / 1e6, c['n_layer'], c['n_embd'], c['vocab_size'], self.block, self.dev)

    def _start(self):
        return {'first': True, 'caches': None, 'pos': 0, 'ids': []}

    def _step(self, st, ids):
        """토큰 ids를 이어 넣고 마지막 자리의 logits(1차원 float)를 돌려준다.

        앞 호출과 같은 앞부분은 KV 캐시를 재사용한다 (auto 모드 첫 토큰 판별 → 본문 생성,
        도구 호출 → 결과 주입 → 답변 생성, 다중 턴 프리필 비용 절감).
        """
        if st.pop('first', False):
            kv_ids = getattr(self, '_kv_ids', None) or []
            kv_caches = getattr(self, '_kv_caches', None)
            keep = 0
            if kv_caches is not None and len(ids) > 1:
                lim = min(len(kv_ids), len(ids) - 1)
                while keep < lim and kv_ids[keep] == ids[keep]:
                    keep += 1
            if keep > 0:
                st['caches'] = [(pk[:, :, :keep, :], pv[:, :, :keep, :]) for pk, pv in kv_caches]
                st['pos'] = keep
                st['ids'] = list(ids[:keep])
                ids = ids[keep:]
            else:
                st['caches'] = self.model.empty_cache()
                st['pos'] = 0
                st['ids'] = []
        logits, st['caches'] = self.model(torch.tensor([ids], device=self.tdev), caches=st['caches'], pos=st['pos'])
        st['pos'] += len(ids)
        st['ids'].extend(ids)
        self._kv_ids = list(st['ids'])
        self._kv_caches = st['caches']
        return logits[0, -1, :].float()

    # ── 채팅 템플릿: [<|system|> sys] <|user|> q <|assistant|> a <|endoftext|> ...
    def encode_chat(self, turns, system=None):
        """turns: [(role, text), ...]. 마지막에 열린 <|assistant|>를 붙인다."""
        sp, ids = self.special, []
        sys_txt = (system or '').strip()
        if sys_txt and self.supports_system:
            ids += [sp['system']] + self.tok.encode(sys_txt)
        for role, text in turns:
            if role == 'system':
                if text and str(text).strip() and self.supports_system:
                    ids += [sp['system']] + self.tok.encode(str(text).strip())
            elif role == 'user':
                ids += [sp['user']] + self.tok.encode(text)
            elif role == 'assistant':
                ids += [sp['assistant']] + self.tok.encode(text) + [sp['eot']]
        return ids + [sp['assistant']]

    @torch.no_grad()
    def generate(self, ids, n=300, temp=0.7, top_k=50, rep=1.2, stop=None, allow=None,
                 cancel_event=None, stop_state=None, seed_gen=None):
        """ids(프롬프트)에 이어 최대 n토큰. 토큰 id를 하나씩 yield. stop 토큰은 내보내지 않는다.

        allow: 이 호출 동안 허용할 토큰 id 집합 (None이면 전부). 문법 제약용.
        seed_gen: 이전 호출에서 이미 생성된 토큰 id (반복 페널티 이어받기용).
        """
        if stop_state is not None:
            stop_state.clear()
            stop_state.update(token=None, exhausted=False)
        # <|user|>도 정지 토큰: 단일 턴만 배운 모델이 답 끝에 다음 user 턴을 이어 쓴다 (memory: multi-turn-sft-needed)
        stop = set(stop or [self.special.get('eot', 1), self.special.get('user', -1)])
        if not ids:
            raise ValueError('프롬프트가 비었다')
        if len(ids) + n > self.block:
            raise ValueError('문맥 초과: 프롬프트 {} + 생성 {} > {}'.format(len(ids), n, self.block))
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        st, cur = self._start(), list(ids)
        gen = list(seed_gen or ())
        allow_mask = None
        if allow is not None:
            allow_mask = torch.full((self.cfg['vocab_size'],), float('-inf'), device=self.tdev)
            allow_mask[list(allow)] = 0
        for _ in range(n):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            lg = self._step(st, cur)
            if gen and rep != 1.0:
                seen = torch.tensor(list(set(gen)), dtype=torch.long, device=lg.device)
                vals = lg[seen]
                lg[seen] = torch.where(vals < 0, vals * rep, vals / rep)
            lg = lg / max(1e-6, temp)
            if self.ban:
                lg[self.ban] = float('-inf')
            if allow_mask is not None:
                lg = lg + allow_mask
            if top_k:
                v, _ = torch.topk(lg, min(top_k, lg.numel()))
                lg[lg < v[-1]] = float('-inf')
            nx = int(torch.multinomial(F.softmax(lg, -1), 1))
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            if nx in stop:
                if stop_state is not None:
                    stop_state['token'] = nx
                break
            gen.append(nx)
            cur = [nx]
            yield nx
        else:
            if stop_state is not None:
                stop_state['exhausted'] = True

    def decode(self, ids):
        return self.tok.decode(ids).replace('<|endoftext|>', '')


class GGUFLM(LM):
    """to_gguf_qwen3.py --meta 로 만든 GGUF를 llama.cpp로 돌린다.

    토큰화는 우리 BPE로 하고 **토큰 id만** 넘긴다: llama.cpp 자체 토큰화는 우리와 다를 때가 있고(30개 중 3개),
    글자로 넘기면 특수 토큰이 쪼개질 수 있다. 샘플링은 LM.generate를 그대로 쓴다.
    """
    def __init__(self, ckpt, device='cpu'):
        meta_path = os.path.splitext(ckpt)[0] + '.meta.json'
        if not os.path.exists(meta_path):
            raise ValueError('GGUF 옆에 메타 파일이 없다: ' + meta_path)
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        cfg, special, tk = meta['cfg'], meta['special'], meta['tokenizer']
        if len(tk['vocab']) != cfg['vocab_size']:
            raise ValueError('tokenizer/model vocab 크기가 다르다')
        for key in ('user', 'assistant', 'eot'):
            if not isinstance(special.get(key), int) or not 0 <= special[key] < cfg['vocab_size']:
                raise ValueError('필수 특수 토큰이 없거나 범위를 벗어났다: ' + key)
        self.tool_mode = checkpoint_tool_mode(meta, special, cfg['vocab_size'])
        import llama_cpp
        self._api = llama_cpp
        self.llama = llama_cpp.Llama(ckpt, n_ctx=cfg['block_size'], n_gpu_layers=-1 if device == 'mps' else 0,
                                     verbose=False)
        if self.llama.n_vocab() != meta['n_vocab_gguf']:
            raise ValueError('GGUF와 메타 파일의 vocab 크기가 다르다')
        self.tok = BPE([tuple(m) for m in tk['merges']], list(tk['vocab']))
        self.dev, self.tdev, self.cfg, self.ckpt = device, 'cpu', cfg, ckpt
        self.block, self.special = cfg['block_size'], special
        self.ban, self.n_params = self.tok.unk_ids, meta['n_params']
        self.name = os.path.splitext(os.path.basename(ckpt))[0]
        self._kv = []
        atexit.register(self.close)             # 안 닫고 끝나면 Metal 해제 순서 때문에 종료 때 abort가 난다

    def close(self):
        atexit.unregister(self.close)
        llama = getattr(self, 'llama', None)
        if llama is not None:
            self.llama = None
            self._kv = []
            llama.close()

    def _start(self):
        return {'first': True}

    def _step(self, st, ids):
        if st.pop('first', False):          # 앞 호출과 같은 앞부분은 KV 캐시를 다시 쓴다 (도구 턴은 같은 대화를 2~3번 넣는다)
            keep = 0
            while keep < min(len(self._kv), len(ids) - 1) and self._kv[keep] == ids[keep]:
                keep += 1
            self._kv, self.llama.n_tokens, ids = ids[:keep], keep, ids[keep:]
        self.llama.eval(ids)
        self._kv = self._kv + list(ids)
        n = self.llama.n_vocab()
        ptr = self._api.llama_get_logits_ith(self.llama.ctx, -1)
        return torch.from_numpy(np.ctypeslib.as_array(ptr, shape=(n,)).copy()[:self.cfg['vocab_size']])


class Streamer:
    """토큰 → 화면 델타. 연속 바이트 폴백은 증분 UTF-8 디코더로 완성된 문자만 낸다."""
    def __init__(self, lm):
        self.lm, self.ids = lm, []
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._in_bytes = False

    def _flush_bytes(self, final=True):
        if not self._in_bytes:
            return ''
        text = self._decoder.decode(b'', final=final)
        if final:
            self._decoder.reset()
            self._in_bytes = False
        return text

    def feed(self, t):
        self.ids.append(t)
        tok = self.lm.tok
        value = tok.vocab[t] if 0 <= t < len(tok.vocab) else None
        byte = tok._byte_val.get(value) if value is not None and tok.byte_fallback else None
        if byte is not None:
            self._in_bytes = True
            return self._decoder.decode(bytes([byte]), final=False)
        return self._flush_bytes() + self.lm.decode([t])

    def finish(self):
        return self._flush_bytes()
