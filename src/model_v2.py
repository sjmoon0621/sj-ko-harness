"""현대적 아키텍처 (Llama 계열) — 2019년 GPT-2 구성과 비교용

train_gpt.py의 GPT(v1)는 GPT-2(2019) 그대로다. 이 파일은 같은 파라미터 예산에서
**6년치 기법 개선**만 적용한 v2다. 데이터·크기를 고정하고 이것만 바꿔 비교한다.

────────────────────────────────────────────────────────────────
무엇이 바뀌었나
────────────────────────────────────────────────────────────────
| | v1 (GPT-2, 2019) | v2 (Llama 계열, 2023~) |
|---|---|---|
| 정규화 | LayerNorm (평균 빼기 + bias) | **RMSNorm** (bias 없음, 파라미터 절반) |
| 위치 | 학습되는 표 `pos_emb[T, C]` | **RoPE** (함수, 표 없음) |
| FFN | Linear -> GELU -> Linear (2개 표, 4d) | **SwiGLU** (3개 표, 8d/3) |
| 어텐션 | 헤드마다 개별 Linear | **융합 QKV + SDPA** |

**RoPE가 실용적으로 제일 크다.** v1은 위치가 표라서 SFT에서 문맥을 128->512로 늘릴 때
"128~511행을 새로 만들어야" 했다(run 05). RoPE는 위치의 **함수**라 그 작업 자체가 없다.

**SDPA(scaled_dot_product_attention)**는 정확도가 아니라 **속도** 개선이다.
v1은 헤드 8개를 파이썬 for로 돌며 각각 행렬곱했는데, v2는 한 번에 처리한다.
"""
import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """LayerNorm에서 **평균 빼기와 bias를 없앤** 것.

        LayerNorm : (x - mean) / std * g + b
        RMSNorm   : x / rms(x) * g          (rms = sqrt(mean(x^2)))

    평균을 빼는 연산이 사실상 기여하지 않는다는 것이 밝혀져(Zhang & Sennrich 2019)
    Llama 이후 표준이 됐다. 파라미터가 절반이고 연산도 적다.
    """
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(C))

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * rms) * self.weight


def rope_tables(head_dim, max_T, theta=10000.0, device=None):
    """RoPE용 cos/sin 표를 미리 계산.

    head_dim을 **d/2개의 2차원 쌍**으로 보고, 쌍마다 다른 주파수로 회전시킨다.
      쌍 0        빠르게 회전 -> 1~2 토큰 차이에 민감 (국소 거리)
      쌍 d/2      느리게 회전 -> 수백 토큰 차이를 구분 (전역 거리)
    주파수는 등비수열 theta^(-2i/d). study_note/09-위치-인코딩 참조.
    """
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_T, device=device).float()
    freqs = torch.outer(t, inv)                       # (T, hd/2)
    return torch.polar(torch.ones_like(freqs), freqs)   # 복소수 e^(i·freq)


def apply_rope(x, freqs_cis, pos=0):
    """x: (B, H, T, hd) 를 위치에 따라 회전시킨다. **복소수 곱으로 한 번에.**

    2D 회전은 복소수 곱셈과 같다:  (a + bi) * (cos + i·sin)
    직관적인 `stack`+`flatten` 구현은 메모리를 두 번 재배치해 MPS에서 15.1ms가 걸렸다.
    복소수로 하면 **1.1ms** — 14배 빠르다. (q·k 양쪽에 적용하므로 스텝당 28ms 절약)

    ⚠️ `pos`는 KV 캐시를 쓸 때 필수다. 캐시가 있으면 한 번에 토큰 **하나**만
    넣으므로 T=1이 되는데, pos 없이는 항상 위치 0의 회전이 적용된다.
    실제로는 위치 300인 토큰에 위치 0의 회전을 걸어도 **출력은 그럴싸하게 나오고
    품질만 조용히 나빠진다.** GGUF에서 rope 규약이 틀려도 top-1이 100% 일치했던
    것과 같은 종류의 함정이라, test_kv_cache.py로 반드시 대조한다.
    """
    T = x.shape[2]
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    f = freqs_cis[pos:pos + T].view(1, 1, T, -1)
    return torch.view_as_real(xc * f).flatten(-2).type_as(x)


class Attention(nn.Module):
    """융합 QKV + RoPE + SDPA. GQA(kv 헤드 축소) 선택 지원."""
    def __init__(self, C, n_head, n_kv_head, drop, qk_norm=False):
        super().__init__()
        assert C % n_head == 0 and n_head % n_kv_head == 0
        self.nh, self.nkv, self.hd = n_head, n_kv_head, C // n_head
        self.rep = n_head // n_kv_head
        self.wq = nn.Linear(C, n_head * self.hd, bias=False)
        self.wk = nn.Linear(C, n_kv_head * self.hd, bias=False)
        self.wv = nn.Linear(C, n_kv_head * self.hd, bias=False)
        self.wo = nn.Linear(C, C, bias=False)
        self.drop = drop
        # 헤드별 QK-Norm (run25~, fp16용). q·k를 head_dim 위에서 RMSNorm한 뒤 RoPE.
        # fp16은 최댓값 65,504라 q·k 내적이 넘치면 NaN — 정규화하면 내적이 head_dim
        # 안에 묶인다. bf16/fp32(M1)에서는 없어도 됐다. 학습률을 올릴 여지도 준다.
        # 헤드별로 두는 이유: Muon(notes/20)이 헤드를 가로지르는 정규화와 충돌한다.
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.hd)
            self.k_norm = RMSNorm(self.hd)

    def forward(self, x, freqs_cis, cache=None, pos=0):
        """cache가 주어지면 (k, v)를 이어붙이고 갱신된 캐시를 함께 돌려준다.

        인과 마스킹 덕에 과거 토큰의 k/v는 **뒤에 뭐가 붙어도 변하지 않는다.**
        캐시가 성립하는 유일한 근거다 (양방향 어텐션이면 불가능하다).
        q는 저장하지 않는다 — 이번 예측에만 쓰고 버린다.
        """
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, freqs_cis, pos), apply_rope(k, freqs_cis, pos)
        if cache is not None:
            pk, pv = cache
            if pk is not None:
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            new_cache = (k, v)                        # 복제 **전**의 것을 저장한다
        if self.rep > 1:                              # GQA: kv를 헤드 수만큼 복제
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        # ⚠️ is_causal=True는 질의와 키의 길이가 **같다**고 가정한다.
        #    캐시가 있으면 키가 pos만큼 더 길어서, 질의 0번이 과거 캐시를
        #    못 보게 가려버린다 (실측: 7토큰씩 넣으면 오차 1.05).
        #    그래서 캐시 사용 시에는 마스크를 직접 만든다:
        #      질의 i(절대 위치 pos+i)는 키 j <= pos+i 를 볼 수 있다.
        klen = k.shape[2]
        if cache is None or klen == T:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.drop if self.training else 0.0)
        elif T == 1:                                  # 미래가 없으니 마스크 불필요
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            qi = torch.arange(pos, pos + T, device=x.device).unsqueeze(1)
            kj = torch.arange(klen, device=x.device).unsqueeze(0)
            m = (kj <= qi).view(1, 1, T, klen)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        y = self.wo(y.transpose(1, 2).reshape(B, T, C))
        return (y, new_cache) if cache is not None else y


class SwiGLU(nn.Module):
    """표 3개(Gate, Up, Down). 파라미터를 맞추려면 폭을 2/3로 줄여야 한다.

        전통 FFN : 2 x 4d^2  = 8d^2   (Up, Down)
        SwiGLU   : 3 x (8/3)d^2 = 8d^2  (Gate, Up, Down)

    실무에서는 8d/3을 그대로 쓰지 않고 **multiple_of의 배수로 올림**한다.
    Tensor Core가 특정 크기 배수에서 가장 효율적이기 때문 (study_note/10-FFN).
    """
    def __init__(self, C, multiple_of=64):
        super().__init__()
        h = int(2 * (4 * C) / 3)
        h = multiple_of * ((h + multiple_of - 1) // multiple_of)
        self.w_gate = nn.Linear(C, h, bias=False)
        self.w_up = nn.Linear(C, h, bias=False)
        self.w_down = nn.Linear(h, C, bias=False)
        self.hidden = h

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, C, n_head, n_kv_head, drop, qk_norm=False):
        super().__init__()
        self.n1, self.n2 = RMSNorm(C), RMSNorm(C)
        self.attn = Attention(C, n_head, n_kv_head, drop, qk_norm)
        self.ffn = SwiGLU(C)
        self.drop = nn.Dropout(drop)

    def forward(self, x, freqs_cis, cache=None, pos=0):
        if cache is None:
            x = x + self.drop(self.attn(self.n1(x), freqs_cis))
            return x + self.drop(self.ffn(self.n2(x)))
        y, cache = self.attn(self.n1(x), freqs_cis, cache, pos)
        x = x + self.drop(y)
        return x + self.drop(self.ffn(self.n2(x))), cache


class GPTv2(nn.Module):
    """train_gpt.py의 GPT와 **같은 인터페이스**. forward(idx, targets) -> (logits, loss)"""
    def __init__(self, cfg, drop=0.1):
        super().__init__()
        C, T, V, L = (cfg['n_embd'], cfg['block_size'],
                      cfg['vocab_size'], cfg['n_layer'])
        H = cfg['n_head']
        KV = cfg.get('n_kv_head', H)                  # 기본은 GQA 없음(=MHA)
        self.block_size = T
        self.tok_emb = nn.Embedding(V, C)             # pos_emb 없음 — RoPE가 대신한다
        qk = bool(cfg.get('qk_norm', False))       # 구 체크포인트엔 키가 없다 → False
        self.z_loss = float(cfg.get('z_loss', 0.0))  # 0이면 기존과 동일
        self.blocks = nn.ModuleList([Block(C, H, KV, drop, qk) for _ in range(L)])
        self.norm_f = RMSNorm(C)
        self.head = nn.Linear(C, V, bias=False)
        # weight tying — 임베딩 비중이 크면(소형) 묶고, 작아지면(400M: 32k×1024 = 전체의 8.5%) 푼다.
        # notes/25 §1. 구 체크포인트엔 키가 없다 → 묶음(기존 동작).
        if cfg.get('tie_emb', True):
            self.head.weight = self.tok_emb.weight

        self.register_buffer('freqs_cis',
                             rope_tables(C // H, T, cfg.get('rope_theta', 10000.0)),
                             persistent=False)
        self.apply(self._init)
        # 깊이가 깊을수록 residual 분산이 커지므로 출력 투영을 1/sqrt(2L)로 줄인다
        for n, p in self.named_parameters():
            if n.endswith('wo.weight') or n.endswith('w_down.weight'):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * L))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, caches=None, pos=0):
        """caches를 주면 (logits, caches)를 돌려준다. 훈련 경로는 그대로다."""
        B, T = idx.shape
        x = self.tok_emb(idx)
        f = self.freqs_cis
        if caches is None:
            f = f[:T]
            for blk in self.blocks:
                x = blk(x, f)
            logits = self.head(self.norm_f(x))
            if targets is None:
                return logits, None
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            if self.z_loss > 0 and self.training:
                # z-loss (PaLM): log Z = logsumexp(logits)를 0 근처에 묶는다.
                # softmax의 분모가 fp16 범위를 넘지 않게 하고, logits가 통째로 떠다니는
                # 걸(loss엔 안 보이는 자유도) 막는다. 계수 1e-4가 표준.
                lz = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.z_loss * (lz ** 2).mean()
            return logits, loss
        new = []
        for blk, c in zip(self.blocks, caches):
            x, c = blk(x, f, c, pos)
            new.append(c)
        return self.head(self.norm_f(x)), new

    def empty_cache(self):
        """층마다 (k, v) 자리. 첫 호출에서 None이 실제 텐서로 채워진다."""
        return [(None, None) for _ in self.blocks]

    def grow_positions(self, new_T):
        """RoPE는 표를 늘릴 필요가 없다 — 주파수 식으로 다시 계산하면 끝.

        v1에서는 pos_emb 행을 새로 만들고 "학습된 0~127행 보존" 같은 고민을 해야 했다
        (run 05). 여기서는 이 함수 세 줄이 전부다.
        """
        hd = self.freqs_cis.shape[1] * 2
        self.freqs_cis = rope_tables(hd, new_T, device=self.tok_emb.weight.device)
        self.block_size = new_T
        return self

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=50, use_cache=True, eot=None,
                 ban=None):
        """KV 캐시를 쓰면 매 스텝 새 토큰 하나만 계산한다.

        캐시 없이는 토큰마다 전체 시퀀스를 다시 민다 —
        520토큰 생성이 1+2+...+520 = 135,460 토큰-순전파가 된다(캐시는 520).
        """
        if not use_cache:
            for _ in range(n):
                logits, _ = self(idx[:, -self.block_size:])
                idx = torch.cat((idx, self._pick(logits[:, -1, :], temperature, top_k, ban)), 1)
            return idx

        caches = self.empty_cache()
        cur, pos = idx, 0
        for _ in range(n):
            if pos + cur.shape[1] > self.block_size:  # 문맥을 넘기면 캐시를 버리고 재시작
                idx = idx[:, -self.block_size + 1:]
                caches, cur, pos = self.empty_cache(), idx, 0
            logits, caches = self(cur, caches=caches, pos=pos)
            pos += cur.shape[1]
            cur = self._pick(logits[:, -1, :], temperature, top_k, ban)
            idx = torch.cat((idx, cur), 1)
            if eot is not None and bool((cur == eot).all()):
                break
        return idx

    @staticmethod
    def _pick(logits, temperature, top_k, ban=None):
        """ban에 준 토큰 id는 절대 뽑히지 않는다.

        <unk>를 막는 데 쓴다. 코퍼스에 <unk>가 0.120% 섞여 있어서 모델이
        그 빈도 그대로 뱉는다(250토큰 답변의 25%에 최소 하나). 고장이 아니라
        훈련 분포를 재현하는 것이지만, 출력에 <unk>가 보여서 좋을 일은 없다.
        막으면 차선 토큰이 나온다 — 영향받는 건 생성 토큰의 0.12%뿐이다.

        근본 해결은 토크나이저 쪽이다(notes/17).
        """
        logits = logits / temperature
        if ban is not None:
            logits[:, ban] = -float('inf')          # top_k보다 **먼저** 막아야 한다
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], -float('inf'))
        return torch.multinomial(F.softmax(logits, -1), 1)
