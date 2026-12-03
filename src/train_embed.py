"""사전학습된 GPTv2를 검색용 임베딩 모델로 대조학습한다 (notes/30).

    .venv/bin/python -u src/train_embed.py --init runs/25_colab_71m/best.pt --run embed_75M_pilot --max-minutes 4
    .venv/bin/python -u src/train_embed.py --init runs/25_colab_71m/best.pt --run embed_75M --steps 3000
    python -m torch.distributed.run --standalone --nproc_per_node 2 -- src/train_embed.py \
        --init base_400M.pt --run 37_embed_400M --batch-size 256 --gc-chunk 16 --amp on --grad-ckpt --dyn-pad

입력 data/embed75/pairs_train.jsonl, pairs_val.jsonl (make_embed_pairs.py). --data-dir로 경로 변경 가능.
벡터 = 마지막 층(norm_f 뒤) 은닉 상태를 패딩 빼고 평균 → L2 정규화. LM head는 안 쓴다.
인과 마스크라 오른쪽 패딩은 앞 토큰 계산에 영향이 없다 — 평균에서만 빼면 된다.
질문은 "질문: ", 문서는 "문서: "를 앞에 붙여 두 역할을 구분한다 (E5의 query:/passage:).
손실 InfoNCE: 배치 B쌍의 코사인 유사도 행렬 S(B×B)를 τ로 나눠 행마다 정답이 대각선인 분류.
다른 쌍의 문서가 공짜 오답(in-batch negative)이라 배치가 클수록 신호가 세다.
배치는 질문형(rag) 쌍을 --rag-frac(기본 절반)만큼, 나머지를 위키 제목-본문 쌍으로 채운다. rag는 4,842쌍뿐이라 섞어 뽑으면
배치의 2%밖에 안 돼서, 평가 질문과 같은 말투를 거의 못 본다. 두 풀은 각각 섞어 돌며 다 쓰면 다시 섞는다.
--haiku-frac > 0이면 Haiku 예상 질문(요약문에 딸린 질문)을 따로 떼어 세 풀로 뽑는다. 한 풀로 합치면 41.7만 쌍이
기존 질문 4,842쌍을 덮어 토막글(원문) 검색이 크게 나빠졌다 (notes/30 §9).
--stub-frac > 0이면 토막글 질문 쌍(make_embed_pairs.py --stub)도 따로 떼어 네 풀로 뽑는다 (notes/30 §11).
--gc-chunk c: GradCache(notes/32). 배치 B를 c씩 잘라 그래디언트 없이 벡터만 모으고, B×B 손실의 벡터 그래디언트를 구한 뒤
조각별로 다시 인코딩해 (v·g).sum()을 역전파한다. 파라미터 그래디언트는 큰 배치를 한 번에 돌린 것과 같고 메모리는 조각만큼.
drop=0이라 두 번의 순전파가 같은 값을 낸다. M1에서 배치 16이 메모리 한계여서 오답이 15개뿐이었다.
DDP(torchrun): 모든 rank가 같은 시드로 전체 배치 B를 뽑은 뒤 자기 몫 B/W만 조각 인코딩하고, all_gather로 전체 B×D
벡터를 모아 전역 B×B InfoNCE의 벡터 그래디언트를 구한다. 이후 자기 몫만 역전파하고 파라미터 그래디언트를 all_reduce(SUM)
하면 단일 GPU에서 배치 B를 한 번에 돌린 것과 수학적으로 같은 기울기가 된다 (스텝당 통신 1회).
같은 제목이 한 배치에 두 번 들어오면 서로 오답이 돼 버리므로 배치는 제목이 겹치지 않게 뽑는다.
기본은 q_len·d_len까지 채운다 (고정 모양 — MPS 메모리 파편화 방지). CUDA에서는 --dyn-pad로 조각 안 최대 길이(8배수)까지만
채워 패딩 연산을 줄일 수 있다 (인과 마스크 + 패딩 제외 평균이라 벡터는 수치적으로 같다).
--amp on/auto: CUDA에서 fp16 autocast + GradScaler. model_v2의 qk_norm 덕에 fp16 오버플로를 막는다.
--grad-ckpt: 블록 활성값을 저장하지 않고 역전파 때 재계산 (400M + T4 15GB 안전장치).
--distill: KURE를 교사로 증류한다 (notes/31). 배치 B쌍마다 문서는 정답 B개 + KURE가 캐낸 어려운 오답 B개.
손실 = InfoNCE(학생, 대각선) + λ·KL(교사 분포 || 학생 분포). 교사 점수는 make_distill_data.py가 미리 저장한 KURE 벡터의 내적이라
학습 중 KURE를 돌리지 않는다. 문서가 2B개라 M1에서는 B=8(문서 16개)이 스왑 없는 크기다.
저장: runs/<run>/best.pt (val in-batch 정확도 최고), last.pt (옵티마이저·스텝 포함, --resume 이어 하기용),
--snap-every N이면 snap_N.pt (기본 fp16, --snap-fp32로 원본 정밀도). 체크포인트에 'embed' 설정을 같이 넣는다.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                      # noqa: E402
from model_v2 import GPTv2               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q_PREFIX, D_PREFIX = '질문: ', '문서: '


def load_base(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    tok = BPE([tuple(m) for m in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    model = GPTv2(cfg, drop=0.0)
    model.load_state_dict(ck['model'])
    return ck, tok, model.to(dev)


def batch_ids(tok, texts, prefix, max_len, dev, dyn_pad=False):
    seqs = [tok.encode(prefix + t)[:max_len] for t in texts]
    if dyn_pad:
        m = max((len(s) for s in seqs), default=1)
        T = min(max_len, max(8, ((m + 7) // 8) * 8))
    else:
        T = max_len
    idx = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T)
    for i, s in enumerate(seqs):
        n = min(len(s), T)
        idx[i, :n] = torch.tensor(s[:n], dtype=torch.long)
        mask[i, :n] = 1
    return idx.to(dev), mask.to(dev)


def embed(model, idx, mask):
    x = model.tok_emb(idx)
    f = model.freqs_cis[:idx.shape[1]]
    for blk in model.blocks:
        x = blk(x, f)
    x = model.norm_f(x)
    x = x.float()
    m = mask.float().unsqueeze(-1)
    v = (x * m).sum(1) / m.sum(1).clamp_min(1.0)
    return F.normalize(v, dim=-1)


class Batcher:
    """출처별 풀을 지정 비율로 섞어 제목 중복 없는 배치 B를 뽑는다. state_dict로 --resume 정확 복원."""
    def __init__(self, rows, B, rng, rag_frac, haiku_frac=0.0, stub_frac=0.0):
        self.rng = rng
        split = [s for s, f in (('haiku', haiku_frac), ('stub', stub_frac)) if f > 0]
        self.pools = {}
        for r in rows:
            s = r['src'] if r['src'] == 'wiki' or r['src'] in split else 'rag'
            self.pools.setdefault(s, []).append(r)
        fr = dict(rag=rag_frac, haiku=haiku_frac, stub=stub_frac)
        self.n = {s: round(B * fr[s]) if self.pools.get(s) else 0 for s in ['rag'] + split}
        self.n['wiki'] = B - sum(self.n.values())
        self.order = {}
        self.pos = {}
        for s, p in self.pools.items():
            if p:
                o = list(range(len(p)))
                self.rng.shuffle(o)
                self.order[s] = o
                self.pos[s] = 0

    def _next(self, src):
        o = self.order[src]
        i = self.pos[src]
        if i >= len(o):
            self.rng.shuffle(o)
            i = 0
        self.pos[src] = i + 1
        return self.pools[src][o[i]]

    def __next__(self):
        cur, seen = [], set()
        for src, k in self.n.items():
            got = 0
            while got < k:
                r = self._next(src)
                if r['title'] in seen:
                    continue
                cur.append(r)
                seen.add(r['title'])
                got += 1
        self.rng.shuffle(cur)
        return cur

    def state_dict(self):
        return dict(order={k: list(v) for k, v in self.order.items()}, pos=dict(self.pos), rng=self.rng.getstate())

    def load_state_dict(self, st):
        for k, v in st['order'].items():
            if k in self.order and len(v) == len(self.order[k]):
                self.order[k] = list(v)
                self.pos[k] = int(st['pos'][k])
        self.rng.setstate(st['rng'])


def batches(rows, B, rng, rag_frac, haiku_frac=0.0, stub_frac=0.0):
    b = Batcher(rows, B, rng, rag_frac, haiku_frac, stub_frac)
    while True:
        yield next(b)


def step_loss(model, tok, rows, a, dev, use_amp=False):
    qi, qm = batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev, a.dyn_pad)
    di, dm = batch_ids(tok, [r['d'] for r in rows], D_PREFIX, a.d_len, dev, a.dyn_pad)
    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
        qv = embed(model, qi, qm)
        dv = embed(model, di, dm)
    s = qv @ dv.T / a.tau
    target = torch.arange(len(rows), device=dev)
    return F.cross_entropy(s, target), (s.argmax(1) == target).float().mean().item()


def step_loss_gc(model, tok, rows, a, dev, use_amp=False, scaler=None, rank=0, world=1):
    """GradCache + (선택) DDP 전역 InfoNCE.

    world > 1이면 전역 배치 rows(길이 B)에서 각 rank가 자기 몫 B/world만 인코딩하고
    all_gather로 전역 (B, D) 벡터를 모아 전역 B×B InfoNCE 손실·벡터 그래디언트를 구한다.
    이후 각 rank가 자기 몫 조각만 역전파하면, 파라미터 그래디언트의 rank 합(all_reduce SUM)이
    단일 GPU에서 전역 배치 B를 한 번에 돌린 기울기와 정확히 같다.
    """
    B = len(rows)
    assert B % world == 0, 'batch_size({})는 world_size({})의 배수여야 한다'.format(B, world)
    local_b = B // world
    lo = rank * local_b
    hi = lo + local_b
    local_rows = rows[lo:hi]
    c = a.gc_chunk if a.gc_chunk > 0 else local_b
    cuts = list(range(0, local_b, c))

    # 조각별로 토크나이징 + 동적 패딩(dyn_pad=True일 때 각 조각 최대 길이까지만)
    q_chunks = [batch_ids(tok, [r['q'] for r in local_rows[st:st + c]], Q_PREFIX, a.q_len, dev, a.dyn_pad) for st in cuts]
    d_chunks = [batch_ids(tok, [r['d'] for r in local_rows[st:st + c]], D_PREFIX, a.d_len, dev, a.dyn_pad) for st in cuts]

    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
        q_loc = torch.cat([embed(model, idx, mask) for idx, mask in q_chunks])
        d_loc = torch.cat([embed(model, idx, mask) for idx, mask in d_chunks])

    if world > 1:
        import torch.distributed as dist
        q_list = [torch.empty_like(q_loc) for _ in range(world)]
        d_list = [torch.empty_like(d_loc) for _ in range(world)]
        dist.all_gather(q_list, q_loc)
        dist.all_gather(d_list, d_loc)
        q_all = torch.cat(q_list, dim=0)
        d_all = torch.cat(d_list, dim=0)
    else:
        q_all, d_all = q_loc, d_loc

    q_all = q_all.detach().float().requires_grad_()
    d_all = d_all.detach().float().requires_grad_()
    s = q_all @ d_all.T / a.tau
    target = torch.arange(B, device=dev)
    loss = F.cross_entropy(s, target)
    loss.backward()

    gq = q_all.grad[lo:hi].detach()
    gd = d_all.grad[lo:hi].detach()
    for chunks, g in ((q_chunks, gq), (d_chunks, gd)):
        for st, (idx, mask) in zip(cuts, chunks):
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                v = embed(model, idx, mask)
            surr = (v * g[st:st + c]).sum()
            if scaler is not None:
                scaler.scale(surr).backward()
            else:
                surr.backward()
    return loss.detach(), (s.argmax(1) == target).float().mean().item()


def step_loss_distill(model, tok, rows, a, dev, teach, use_amp=False):
    qi, qm = batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev, a.dyn_pad)
    di, dm = batch_ids(tok, [r['d'] for r in rows] + [r['neg_d'] for r in rows], D_PREFIX, a.d_len, dev, a.dyn_pad)
    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
        qv = embed(model, qi, qm)
        dv = embed(model, di, dm)
    s = qv @ dv.T / a.tau
    ix = torch.tensor([r['i'] for r in rows], device=dev)
    tq, td = teach['q'][ix], torch.cat([teach['p'][ix], teach['n'][ix]])
    t = (tq @ td.T) / a.tau_t
    target = torch.arange(len(rows), device=dev)
    ce = F.cross_entropy(s, target)
    kl = F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True, reduction='batchmean')
    return ce + a.distill_w * kl, (s.argmax(1) == target).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--max-minutes', type=float, default=0, help='0이면 시간 제한 없음')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--q-len', type=int, default=64)
    ap.add_argument('--d-len', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--min-lr', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--tau', type=float, default=0.05)
    ap.add_argument('--rag-frac', type=float, default=0.5, help='배치 중 질문형(rag·haiku) 쌍 비율')
    ap.add_argument('--haiku-frac', type=float, default=0.0,
                    help='0보다 크면 haiku 쌍을 별도 풀로 이 비율만큼 (rag는 --rag-frac만큼, 나머지 wiki)')
    ap.add_argument('--stub-frac', type=float, default=0.0, help='0보다 크면 토막글 질문 쌍(src=stub)을 별도 풀로 이 비율만큼')
    ap.add_argument('--data-dir', default='data/embed75', help='학습·검증 쌍 jsonl이 들어 있는 폴더')
    ap.add_argument('--train-file', default='pairs_train.jsonl', help='--data-dir 안의 학습 쌍 파일 (pairs_train_haiku.jsonl 등)')
    ap.add_argument('--distill', action='store_true', help='KURE 교사 증류 (data/embed75/distill*, notes/31)')
    ap.add_argument('--tau-t', type=float, default=0.05, help='교사 점수 온도')
    ap.add_argument('--distill-w', type=float, default=1.0, help='KL 항 가중치 λ')
    ap.add_argument('--gc-chunk', type=int, default=0, help='GradCache 조각 크기 (0이면 끄기, notes/32)')
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--snap-every', type=int, default=0, help='0보다 크면 N스텝마다 snap_N.pt 저장')
    ap.add_argument('--snap-fp32', action='store_true', help='snap 저장을 fp32로 (기본은 용량 절감용 fp16)')
    ap.add_argument('--save-minutes', type=float, default=0, help='0보다 크면 N분마다 last.pt 중간 저장')
    ap.add_argument('--resume', action='store_true', help='runs/<run>/last.pt가 있으면 이어 학습')
    ap.add_argument('--amp', default='auto', choices=('auto', 'on', 'off'),
                    help='CUDA fp16 autocast + GradScaler (auto = CUDA에서만 켬)')
    ap.add_argument('--grad-ckpt', action='store_true', help='블록 활성화 체크포인팅 (400M + T4 메모리 절감)')
    ap.add_argument('--dyn-pad', action='store_true', help='조각 내 최대 길이(8배수)까지만 패딩 (CUDA 권장)')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    ddp = 'RANK' in os.environ and 'WORLD_SIZE' in os.environ
    rank, world = 0, 1
    if ddp:
        import torch.distributed as dist
        gpu = torch.cuda.is_available() and a.device != 'cpu'
        dist.init_process_group('nccl' if gpu else 'gloo')
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get('LOCAL_RANK', 0))
        if gpu:
            torch.cuda.set_device(local)
        dev = 'cuda:{}'.format(local) if gpu else 'cpu'
    else:
        dev = a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    master = rank == 0
    is_cuda = str(dev).startswith('cuda')
    use_amp = (a.amp == 'on') or (a.amp == 'auto' and is_cuda)
    if use_amp and not is_cuda:
        use_amp = False
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    init_path = a.init if os.path.isabs(a.init) else os.path.join(ROOT, a.init)
    ck, tok, model = load_base(init_path, dev)
    if a.grad_ckpt:
        from torch.utils.checkpoint import checkpoint
        for blk in model.blocks:
            def wrap(orig):
                def f(x, fc, cache=None, pos=0):
                    if cache is None and torch.is_grad_enabled():
                        return checkpoint(orig, x, fc, use_reentrant=False)
                    return orig(x, fc, cache, pos)
                return f
            blk.forward = wrap(blk.forward)

    data_dir = a.data_dir if os.path.isabs(a.data_dir) else os.path.join(ROOT, a.data_dir)
    read = lambda n: [json.loads(l) for l in open(os.path.join(data_dir, n), encoding='utf-8')]
    train, val = read(a.train_file), read('pairs_val.jsonl')
    teach = None
    if a.distill:
        assert not ddp, '--distill은 단일 장치 전용'
        import numpy as np
        train = [dict(r, i=i) for i, r in enumerate(read('distill.jsonl'))]
        teach = {k: torch.from_numpy(np.load(os.path.join(data_dir, 'distill_t{}.npy'.format(k))).astype('float32')).to(dev)
                 for k in ('q', 'p', 'n')}
        assert all(len(v) == len(train) for v in teach.values())
    out = os.path.join(ROOT, 'runs', a.run)
    if master:
        os.makedirs(out, exist_ok=True)
        log = open(os.path.join(out, 'train.log'), 'a', encoding='utf-8')
    else:
        log = None

    def say(msg):
        if master:
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()

    enc_params = [p for n, p in model.named_parameters() if not n.startswith('head.')]
    opt = torch.optim.AdamW(enc_params, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)

    def lr_at(i):
        if a.warmup > 0 and i < a.warmup:
            return a.lr * (i + 1) / a.warmup
        frac = min(1.0, max(0.0, (i - a.warmup) / max(1, a.steps - a.warmup)))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * frac))

    embed_meta = dict(pool='mean', q_prefix=Q_PREFIX, d_prefix=D_PREFIX, q_len=a.q_len, d_len=a.d_len)

    def save(name, val_acc, step, full=False, fp16=False):
        if not master:
            return
        sd = {k: (v.detach().cpu().half() if fp16 and v.is_floating_point() else v.detach().cpu())
              for k, v in model.state_dict().items()}
        payload = {**{k: ck[k] for k in ('cfg', 'tokenizer', 'chars_per_token') if k in ck},
                   'model': sd, 'iter': step, 'val_acc': val_acc, 'init': a.init, 'embed': embed_meta}
        if full:
            payload['opt'] = opt.state_dict()
            payload['best'] = best
            payload['batcher'] = batcher.state_dict()
            if scaler is not None:
                payload['scaler'] = scaler.state_dict()
        tmp = os.path.join(out, name + '.tmp')
        dst = os.path.join(out, name)
        torch.save(payload, tmp)
        os.replace(tmp, dst)

    def evaluate():
        if not master:
            return 0.0
        model.eval()
        ev_bs = min(a.gc_chunk or a.batch_size, 32)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            qv, dv = [], []
            for s in range(0, len(val), ev_bs):
                rows = val[s:s + ev_bs]
                qv.append(embed(model, *batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev, a.dyn_pad)))
                dv.append(embed(model, *batch_ids(tok, [r['d'] for r in rows], D_PREFIX, a.d_len, dev, a.dyn_pad)))
            s = torch.cat(qv) @ torch.cat(dv).T
            acc = (s.argmax(1) == torch.arange(len(val), device=dev)).float().mean().item()
        model.train()
        if dev == 'mps':
            torch.mps.empty_cache()
        return acc

    batcher = Batcher(train, a.batch_size, rng, a.rag_frac, a.haiku_frac, a.stub_frac)
    step = 0
    best = -1.0
    last_path = os.path.join(out, 'last.pt')
    if a.resume and os.path.isfile(last_path):
        st_ck = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st_ck['model'])
        if 'opt' in st_ck:
            opt.load_state_dict(st_ck['opt'])
        if scaler is not None and 'scaler' in st_ck:
            scaler.load_state_dict(st_ck['scaler'])
        step = int(st_ck.get('iter', 0))
        best = float(st_ck.get('best', st_ck.get('val_acc', -1.0)))
        if 'batcher' in st_ck:
            batcher.load_state_dict(st_ck['batcher'])
        say('재개 {} · step {} · best {:.3f}'.format(last_path, step, best))

    say('init {} · {:.1f}M (enc {:.1f}M) · train {}쌍 · val {}쌍 · B={} (rag {:.0%} haiku {:.0%} stub {:.0%}) · '
        'q{} d{} · lr {} · τ {} · {} · world {} · amp {} · ckpt {} · dyn_pad {}'.format(
            a.init, sum(p.numel() for p in model.parameters()) / 1e6, sum(p.numel() for p in enc_params) / 1e6,
            len(train), len(val), a.batch_size, a.rag_frac, a.haiku_frac, a.stub_frac,
            a.q_len, a.d_len, a.lr, a.tau, dev, world, use_amp, a.grad_ckpt, a.dyn_pad))

    if step == 0:
        best = evaluate()
        say('step 0 · val in-batch 정확도 {:.3f} (val {}쌍 전체가 한 배치)'.format(best, len(val)))
    if ddp:
        import torch.distributed as dist
        dist.barrier()

    model.train()
    t0 = time.time()
    t_save = t0
    done = step >= a.steps
    start_step = step
    while not done:
        rows = next(batcher)
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        if a.gc_chunk or ddp:
            loss, acc = step_loss_gc(model, tok, rows, a, dev, use_amp=use_amp, scaler=scaler, rank=rank, world=world)
            if ddp:
                import torch.distributed as dist
                for p in enc_params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        else:
            loss, acc = (step_loss_distill(model, tok, rows, a, dev, teach, use_amp=use_amp) if a.distill
                         else step_loss(model, tok, rows, a, dev, use_amp=use_amp))
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
            opt.step()
        step += 1
        done_steps = step - start_step
        if step % 20 == 0 or done_steps <= 5:
            el = time.time() - t0
            say('step {}/{} · loss {:.3f} · 배치 정확도 {:.2f} · lr {:.2e} · {:.2f}초/스텝 · {:.1f}분'.format(
                step, a.steps, loss.item(), acc, opt.param_groups[0]['lr'], el / done_steps, el / 60))
        if a.eval_every and step % a.eval_every == 0:
            v = evaluate()
            say('step {} · val in-batch 정확도 {:.3f}'.format(step, v))
            if v > best:
                best = v
                save('best.pt', v, step)
        if a.snap_every and step % a.snap_every == 0:
            save('snap_{}.pt'.format(step), best, step, full=False, fp16=not a.snap_fp32)
            say('  snap_{}.pt 저장 ({})'.format(step, 'fp32' if a.snap_fp32 else 'fp16'))
        if a.save_minutes and time.time() - t_save >= a.save_minutes * 60:
            save('last.pt', best, step, full=True)
            t_save = time.time()
            say('  last.pt 중간 저장 (step {})'.format(step))
        if dev == 'mps' and step % 10 == 0:
            torch.mps.empty_cache()

        stop_now = step >= a.steps or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
        if ddp:
            import torch.distributed as dist
            flag = torch.tensor([1 if stop_now else 0], device=dev)
            dist.broadcast(flag, src=0)
            stop_now = bool(flag.item())
        if stop_now:
            done = True

    v = evaluate()
    if v > best:
        best = v
        save('best.pt', v, step)
    save('last.pt', v, step, full=True)
    say('끝 · step {} · val in-batch 정확도 마지막 {:.3f} · 최고 {:.3f} · {:.1f}분'.format(
        step, v, best, (time.time() - t0) / 60))
    if ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    if log is not None:
        log.close()


if __name__ == '__main__':
    main()
