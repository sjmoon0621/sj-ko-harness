"""75M GPTv2 기반 교차 인코더(Cross-Encoder) 리랭커 학습 (notes/45).

    .venv/bin/python -u src/train_rerank.py --init runs/25_colab_71m/best.pt --data-dir data/rerank75_smoke --run _smoke_rr --epochs 1 --batch-size 4
    python -m torch.distributed.run --standalone --nproc_per_node 2 -- src/train_rerank.py \
        --init base_75M.pt --data-dir data/rerank75 --run 36_rerank_75M --batch-size 16 --grad-accum 2 --epochs 3 --amp on --dyn-pad

구조 (RankLLaMA 방식):
  - 입력: "질문: {q}\n문서: {title} — {passage}" (질문 최대 q_len=80토큰, 전체 최대 max_len=384토큰)
  - GPTv2(인과 마스크) 마지막 유효 토큰(lengths - 1)의 norm_f 은닉 상태에 선형층 Linear(d, 1)을 얹어
    관련도 스칼라 점수 s 하나를 출력한다. (인과 마스크에서 마지막 토큰만 질문과 문단 전체를 본다.)
  - LM head는 학습·추론 모두 사용하지 않는다.
손실 (Listwise Softmax Cross-Entropy):
  - 각 그룹은 [정답 문단 1개, 어려운 오답 K개]로 구성된다 (cands[0]이 정답).
  - 그룹 점수 벡터 S(B × G)에 대해 F.cross_entropy(S, zeros)를 최소화한다.
DDP(torchrun):
  - 모든 rank가 같은 시드로 그룹 순서를 섞고 rank별로 B/W 그룹씩 처리한다.
  - 파라미터 기울기를 all_reduce(SUM) / world로 평균내 단일 GPU와 수학적으로 같은 업데이트를 수행한다.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                      # noqa: E402
from model_v2 import GPTv2               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Reranker(nn.Module):
    """GPTv2 백본 + 마지막 유효 토큰 스칼라 점수 헤드."""
    def __init__(self, cfg, drop=0.0):
        super().__init__()
        self.backbone = GPTv2(cfg, drop=drop)
        # Listwise softmax는 상수 이동에 불변이므로 bias 없이 가중치만 둔다.
        self.score_head = nn.Linear(cfg['n_embd'], 1, bias=False)
        nn.init.normal_(self.score_head.weight, mean=0.0, std=0.02)

    def forward(self, idx, lengths):
        x = self.backbone.tok_emb(idx)
        f = self.backbone.freqs_cis[:idx.shape[1]]
        for blk in self.backbone.blocks:
            x = blk(x, f)
        x = self.backbone.norm_f(x)
        last_pos = (lengths - 1).clamp_min(0)
        h = x[torch.arange(idx.shape[0], device=idx.device), last_pos]
        return self.score_head(h.float()).squeeze(-1)


def load_base_reranker(path, dev, drop=0.0):
    """사전학습 체크포인트(base_75M.pt 등)로 Reranker를 초기화한다."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    tok = BPE([tuple(m) for m in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    model = Reranker(cfg, drop=drop)
    model.backbone.load_state_dict(ck['model'])
    return ck, tok, model.to(dev)


def load_reranker(path, dev):
    """학습된 리랭커 체크포인트(best.pt 등)를 추론 모드로 불러온다."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    tok = BPE([tuple(m) for m in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    model = Reranker(cfg, drop=0.0)
    model.backbone.load_state_dict(ck['model'])
    model.score_head.load_state_dict(ck['score_head'])
    model.eval()
    return ck, tok, model.to(dev)


def encode_pair(tok, q, title, text, q_len=80, max_len=384):
    q_ids = tok.encode('질문: ' + (q or '').strip())[:q_len]
    body = ' '.join((text or '').split())
    d_ids = tok.encode('\n문서: {} — {}'.format((title or '').strip(), body))
    ids = (q_ids + d_ids)[:max_len]
    return ids if ids else [0]


def collate_seqs(seqs, max_len, dev, dyn_pad=True):
    if dyn_pad:
        m = max((len(s) for s in seqs), default=1)
        T = min(max_len, max(8, ((m + 7) // 8) * 8))
    else:
        T = max_len
    idx = torch.zeros(len(seqs), T, dtype=torch.long)
    lengths = torch.zeros(len(seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        n = min(len(s), T)
        idx[i, :n] = torch.tensor(s[:n], dtype=torch.long)
        lengths[i] = max(1, n)
    return idx.to(dev), lengths.to(dev)


@torch.no_grad()
def score_pairs(model, tok, q, pairs, dev, q_len=80, max_len=384, bs=16, use_amp=False, dyn_pad=True):
    """질문 q와 [(title, text), ...] 후보들의 관련도 점수 리스트를 반환한다."""
    if not pairs:
        return []
    seqs = [encode_pair(tok, q, t, x, q_len=q_len, max_len=max_len) for t, x in pairs]
    amp_ok = bool(use_amp and str(dev).startswith('cuda'))
    scores = []
    for s in range(0, len(seqs), bs):
        idx, lengths = collate_seqs(seqs[s:s + bs], max_len, dev, dyn_pad=dyn_pad)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_ok):
            sc = model(idx, lengths)
        scores.extend(sc.float().cpu().tolist())
    return scores


def pretokenize(groups, tok, q_len, max_len):
    """학습·검증 그룹을 한 번만 토크나이징해 둔다 (에폭 반복 시 CPU 병목 제거)."""
    out = []
    for g in groups:
        q = g['q']
        seqs = [encode_pair(tok, q, c['title'], c['text'], q_len=q_len, max_len=max_len) for c in g['cands']]
        out.append(seqs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--data-dir', default='data/rerank75')
    ap.add_argument('--run', required=True)
    ap.add_argument('--epochs', type=float, default=3.0)
    ap.add_argument('--batch-size', type=int, default=16, help='전역 그룹 배치 크기 (그룹당 8후보 → B*8 시퀀스)')
    ap.add_argument('--grad-accum', type=int, default=2, help='그래디언트 누적 마이크로배치 수')
    ap.add_argument('--q-len', type=int, default=80)
    ap.add_argument('--max-len', type=int, default=384)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--min-lr', type=float, default=3e-6)
    ap.add_argument('--warmup-frac', type=float, default=0.06)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--snap-every', type=int, default=0)
    ap.add_argument('--max-minutes', type=float, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--amp', default='auto', choices=('auto', 'on', 'off'))
    ap.add_argument('--grad-ckpt', action='store_true')
    ap.add_argument('--dyn-pad', action='store_true')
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

    # 모든 rank가 score_head를 같은 초기 가중치로 시작하도록 seed를 동일하게 둔다.
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    init_path = a.init if os.path.isabs(a.init) else os.path.join(ROOT, a.init)
    ck, tok, model = load_base_reranker(init_path, dev, drop=a.dropout)
    if ddp and a.dropout > 0:
        torch.manual_seed(a.seed + rank)
    if a.grad_ckpt:
        from torch.utils.checkpoint import checkpoint
        for blk in model.backbone.blocks:
            def wrap(orig):
                def f(x, fc, cache=None, pos=0):
                    if cache is None and torch.is_grad_enabled():
                        return checkpoint(orig, x, fc, use_reentrant=False)
                    return orig(x, fc, cache, pos)
                return f
            blk.forward = wrap(blk.forward)

    data_dir = a.data_dir if os.path.isabs(a.data_dir) else os.path.join(ROOT, a.data_dir)
    read = lambda fn: [json.loads(l) for l in open(os.path.join(data_dir, fn), encoding='utf-8')]
    t_tok = time.time()
    train_raw, val_raw = read('train.jsonl'), read('val.jsonl')
    G = len(train_raw[0]['cands'])
    assert all(len(g['cands']) == G for g in train_raw) and all(len(g['cands']) == G for g in val_raw), '그룹 후보 수 불일치'
    train_seqs = pretokenize(train_raw, tok, a.q_len, a.max_len)
    val_seqs = pretokenize(val_raw, tok, a.q_len, a.max_len)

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

    assert a.batch_size % world == 0, 'batch_size는 world의 배수여야 한다'
    local_b = a.batch_size // world
    assert local_b % a.grad_accum == 0, 'rank당 배치({})는 grad_accum({})의 배수여야 한다'.format(local_b, a.grad_accum)
    micro_b = local_b // a.grad_accum
    steps_per_ep = max(1, len(train_seqs) // a.batch_size)
    total_steps = max(1, int(round(steps_per_ep * a.epochs)))
    warmup = max(1, int(total_steps * a.warmup_frac))

    params = [p for n, p in model.named_parameters() if not n.startswith('backbone.head.')]
    decay = [p for p in params if p.dim() >= 2]
    nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.98))

    def lr_at(i):
        if i < warmup:
            return a.lr * (i + 1) / warmup
        frac = min(1.0, max(0.0, (i - warmup) / max(1, total_steps - warmup)))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * frac))

    rerank_meta = dict(q_len=a.q_len, max_len=a.max_len, group_size=G)

    def save(name, val_r1, val_mrr, step, full=False):
        if not master:
            return
        payload = {**{k: ck[k] for k in ('cfg', 'tokenizer', 'chars_per_token') if k in ck},
                   'model': {k: v.detach().cpu() for k, v in model.backbone.state_dict().items()},
                   'score_head': {k: v.detach().cpu() for k, v in model.score_head.state_dict().items()},
                   'rerank': rerank_meta, 'iter': step, 'val_r1': val_r1, 'val_mrr': val_mrr, 'init': a.init}
        if full:
            payload['opt'] = opt.state_dict()
            payload['best_mrr'] = best_mrr
            if scaler is not None:
                payload['scaler'] = scaler.state_dict()
        tmp = os.path.join(out, name + '.tmp')
        torch.save(payload, tmp)
        os.replace(tmp, os.path.join(out, name))

    def evaluate():
        if not master:
            return 0.0, 0.0, 0.0
        model.eval()
        tot_loss, r1, mrr = 0.0, 0, 0.0
        ev_b = max(1, min(8, micro_b * 2))
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            for s in range(0, len(val_seqs), ev_b):
                chunk = val_seqs[s:s + ev_b]
                flat = [seq for grp in chunk for seq in grp]
                idx, lengths = collate_seqs(flat, a.max_len, dev, dyn_pad=a.dyn_pad)
                sc = model(idx, lengths).view(len(chunk), G)
                loss = F.cross_entropy(sc, torch.zeros(len(chunk), dtype=torch.long, device=dev), reduction='sum')
                tot_loss += loss.item()
                order = torch.argsort(sc, dim=1, descending=True)
                pos_rank = (order == 0).nonzero(as_tuple=False)[:, 1] + 1
                r1 += int((pos_rank == 1).sum().item())
                mrr += float((1.0 / pos_rank.float()).sum().item())
        model.train()
        if dev == 'mps':
            torch.mps.empty_cache()
        n = max(1, len(val_seqs))
        return tot_loss / n, r1 / n, mrr / n

    step, best_mrr = 0, -1.0
    last_path = os.path.join(out, 'last.pt')
    if a.resume and os.path.isfile(last_path):
        st = torch.load(last_path, map_location='cpu', weights_only=False)
        model.backbone.load_state_dict(st['model'])
        model.score_head.load_state_dict(st['score_head'])
        if 'opt' in st:
            opt.load_state_dict(st['opt'])
        if scaler is not None and 'scaler' in st:
            scaler.load_state_dict(st['scaler'])
        step = int(st.get('iter', 0))
        best_mrr = float(st.get('best_mrr', st.get('val_mrr', -1.0)))
        say('재개 {} · step {} · best_mrr {:.4f}'.format(last_path, step, best_mrr))

    say('init {} · {:.1f}M · train {}그룹 · val {}그룹 (G={}) · 토크나이징 {:.1f}초 · B={} (accum {}) · '
        'steps {} ({:.1f}ep) · lr {} · {} · world {} · amp {} · dyn_pad {}'.format(
            a.init, sum(p.numel() for p in params) / 1e6, len(train_seqs), len(val_seqs), G,
            time.time() - t_tok, a.batch_size, a.grad_accum, total_steps, a.epochs, a.lr, dev, world, use_amp, a.dyn_pad))

    if step == 0:
        vl, vr1, vmrr = evaluate()
        best_mrr = vmrr
        say('step 0 · val loss {:.4f} · R@1 {:.1%} · MRR {:.4f}'.format(vl, vr1, vmrr))
    if ddp:
        import torch.distributed as dist
        dist.barrier()

    def group_stream():
        ep = 0
        while True:
            order = list(range(len(train_seqs)))
            random.Random(a.seed + ep).shuffle(order)
            ep += 1
            for s in range(0, len(order) - a.batch_size + 1, a.batch_size):
                yield [train_seqs[i] for i in order[s:s + a.batch_size]]

    stream = group_stream()
    for _ in range(step):
        next(stream)

    model.train()
    t0 = time.time()
    start_step = step
    while step < total_steps:
        grp_batch = next(stream)
        my_grps = grp_batch[rank * local_b:(rank + 1) * local_b]
        for pg in opt.param_groups:
            pg['lr'] = lr_at(step)
        opt.zero_grad(set_to_none=True)

        step_loss_val, step_hit = 0.0, 0
        for mi in range(a.grad_accum):
            sub = my_grps[mi * micro_b:(mi + 1) * micro_b]
            flat = [seq for grp in sub for seq in grp]
            idx, lengths = collate_seqs(flat, a.max_len, dev, dyn_pad=a.dyn_pad)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                sc = model(idx, lengths).view(micro_b, G)
                loss = F.cross_entropy(sc, torch.zeros(micro_b, dtype=torch.long, device=dev))
            step_loss_val += loss.item() / a.grad_accum
            step_hit += int((sc.argmax(dim=1) == 0).sum().item())
            scaled = loss / (a.grad_accum * world)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

        if ddp:
            import torch.distributed as dist
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        step += 1
        done_steps = step - start_step
        if step % 20 == 0 or done_steps <= 3:
            el = time.time() - t0
            say('step {}/{} · loss {:.4f} · 배치 R@1 {:.2f} · lr {:.2e} · {:.2f}초/스텝 · {:.1f}분'.format(
                step, total_steps, step_loss_val, step_hit / local_b,
                opt.param_groups[0]['lr'], el / done_steps, el / 60))
        if a.eval_every and step % a.eval_every == 0:
            vl, vr1, vmrr = evaluate()
            say('step {} · val loss {:.4f} · R@1 {:.1%} · MRR {:.4f}'.format(step, vl, vr1, vmrr))
            if vmrr > best_mrr:
                best_mrr = vmrr
                save('best.pt', vr1, vmrr, step)
        if a.snap_every and step % a.snap_every == 0:
            save('snap_{}.pt'.format(step), 0.0, best_mrr, step)
        if dev == 'mps' and step % 10 == 0:
            torch.mps.empty_cache()

        stop_now = step >= total_steps or (a.max_minutes and time.time() - t0 > a.max_minutes * 60)
        if ddp:
            import torch.distributed as dist
            flag = torch.tensor([1 if stop_now else 0], device=dev)
            dist.broadcast(flag, src=0)
            stop_now = bool(flag.item())
        if stop_now:
            break

    vl, vr1, vmrr = evaluate()
    if vmrr > best_mrr:
        best_mrr = vmrr
        save('best.pt', vr1, vmrr, step)
    save('last.pt', vr1, vmrr, step, full=True)
    say('끝 · step {} · val loss {:.4f} · R@1 {:.1%} · MRR {:.4f} (최고 {:.4f}) · {:.1f}분'.format(
        step, vl, vr1, vmrr, best_mrr, (time.time() - t0) / 60))
    if ddp:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    if log is not None:
        log.close()


if __name__ == '__main__':
    main()
