"""고정 4-label decision backend를 gold JSONL로 평가한다.

입력의 각 줄은 ``{"text": "...", "label": "calc|clock|search|none"}`` 형식이다.
backend를 만든 뒤 첫 예제를 한 번 워밍업하고, 그 시간과 이후 예제의 지연시간을 분리한다.
검색기나 도구 가용성은 연결하지 않으므로 이 평가는 intent 분류까지만 잰다. 동봉한 한국어
smoke fixture는 배선과 출력 형식을 확인하는 용도이며 성능 근거가 아니다.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from decisions import LABELS, Decision, build_router


PREDICTIONS = LABELS + ('abstain',)
SMOKE_NOTE = '동봉 smoke fixture 결과는 배선 확인용이며 실제 성능의 근거가 아니다.'
EVALUATION_SCOPE = 'intent-only; no BM25/availability gating'


def load_gold(path: str | Path) -> list[dict[str, str]]:
    """빈 줄을 제외한 UTF-8 JSONL을 읽고 필수 필드를 엄격히 검증한다."""
    source = Path(path)
    rows: list[dict[str, str]] = []
    with source.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError('{}:{} JSON 오류: {}'.format(source, line_no, exc.msg)) from exc
            if not isinstance(raw, Mapping):
                raise ValueError('{}:{} object가 필요하다'.format(source, line_no))
            text = raw.get('text')
            label = raw.get('label')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('{}:{} 비어 있지 않은 text 문자열이 필요하다'.format(source, line_no))
            if label not in LABELS:
                raise ValueError('{}:{} label은 {} 중 하나여야 한다'.format(
                    source, line_no, ', '.join(LABELS)))
            rows.append({'text': text, 'label': label})
    if not rows:
        raise ValueError('{}에 평가 예제가 없다'.format(source))
    return rows


def _percentile(values: Sequence[float], quantile: float) -> float:
    """외부 통계 의존성 없이 nearest-rank percentile을 계산한다."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _f1(confusion: Mapping[str, Mapping[str, int]], label: str) -> float:
    true_positive = confusion[label][label]
    false_positive = sum(confusion[gold][label] for gold in LABELS if gold != label)
    false_negative = sum(confusion[label][pred] for pred in PREDICTIONS if pred != label)
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2.0 * true_positive / denominator


def evaluate(
    rows: Iterable[Mapping[str, str]],
    router: Callable[..., Decision],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """한 번 워밍업한 뒤 intent 분류를 재고 abstain을 오답으로 센다."""
    examples = list(rows)
    if not examples:
        raise ValueError('평가 예제가 없다')
    for index, row in enumerate(examples, 1):
        if not isinstance(row, Mapping) or row.get('label') not in LABELS \
                or not isinstance(row.get('text'), str):
            raise ValueError('{}번째 평가 예제 형식이 잘못됐다'.format(index))

    warmup_started = time.perf_counter_ns()
    warmup_decision = router(examples[0]['text'])
    warmup_ms = (time.perf_counter_ns() - warmup_started) / 1_000_000.0
    if not isinstance(warmup_decision, Decision):
        raise TypeError('router는 Decision을 반환해야 한다')

    confusion = {
        gold: {prediction: 0 for prediction in PREDICTIONS}
        for gold in LABELS
    }
    latencies_ms: list[float] = []
    correct = abstained = covered_correct = fallback_count = underlying_rejection_count = 0
    count = 0

    for row in examples:
        started = time.perf_counter_ns()
        decision = router(row['text'])
        latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
        if not isinstance(decision, Decision):
            raise TypeError('router는 Decision을 반환해야 한다')
        prediction = 'abstain' if decision.abstained else decision.label
        gold = row['label']
        confusion[gold][prediction] += 1
        count += 1
        if decision.abstained:
            abstained += 1
        elif decision.label == gold:
            correct += 1
            covered_correct += 1
        if decision.fallback:
            fallback_count += 1
        if decision.abstained or decision.fallback:
            underlying_rejection_count += 1

    covered = count - abstained
    per_label_f1 = {label: _f1(confusion, label) for label in LABELS}
    return {
        'scope': EVALUATION_SCOPE,
        'metadata': dict(metadata or {}),
        'count': count,
        'accuracy': correct / count,
        'macro_f1': statistics.fmean(per_label_f1.values()),
        'per_label_f1': per_label_f1,
        'final_abstain_count': abstained,
        'final_abstain_rate': abstained / count,
        'abstain_count': abstained,
        'abstain_rate': abstained / count,
        'fallback_count': fallback_count,
        'fallback_rate': fallback_count / count,
        'underlying_rejection_count': underlying_rejection_count,
        'underlying_rejection_rate': underlying_rejection_count / count,
        'coverage': covered / count,
        'covered_accuracy': None if covered == 0 else covered_correct / covered,
        'latency_ms': {
            'construction': None,
            'warmup': warmup_ms,
            'cold_path_total': None,
            'mean': statistics.fmean(latencies_ms),
            'p50': statistics.median(latencies_ms),
            'p95': _percentile(latencies_ms, 0.95),
            'max': max(latencies_ms),
        },
        'confusion': confusion,
        'labels': list(LABELS),
        'prediction_columns': list(PREDICTIONS),
        'timing_note': (
            'construction과 첫 1회 warmup은 별도이며 mean/p50/p95/max에서 제외한다.'),
        'note': SMOKE_NOTE,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='도구 라우팅 decision backend 평가')
    parser.add_argument('gold', help='text와 label이 든 UTF-8 JSONL')
    parser.add_argument('--backend', choices=('rule', 'hf', 'laya'), default='rule')
    parser.add_argument('--model-path', help='hf 또는 laya 로컬 체크포인트 경로')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-length', type=int)
    parser.add_argument('--min-confidence', type=float)
    parser.add_argument('--min-margin', type=float)
    parser.add_argument('--fallback', choices=('rule', 'abstain'), default='rule')
    parser.add_argument('--output', help='결과 JSON 파일. 생략하면 stdout')
    return parser


def _router_from_args(args: argparse.Namespace):
    spec: dict[str, Any] = {
        'backend': args.backend,
        'fallback': args.fallback,
    }
    if args.min_confidence is not None:
        spec['min_confidence'] = args.min_confidence
    if args.min_margin is not None:
        spec['min_margin'] = args.min_margin
    if args.backend == 'hf':
        if not args.model_path:
            raise ValueError('--backend hf에는 --model-path가 필요하다')
        spec.update(model_path=args.model_path, device=args.device)
        if args.max_length is not None:
            spec['max_length'] = args.max_length
    elif args.backend == 'laya':
        if not args.model_path:
            raise ValueError('--backend laya에는 --model-path가 필요하다')
        spec.update(laya_path=args.model_path, device=args.device)
    router = build_router({'classifier': spec})
    if router is None:
        raise RuntimeError('classifier router를 만들지 못했다')
    return router


def _metadata_from_args(args: argparse.Namespace) -> dict[str, Any]:
    metadata = {
        'backend': args.backend,
        'fallback': args.fallback,
        'min_confidence': args.min_confidence,
        'min_margin': args.min_margin,
    }
    if args.model_path:
        metadata['model_path'] = str(Path(args.model_path).expanduser().resolve())
        metadata['device'] = args.device
    if args.max_length is not None:
        metadata['max_length'] = args.max_length
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        rows = load_gold(args.gold)
        construction_started = time.perf_counter_ns()
        router = _router_from_args(args)
        construction_ms = (time.perf_counter_ns() - construction_started) / 1_000_000.0
        metrics = evaluate(rows, router, metadata=_metadata_from_args(args))
        metrics['latency_ms']['construction'] = construction_ms
        metrics['latency_ms']['cold_path_total'] = (
            construction_ms + metrics['latency_ms']['warmup'])
        rendered = json.dumps(metrics, ensure_ascii=False, indent=2) + '\n'
        if args.output:
            Path(args.output).write_text(rendered, encoding='utf-8')
        else:
            sys.stdout.write(rendered)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
