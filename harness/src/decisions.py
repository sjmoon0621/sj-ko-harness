"""도구 라우팅 분류기를 하네스에 끼우기 위한 작은 계약.

``scores``는 라벨의 순위를 정하기 위한 0~1 점수다. ``calibrated=True``를 명시한
backend가 아니면 실제 정답 확률이나 보정된 confidence로 해석하면 안 된다. 따라서
confidence/margin 거절 규칙은 :class:`DecisionConfig`에 값을 명시했을 때만 적용한다.

기본 규칙 backend는 기존 ``tools.route``/``tools.wants_search``를 그대로 사용한다.
검색기가 함께 주어지면 현재 하네스와 같은 BM25 기본 문턱 25를 적용한다. 검색기가
없으면 ``search``는 의미상 후보일 뿐이며, 실제 Session이 검색 가능 여부와 BM25 문턱을
확인해야 한다.

``HFSequenceClassifier``는 이 네 라벨로 fine-tune한 sequence-classification 로컬
체크포인트 전용이다. NLI, zero-shot, GLiClass, Laya 같은 다른 출력 계약의 모델을 그대로
끼우는 adapter가 아니다.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

from tools import route, wants_search


LABELS = ('calc', 'clock', 'search', 'none')
DEFAULT_RAG_MIN = 25.0
_FALLBACKS = ('rule', 'abstain')


def _unit_score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('{} 점수는 숫자여야 한다'.format(name))
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError('{} 점수는 유한한 0~1 값이어야 한다'.format(name))
    return score


def _optional_unit(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    return _unit_score(value, name)


def _one_hot(label: str) -> Mapping[str, float]:
    return {name: float(name == label) for name in LABELS}


@dataclass(frozen=True)
class Decision:
    """검증된 라우팅 결과.

    ``fallback``은 원 backend가 abstain한 뒤 규칙 결과로 해결되었음을 보존한다.
    이 경우 최종 결정은 실행 가능하므로 ``abstained``는 False다. ``label``은 규칙의
    최종 라벨이지만 ``scores``와 ``calibrated``는 관측을 위해 원 backend 값을 유지한다.
    """

    label: str
    scores: Mapping[str, float]
    abstained: bool
    backend: str
    calibrated: bool = False
    reason: Optional[str] = None
    fallback: bool = False

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError('알 수 없는 decision label: {!r}'.format(self.label))
        if not isinstance(self.scores, Mapping):
            raise TypeError('scores는 네 라벨의 mapping이어야 한다')
        if set(self.scores) != set(LABELS):
            raise ValueError('scores는 {} 네 라벨을 정확히 포함해야 한다'.format(', '.join(LABELS)))
        clean = {name: _unit_score(self.scores[name], name) for name in LABELS}
        # 규칙 fallback은 진단용 원 점수를 보존하므로 최종 라벨과 최고점이 다를 수 있다.
        if not self.fallback and clean[self.label] < max(clean.values()):
            raise ValueError('label은 scores의 최고점 라벨이어야 한다')
        if type(self.abstained) is not bool:
            raise TypeError('abstained는 bool이어야 한다')
        if type(self.calibrated) is not bool:
            raise TypeError('calibrated는 bool이어야 한다')
        if type(self.fallback) is not bool:
            raise TypeError('fallback은 bool이어야 한다')
        if self.fallback and self.abstained:
            raise ValueError('규칙 fallback으로 해결된 결정은 abstained일 수 없다')
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError('backend 이름이 필요하다')
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError('reason은 문자열이어야 한다')
        object.__setattr__(self, 'scores', MappingProxyType(clean))

    def to_dict(self) -> dict[str, Any]:
        """Session metadata와 JSON 출력에 안전한 사본."""
        return {
            'label': self.label,
            'scores': dict(self.scores),
            'abstained': self.abstained,
            'backend': self.backend,
            'calibrated': self.calibrated,
            'reason': self.reason,
            'fallback': self.fallback,
        }


@runtime_checkable
class DecisionBackend(Protocol):
    """분류기 plugin 계약. keyword context를 받되 사용하지 않아도 된다."""

    def __call__(
        self,
        text: str,
        *,
        search: Optional[Callable[..., Any]] = None,
        execution: Optional[Mapping[str, Any]] = None,
    ) -> Decision:
        ...


@dataclass(frozen=True)
class DecisionConfig:
    """명시적인 경우에만 적용되는 거절 설정."""

    min_confidence: Optional[float] = None
    min_margin: Optional[float] = None
    fallback: str = 'rule'

    def __post_init__(self) -> None:
        object.__setattr__(self, 'min_confidence', _optional_unit(self.min_confidence, 'min_confidence'))
        object.__setattr__(self, 'min_margin', _optional_unit(self.min_margin, 'min_margin'))
        if self.fallback not in _FALLBACKS:
            raise ValueError('fallback은 rule 또는 abstain이어야 한다')


class RuleBackend:
    """현재 정규식과 BM25 문턱을 보존하는 baseline backend."""

    name = 'rule'

    def __call__(
        self,
        text: str,
        *,
        search: Optional[Callable[..., Any]] = None,
        execution: Optional[Mapping[str, Any]] = None,
    ) -> Decision:
        if not isinstance(text, str):
            raise TypeError('분류할 text는 문자열이어야 한다')
        direct = route(text)
        if direct:
            label = direct[0]
            return Decision(label, _one_hot(label), False, self.name, reason='tools.route')

        if wants_search(text):
            if search is None:
                return Decision(
                    'search', _one_hot('search'), False, self.name,
                    reason='tools.wants_search; BM25 확인은 호출부 책임',
                )
            settings = dict(execution or {})
            rag_k = settings.get('rag_k', 1)
            rag_min = settings.get('rag_min', DEFAULT_RAG_MIN)
            if isinstance(rag_k, bool) or not isinstance(rag_k, int) or rag_k < 1:
                raise ValueError('rag_k는 1 이상의 정수여야 한다')
            if isinstance(rag_min, bool) or not isinstance(rag_min, (int, float)) \
                    or not math.isfinite(float(rag_min)):
                raise ValueError('rag_min은 유한한 숫자여야 한다')
            hits = search(text, rag_k)
            if hits:
                try:
                    score = float(hits[0][2])
                except (IndexError, TypeError, ValueError):
                    raise ValueError('검색 결과는 (title, text, score) 형식이어야 한다')
                if not math.isfinite(score):
                    raise ValueError('BM25 점수는 유한해야 한다')
                if score >= float(rag_min):
                    return Decision(
                        'search', _one_hot('search'), False, self.name,
                        reason='tools.wants_search + BM25 >= {:g}'.format(float(rag_min)),
                    )
            return Decision(
                'none', _one_hot('none'), False, self.name,
                reason='BM25 < {:g}'.format(float(rag_min)),
            )

        return Decision('none', _one_hot('none'), False, self.name, reason='no rule matched')


class DecisionRouter:
    """backend 결과 검증, 선택적 abstain, 규칙 fallback을 담당한다."""

    def __init__(
        self,
        backend: DecisionBackend,
        config: Optional[DecisionConfig] = None,
        rule_backend: Optional[DecisionBackend] = None,
    ) -> None:
        if not callable(backend):
            raise TypeError('backend는 callable이어야 한다')
        self.backend = backend
        self.config = config or DecisionConfig()
        self.rule_backend = rule_backend or RuleBackend()

    def __call__(
        self,
        text: str,
        *,
        search: Optional[Callable[..., Any]] = None,
        execution: Optional[Mapping[str, Any]] = None,
    ) -> Decision:
        decision = self.backend(text, search=search, execution=execution)
        if not isinstance(decision, Decision):
            raise TypeError('backend는 Decision을 반환해야 한다')

        reason = decision.reason
        reject = decision.abstained
        if not reject and self.config.min_confidence is not None:
            confidence = decision.scores[decision.label]
            if confidence < self.config.min_confidence:
                reject = True
                reason = 'score {:.6g} < min_confidence {:.6g}'.format(
                    confidence, self.config.min_confidence)
        if not reject and self.config.min_margin is not None:
            ranked = sorted(decision.scores.values(), reverse=True)
            margin = ranked[0] - ranked[1]
            if margin < self.config.min_margin:
                reject = True
                reason = 'margin {:.6g} < min_margin {:.6g}'.format(margin, self.config.min_margin)
        if not reject:
            return decision

        if self.config.fallback == 'abstain':
            return Decision(
                decision.label, decision.scores, True, decision.backend,
                calibrated=decision.calibrated, reason=reason, fallback=False,
            )

        fallback = self.rule_backend(text, search=search, execution=execution)
        if not isinstance(fallback, Decision):
            raise TypeError('rule fallback backend는 Decision을 반환해야 한다')
        return Decision(
            fallback.label, decision.scores, False,
            '{}->{}'.format(decision.backend, fallback.backend),
            calibrated=decision.calibrated,
            reason='fallback: {}; rule={}'.format(
                reason or 'backend abstained', fallback.reason or fallback.label),
            fallback=True,
        )


def validate_id2label(config: Any) -> dict[int, str]:
    """HF config가 정확한 고정 4-label 의미 계약인지 확인한다."""
    if getattr(config, 'num_labels', None) != len(LABELS):
        raise ValueError('분류기는 num_labels=4여야 한다')
    raw = getattr(config, 'id2label', None)
    if not isinstance(raw, Mapping) or len(raw) != len(LABELS):
        raise ValueError('config.id2label에 calc/clock/search/none 네 의미 라벨이 필요하다')
    parsed: dict[int, str] = {}
    for key, label in raw.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise ValueError('id2label index는 0~3 정수여야 한다')
        if str(key).strip() not in (str(index),) and not isinstance(key, int):
            raise ValueError('id2label index는 0~3 정수여야 한다')
        if index in parsed or not 0 <= index < len(LABELS):
            raise ValueError('id2label index는 중복 없는 0~3이어야 한다')
        if label not in LABELS:
            raise ValueError('id2label 값은 calc/clock/search/none의 정확한 canonical 이름이어야 한다')
        parsed[index] = label
    if set(parsed) != set(range(len(LABELS))) or set(parsed.values()) != set(LABELS):
        raise ValueError('id2label은 네 canonical 라벨을 각각 한 번 포함해야 한다')

    reverse = getattr(config, 'label2id', None)
    if reverse:
        try:
            normalized = {str(label): int(index) for label, index in reverse.items()}
        except (AttributeError, TypeError, ValueError):
            raise ValueError('label2id가 id2label의 역매핑이어야 한다')
        expected = {label: index for index, label in parsed.items()}
        if normalized != expected:
            raise ValueError('label2id가 id2label의 역매핑이어야 한다')
    return parsed


class HFSequenceClassifier:
    """로컬의 fine-tuned 고정 4-label HF sequence classifier adapter."""

    _WEIGHTS = (
        'model.safetensors', 'model.safetensors.index.json',
        'pytorch_model.bin', 'pytorch_model.bin.index.json',
    )

    def __init__(self, model_path: os.PathLike[str] | str, device: str = 'cpu',
                 max_length: Optional[int] = None) -> None:
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError('로컬 분류기 체크포인트가 없습니다: {}'.format(path))
        if not (path / 'config.json').is_file():
            raise FileNotFoundError('분류기 config.json이 없습니다: {}'.format(path))
        if not any((path / name).is_file() for name in self._WEIGHTS):
            raise FileNotFoundError('분류기 모델 가중치가 없습니다: {}'.format(path))
        if not isinstance(device, str) or not device:
            raise ValueError('device 문자열이 필요하다')
        if max_length is not None and (isinstance(max_length, bool) or
                                       not isinstance(max_length, int) or max_length < 1):
            raise ValueError('max_length는 1 이상의 정수여야 한다')

        try:
            import torch
            from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError('HF 분류기에는 설치된 torch와 transformers가 필요하다') from exc

        load_options = dict(local_files_only=True, trust_remote_code=False)
        try:
            hf_config = AutoConfig.from_pretrained(str(path), **load_options)
            id2label = validate_id2label(hf_config)
            tokenizer = AutoTokenizer.from_pretrained(str(path), **load_options)
            loaded = AutoModelForSequenceClassification.from_pretrained(
                str(path), config=hf_config, output_loading_info=True, **load_options)
            if not isinstance(loaded, tuple) or len(loaded) != 2:
                raise RuntimeError('transformers가 가중치 로딩 정보를 반환하지 않았다')
            model, loading_info = loaded
            if not isinstance(loading_info, Mapping):
                raise RuntimeError('transformers 가중치 로딩 정보 형식이 잘못됐다')
            incomplete = {
                name: loading_info.get(name) or []
                for name in ('missing_keys', 'mismatched_keys', 'error_msgs')
            }
            incomplete = {name: values for name, values in incomplete.items() if values}
            if incomplete:
                details = '; '.join('{}={}'.format(name, values)
                                    for name, values in incomplete.items())
                raise RuntimeError(
                    '분류기 가중치가 불완전하다(임의 초기화 금지): {}'.format(details))
            model.eval()
            model.to(device)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError('로컬 HF 분류기 로드 실패: {}'.format(exc)) from exc

        self.model_path = str(path)
        self.device = device
        self.max_length = max_length
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._id2label = id2label
        self.name = 'hf:' + path.name

    def __call__(
        self,
        text: str,
        *,
        search: Optional[Callable[..., Any]] = None,
        execution: Optional[Mapping[str, Any]] = None,
    ) -> Decision:
        del search, execution
        if not isinstance(text, str):
            raise TypeError('분류할 text는 문자열이어야 한다')
        options: dict[str, Any] = dict(return_tensors='pt', truncation=True)
        if self.max_length is not None:
            options['max_length'] = self.max_length
        encoded = self._tokenizer(text, **options)
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        with self._torch.inference_mode():
            logits = self._model(**encoded).logits
            if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != len(LABELS):
                raise ValueError('분류기 logits는 [1, 4]여야 한다')
            values = self._torch.softmax(logits[0].float(), dim=-1).detach().cpu().tolist()
        scores = {self._id2label[index]: value for index, value in enumerate(values)}
        label = max(LABELS, key=scores.__getitem__)
        return Decision(
            label, scores, False, self.name, calibrated=False,
            reason='softmax ranking score; calibrated probability가 아님',
        )


def build_router(config: Mapping[str, Any]) -> Optional[DecisionRouter]:
    """프로젝트 config의 선택적 ``classifier`` 설정으로 router를 만든다.

    설정이 없거나 null/False면 None이다. 명시한 설정의 오류는 조용히 무시하지 않는다.
    호출부는 이 예외를 load_error로 보여 주고 기존 active model을 유지할 수 있다.
    """
    if not isinstance(config, Mapping):
        raise TypeError('config는 mapping이어야 한다')
    spec = config.get('classifier')
    if spec is None or spec is False:
        return None
    if not isinstance(spec, Mapping):
        raise TypeError('classifier 설정은 mapping이어야 한다')
    backend_name = spec.get('backend')
    common = {'backend', 'min_confidence', 'min_margin', 'fallback'}
    config_obj = DecisionConfig(
        min_confidence=spec.get('min_confidence'),
        min_margin=spec.get('min_margin'),
        fallback=spec.get('fallback', 'rule'),
    )
    if backend_name == 'rule':
        unknown = set(spec) - common
        if unknown:
            raise ValueError('알 수 없는 rule classifier 설정: {}'.format(', '.join(sorted(unknown))))
        backend: DecisionBackend = RuleBackend()
    elif backend_name == 'hf':
        allowed = common | {'model_path', 'device', 'max_length'}
        unknown = set(spec) - allowed
        if unknown:
            raise ValueError('알 수 없는 hf classifier 설정: {}'.format(', '.join(sorted(unknown))))
        if not spec.get('model_path'):
            raise ValueError('hf classifier에는 model_path가 필요하다')
        backend = HFSequenceClassifier(
            spec['model_path'], device=spec.get('device', 'cpu'),
            max_length=spec.get('max_length'),
        )
    elif backend_name == 'laya':
        allowed = common | {'laya_agent', 'laya_path', 'device'}
        unknown = set(spec) - allowed
        if unknown:
            raise ValueError('알 수 없는 laya classifier 설정: {}'.format(', '.join(sorted(unknown))))
        # 다른 backend를 쓸 때 Laya 패키지와 모델 의존성을 import하지 않는다.
        from decision_laya import LayaBackend
        backend = LayaBackend(
            agent=spec.get('laya_agent'),
            local_checkpoint=spec.get('laya_path'),
            device=spec.get('device'),
        )
    else:
        raise ValueError('classifier backend는 rule, hf, laya 중 하나여야 한다')
    return DecisionRouter(backend, config_obj)
