"""Laya의 고정 선택 결과를 하네스 ``Decision``으로 바꾸는 선택 adapter.

이 모듈은 Laya나 모델을 import 시점에 불러오지 않는다. 이미 로드한 agent를 주입하거나,
Laya 체크포인트 전체가 있는 로컬 디렉터리를 지정해야 한다. 로컬 로드는 공식 Laya 0.3.7의
``load(path)`` 경로를 따른다. 이 경로는 존재하는 path에는 ``snapshot_download``를 호출하지
않는다. 또한 tokenizer나 base encoder를 Hub에서 보충하지 못하도록 ``tokenizer/``와
``encoder/`` 디렉터리가 모두 있는 체크포인트만 허용한다.

검증한 API와 출력 계약:
https://github.com/NandhaKishorM/laya/blob/main/laya/agent.py
https://github.com/NandhaKishorM/laya/blob/main/laya/common.py

공개 ``laya-multilingual`` 체크포인트의 choice 확률은 한국어 라벨 순위를 정하는 점수로만
쓴다. 프로젝트 데이터로 별도 보정한 결과가 아니므로 ``Decision.calibrated``는 False다.
"""
from __future__ import annotations

import importlib
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from decisions import Decision, LABELS


QUESTION_ID = 'tool_route'


def laya_questions() -> dict[str, dict[str, Any]]:
    """Laya ``choice`` API에 전달할 새 질문 사본을 만든다."""
    return {
        QUESTION_ID: {
            'type': 'choice',
            'instructions': '사용자 요청을 처리할 때 사용할 경로를 하나 고르세요.',
            'criteria': {
                'calc': '산술식이나 서술형 수량 문제의 값을 계산해야 하는 요청',
                'clock': '현재 시각이나 현재 날짜를 직접 알려 달라는 요청',
                'search': '저장된 자료에서 사실이나 설명을 찾아야 하는 요청',
                'none': '도구 없이 대화 모델이 바로 답할 수 있는 요청',
            },
        },
    }


class LayaBackend:
    """주입된 agent 또는 완전한 로컬 체크포인트를 쓰는 Laya backend.

    ``local_checkpoint``는 생성 시 구조만 검사하고 첫 분류 때 한 번 로드한다. Hub model ID는
    받지 않는다. ``agent``는 이미 로드되어 callable ``predict``를 제공해야 한다.
    """

    _REQUIRED_FILES = ('rl_agent_config.json', 'model.safetensors')
    _REQUIRED_DIRS = ('tokenizer', 'encoder')

    def __init__(
        self,
        agent: Any = None,
        local_checkpoint: Optional[os.PathLike[str] | str] = None,
        device: Optional[str] = None,
    ) -> None:
        if (agent is None) == (local_checkpoint is None):
            raise ValueError('agent 또는 local_checkpoint 중 정확히 하나가 필요하다')
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError('device는 비어 있지 않은 문자열이어야 한다')
        if agent is not None and not callable(getattr(agent, 'predict', None)):
            raise TypeError('주입한 Laya agent에는 callable predict가 필요하다')

        path: Optional[Path] = None
        if local_checkpoint is not None:
            path = Path(local_checkpoint).expanduser().resolve()
            if not path.is_dir():
                raise FileNotFoundError('로컬 Laya 체크포인트가 없습니다: {}'.format(path))
            missing = [name for name in self._REQUIRED_FILES if not (path / name).is_file()]
            missing.extend(name + '/' for name in self._REQUIRED_DIRS if not (path / name).is_dir())
            if missing:
                raise FileNotFoundError(
                    'Hub 접근 없이 Laya를 로드하는 데 필요한 항목이 없습니다: {}'.format(
                        ', '.join(missing)))

        self.local_checkpoint = path
        self.device = device
        self._agent = agent
        self._lock = threading.Lock()
        self.name = 'laya:injected' if path is None else 'laya:' + path.name

    def _get_agent(self) -> Any:
        if self._agent is not None:
            return self._agent
        with self._lock:
            if self._agent is not None:
                return self._agent
            try:
                laya = importlib.import_module('laya')
            except ImportError as exc:
                raise RuntimeError(
                    '로컬 Laya 체크포인트를 쓰려면 laya 패키지가 설치되어 있어야 한다') from exc
            loader = getattr(laya, 'load', None)
            if not callable(loader):
                raise RuntimeError('설치된 laya 패키지에 callable load가 없다')
            # Constructor validation guarantees this is an existing local path with
            # bundled tokenizer and encoder configuration. It can never be a Hub ID.
            loaded = loader(str(self.local_checkpoint), device=self.device)
            if not callable(getattr(loaded, 'predict', None)):
                raise TypeError('laya.load 결과에는 callable predict가 필요하다')
            self._agent = loaded
            return loaded

    @staticmethod
    def _parse_result(result: Any) -> tuple[str, dict[str, float]]:
        if not isinstance(result, Mapping):
            raise TypeError('Laya 결과는 mapping이어야 한다')
        answers = result.get('answers')
        if not isinstance(answers, Mapping):
            raise ValueError("Laya 결과에 'answers' mapping이 필요하다")
        answer = answers.get(QUESTION_ID)
        if not isinstance(answer, Mapping):
            raise ValueError("Laya 결과에 '{}' choice 답이 필요하다".format(QUESTION_ID))
        if answer.get('type') != 'choice':
            raise ValueError("Laya '{}' 답의 type은 choice여야 한다".format(QUESTION_ID))

        label = answer.get('choice')
        if label not in LABELS:
            raise ValueError('Laya choice는 calc/clock/search/none 중 하나여야 한다')
        raw_scores = answer.get('probabilities')
        if not isinstance(raw_scores, Mapping) or set(raw_scores) != set(LABELS):
            raise ValueError('Laya probabilities는 네 canonical 라벨을 정확히 포함해야 한다')

        scores: dict[str, float] = {}
        for name in LABELS:
            value = raw_scores[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError('Laya {} probability는 숫자여야 한다'.format(name))
            score = float(value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError('Laya {} probability는 유한한 0~1 값이어야 한다'.format(name))
            scores[name] = score
        if not math.isclose(sum(scores.values()), 1.0, rel_tol=0.0, abs_tol=1e-3):
            raise ValueError('Laya probabilities 합은 1이어야 한다')
        if scores[label] < max(scores.values()):
            raise ValueError('Laya choice는 probabilities의 최고점 라벨이어야 한다')
        return label, scores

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
        result = self._get_agent().predict(text, laya_questions())
        label, scores = self._parse_result(result)
        return Decision(
            label,
            scores,
            False,
            self.name,
            calibrated=False,
            reason='Laya choice probability 순위; 프로젝트 데이터로 보정되지 않음',
        )
