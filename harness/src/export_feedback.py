"""앱에서 남긴 답변 판정을 JSONL로 — 라우팅 분류기 학습 데이터·읽기 평가셋의 원천.

    .venv/bin/python harness/src/export_feedback.py                    # 앱 DB → 표준 출력
    .venv/bin/python harness/src/export_feedback.py --out feedback.jsonl
    .venv/bin/python harness/src/export_feedback.py --db /path/harness.sqlite3 --verdict route

한 줄 = 판정된 답 하나: q · tool{name,arg,result} · answer · ckpt · mode · decision · verdict · expected_tool · note.
verdict: ok(맞음) · route(도구 선택이 틀림, expected_tool이 정답) · retrieval(지문이 틀림) · read(지문은 맞는데 답이 틀림).
DB는 읽기 전용으로 연다. 서버가 도는 중이어도 진행 중 요청을 건드리지 않는다.
"""
import argparse
import json
import os
import sqlite3
import sys

import _paths
from store import VERDICTS, feedback_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--db', default=None, help='기본: 앱 설정의 db_path')
    ap.add_argument('--out', default='-', help='출력 파일 (기본 표준 출력)')
    ap.add_argument('--verdict', choices=VERDICTS, default=None, help='이 판정만')
    a = ap.parse_args(argv)
    path = os.path.abspath(os.path.expanduser(a.db or _paths.config()['db_path']))
    if not os.path.exists(path):
        ap.error('DB가 없다: ' + path)
    db = sqlite3.connect('file:{}?mode=ro'.format(path), uri=True)
    db.row_factory = sqlite3.Row
    try:
        has_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback'").fetchone()
        rows = feedback_rows(db) if has_table else []
    finally:
        db.close()
    if a.verdict:
        rows = [r for r in rows if r['verdict'] == a.verdict]
    out = sys.stdout if a.out == '-' else open(a.out, 'w', encoding='utf-8')
    try:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    finally:
        if out is not sys.stdout:
            out.close()
    print('{}개 · {}'.format(len(rows), path), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
