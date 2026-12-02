"""경로 — 리포 안에서 돌 때와 .app으로 포장됐을 때를 한 곳에서 가른다.

리포(개발):  모델 = runs/*/best.pt · 색인 = harness/data/wiki_ko · 모델 코드 = src/ (sys.path에 추가)
.app(포장):  모델 코드는 번들 안에 (build.sh가 src/bpe.py·model_v2.py를 넣는다)
             모델·색인은 앱 **밖**  ~/Library/Application Support/my-llm-harness/{models,index}/
             — 400M으로 바뀌어도 앱을 다시 싸지 않고, 여러 버전을 골라 쓰기 위해 (notes/24 §7)
config.json (같은 폴더)으로 models_dir · index_dir을 바꿀 수 있다.
"""
import json
import os
import sys

FROZEN = getattr(sys, 'frozen', False)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))   # my-llm/ (개발 시)
SRC = os.path.join(ROOT, 'src')
HDATA = os.path.join(ROOT, 'harness', 'data')
APP_NAME = 'my-llm-harness'
SUPPORT = os.path.abspath(os.path.expanduser(
    os.environ.get('MY_LLM_HARNESS_HOME', '~/Library/Application Support/' + APP_NAME)))
BUNDLE = getattr(sys, '_MEIPASS', os.path.join(ROOT, 'harness'))              # index.html이 있는 곳
if not FROZEN and SRC not in sys.path:
    sys.path.insert(0, SRC)


def config():
    """기본 외부 경로. 런타임 변경값은 SQLite settings가 이 값을 덮는다."""
    cfg = {}
    p = os.path.join(SUPPORT, 'config.json')
    if os.path.exists(p):
        try:
            cfg = json.load(open(p, encoding='utf-8'))
        except ValueError:
            pass
    dev_models = os.path.join(ROOT, 'runs')
    full_index = os.path.join(HDATA, 'wiki_ko_20261001')
    dev_index = full_index if os.path.exists(os.path.join(full_index, 'bm25_terms.json')) else os.path.join(HDATA, 'wiki_ko')
    use_dev = not FROZEN and 'MY_LLM_HARNESS_HOME' not in os.environ and os.path.isdir(dev_models)
    return dict(models_dir=cfg.get('models_dir') or (dev_models if use_dev else os.path.join(SUPPORT, 'models')),
                index_dir=cfg.get('index_dir') or (dev_index if use_dev else os.path.join(SUPPORT, 'index')),
                data_dir=cfg.get('data_dir') or SUPPORT,
                db_path=cfg.get('db_path') or os.path.join(cfg.get('data_dir') or SUPPORT, 'harness.sqlite3'),
                classifier=cfg.get('classifier'),
                config_path=p)
