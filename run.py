"""SJ-ko 하네스 실행기: 처음 실행할 때 모델(q8 GGUF)·위키 검색 색인·임베딩/리랭커를 Hugging Face에서 받고, 이 컴퓨터 안에서만 웹 화면을 연다.
    python run.py                 # 받기(처음 한 번) + 서버 + 브라우저 열기. 검색 = BM25 + 400M 임베딩 혼합 + 75M 리랭커
    python run.py --bm25-only     # 임베딩·문서 벡터·리랭커(3.3GB)를 받지 않고 BM25 검색만
    python run.py --no-search     # 색인도 받지 않고 검색 없이 실행
    python run.py --data D:/sj --port 8800 --no-browser
서버는 127.0.0.1에만 열린다. 하네스 서버에는 로그인 기능이 없으므로 외부 공개용으로 쓰지 않는다.
MY_LLM_HARNESS_HOME을 쓰면 기본 색인 경로를 못 찾아 search가 꺼지므로 config.json에 index_dir을 꼭 적는다.
임베딩·리랭커 경로는 retrieve.py의 상수(리포 기준 runs/..., data/...)를 받은 파일의 절대 경로로 바꿔 끼운다.
필요한 파일이 data 폴더에 모두 있으면 다운로드를 건너뛴다 (이미 받은 파일·직접 넣은 파일 그대로 사용).
"""
import argparse
import json
import os
import sys
import threading
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_REPO = 'sjmoon21/sj-ko-400m-v4-gguf'
INDEX_REPO = 'sjmoon21/sj-ko-wiki-bm25-index'
EMBED_REPO = 'sjmoon21/sj-ko-embed-400m'
VECS_REPO = 'sjmoon21/sj-ko-wiki-e400-vectors'
RERANK_REPO = 'sjmoon21/sj-ko-rerank-75m'
GGUF = 'sj-400m-v4-q8.gguf'
MODEL_FILES = [GGUF, 'sj-400m-v4-q8.meta.json']
INDEX_FILES = ['bm25_doc_len.npy', 'bm25_post_doc.npy', 'bm25_post_tf.npy', 'bm25_term_off.npy', 'bm25_terms.json',
               'chunks.npy', 'passages.npz', 'passages.txt', 'titles.json']
VECS_FILES = ['vecs.npy', 'ids.npy', 'meta.json']


def fetch(repo, files, dst, label, repo_type=None):
    """dst에 files가 모두 있으면 건너뛰고, 아니면 Hugging Face에서 그 파일들만 받는다."""
    if all(os.path.exists(os.path.join(dst, f)) for f in files):
        print('{}: 있음 ->'.format(label), dst)
        return
    from huggingface_hub import snapshot_download
    print('{}: 다운로드 (처음 한 번) ->'.format(label), dst)
    snapshot_download(repo, repo_type=repo_type, local_dir=dst, allow_patterns=files)


def main():
    ap = argparse.ArgumentParser(description='SJ-ko 400M + 하네스 로컬 실행')
    ap.add_argument('--data', default=os.path.join(os.path.expanduser('~'), '.sj-ko-harness'),
                    help='모델·색인·대화 기록을 둘 폴더')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-search', action='store_true', help='위키 색인을 받지 않는다 (검색 도구 꺼짐)')
    ap.add_argument('--bm25-only', action='store_true', help='임베딩·리랭커를 받지 않고 BM25 검색만 쓴다')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()

    data = os.path.abspath(a.data)
    model_dir, index_dir, home = (os.path.join(data, d) for d in ('model', 'index', 'home'))
    embed_dir, vecs_dir, rerank_dir = (os.path.join(data, d) for d in ('embed', 'vectors', 'rerank'))
    os.makedirs(home, exist_ok=True)
    fetch(MODEL_REPO, MODEL_FILES, model_dir, '모델 (0.4GB)')
    dense = not a.no_search and not a.bm25_only
    if not a.no_search:
        fetch(INDEX_REPO, INDEX_FILES, index_dir, 'BM25 색인 (3.2GB)', repo_type='dataset')
    if dense:
        fetch(EMBED_REPO, ['best.pt'], embed_dir, '400M 임베딩 (1.6GB)')
        fetch(VECS_REPO, VECS_FILES, vecs_dir, '문서 벡터 (1.4GB)', repo_type='dataset')
        fetch(RERANK_REPO, ['best.pt'], rerank_dir, '75M 리랭커 (0.35GB)')
    with open(os.path.join(home, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'models_dir': model_dir, 'index_dir': index_dir,
                   'db_path': os.path.join(home, 'harness.sqlite3')}, f, ensure_ascii=False)
    os.environ['MY_LLM_HARNESS_HOME'] = home

    sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))
    if dense:
        import retrieve
        emb_ckpt = os.path.join(embed_dir, 'best.pt')
        retrieve.EMB_CKPT, retrieve.EMB_VECS = emb_ckpt, vecs_dir
        retrieve.EMB_CANDIDATES = (('400M', emb_ckpt, vecs_dir),)
        retrieve.RERANK_CKPT = os.path.join(rerank_dir, 'best.pt')
    import server
    if not a.no_browser:
        threading.Timer(2.0, webbrowser.open, ['http://localhost:{}'.format(a.port)]).start()
    server.start('127.0.0.1', a.port, os.path.join(model_dir, GGUF))


if __name__ == '__main__':
    main()
