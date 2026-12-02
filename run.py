"""SJ-ko 하네스 실행기: 처음 실행할 때 모델(q8 GGUF)과 위키 검색 색인을 Hugging Face에서 받고, 이 컴퓨터 안에서만 웹 화면을 연다.
    python run.py                 # 받기(처음 한 번) + 서버 + 브라우저 열기
    python run.py --no-search     # 색인(3.2GB)을 받지 않고 검색 없이 실행
    python run.py --data D:/sj --port 8800 --no-browser
서버는 127.0.0.1에만 열린다. 하네스 서버에는 로그인 기능이 없으므로 외부 공개용으로 쓰지 않는다.
MY_LLM_HARNESS_HOME을 쓰면 기본 색인 경로를 못 찾아 search가 꺼지므로 config.json에 index_dir을 꼭 적는다.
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
GGUF = 'sj-400m-v4-q8.gguf'


def main():
    ap = argparse.ArgumentParser(description='SJ-ko 400M + 하네스 로컬 실행')
    ap.add_argument('--data', default=os.path.join(os.path.expanduser('~'), '.sj-ko-harness'),
                    help='모델·색인·대화 기록을 둘 폴더')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-search', action='store_true', help='위키 색인을 받지 않는다 (검색 도구 꺼짐)')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()

    from huggingface_hub import snapshot_download
    data = os.path.abspath(a.data)
    model_dir, index_dir, home = (os.path.join(data, d) for d in ('model', 'index', 'home'))
    os.makedirs(home, exist_ok=True)
    print('모델 확인/다운로드 (약 0.4GB) ->', model_dir)
    snapshot_download(MODEL_REPO, local_dir=model_dir, allow_patterns=['*.gguf', '*.meta.json'])
    if not a.no_search:
        print('위키 검색 색인 확인/다운로드 (약 3.2GB, 처음 한 번) ->', index_dir)
        snapshot_download(INDEX_REPO, repo_type='dataset', local_dir=index_dir,
                          allow_patterns=['*.npy', '*.npz', '*.json', '*.txt'])
    with open(os.path.join(home, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'models_dir': model_dir, 'index_dir': index_dir,
                   'db_path': os.path.join(home, 'harness.sqlite3')}, f, ensure_ascii=False)
    os.environ['MY_LLM_HARNESS_HOME'] = home

    sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))
    import server
    if not a.no_browser:
        threading.Timer(2.0, webbrowser.open, ['http://localhost:{}'.format(a.port)]).start()
    server.start('127.0.0.1', a.port, os.path.join(model_dir, GGUF))


if __name__ == '__main__':
    main()
