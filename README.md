# SJ-ko 400M + 하네스

밑바닥부터 직접 만든 한국어 GPT(약 4억 파라미터)를 **내 컴퓨터에서** 돌리는 채팅 앱입니다.
토크나이저, 모델 코드, 학습 루프를 모두 직접 짰고 Hugging Face Transformers는 쓰지 않았습니다.
모델 둘레에 붙인 하네스가 계산기, 시계, 한국어 위키백과 검색(BM25) 도구를 실행합니다.

- 모델: [sjmoon21/sj-ko-400m-v4-gguf](https://huggingface.co/sjmoon21/sj-ko-400m-v4-gguf) (q8_0 GGUF, 423MB)
- 검색 색인: [sjmoon21/sj-ko-wiki-bm25-index](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-bm25-index) (3.2GB)

교육용 프로젝트입니다. 사실을 지어내거나 같은 말을 반복할 수 있습니다.

## 필요한 것

- Python 3.10 이상 (3.12에서 확인)
- 디스크 약 5GB (모델 0.4GB + 색인 3.2GB + 파이썬 패키지)
- 메모리 4GB 이상 권장. GPU는 필요 없고 CPU로 돕니다.

## 설치와 실행

macOS / Linux

```bash
git clone https://github.com/sjmoon0621/sj-ko-harness.git
cd sj-ko-harness
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

Windows (PowerShell)

```powershell
git clone https://github.com/sjmoon0621/sj-ko-harness.git
cd sj-ko-harness
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run.py
```

처음 실행하면 모델과 색인(합계 약 3.6GB)을 받아 `~/.sj-ko-harness`에 저장하고(한 번만), 브라우저에서 `http://localhost:8765`를 엽니다.
첫 다운로드는 네트워크에 따라 수십 분 걸릴 수 있습니다. 빨리 써 보려면 `--no-search`로 모델(0.4GB)만 받아 실행하세요.
서버는 이 컴퓨터 안(127.0.0.1)에서만 열리며 대화 기록도 이 폴더에만 남습니다.

| 옵션 | 뜻 |
|---|---|
| `--no-search` | 색인(3.2GB)을 받지 않고 검색 도구 없이 실행 |
| `--data 폴더` | 모델·색인·대화 기록 저장 위치 변경 |
| `--port 번호` | 포트 변경 (기본 8765) |
| `--no-browser` | 브라우저 자동 열기 끄기 |

## 문제 해결

- `llama-cpp-python` 설치가 실패하면: 미리 빌드된 파일이 없는 환경이라 C++ 컴파일러가 필요합니다.
  macOS는 `xcode-select --install`, Windows는 Visual Studio Build Tools(C++), Linux는 `build-essential cmake`를 설치한 뒤 다시 시도하세요.
- Linux에서 `torch` 설치가 너무 크면(GPU용이 받아짐): `pip install torch --index-url https://download.pytorch.org/whl/cpu`를 먼저 실행하세요.

## 라이선스

- 모델 가중치: CC BY-NC-SA 4.0
- 검색 색인: 한국어 위키백과 텍스트, CC BY-SA 4.0

만든 사람: 문성진 (서울대학교 물리천문학부)
