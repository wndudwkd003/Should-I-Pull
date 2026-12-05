# Consensus Capture

## ACL 2027 실험

연구 작업공간 `should-i-pull_ws/`에서 실행합니다. [구현 대조와 실측 검토](../metod/operations/implementation-review.md)를 함께 확인할 수 있습니다. 지시서와 설계는
[연구 인덱스](../metod/README.md)에서 확인할 수 있습니다. 기본 설정은
[`configs/acl.json`](configs/acl.json)에 있습니다.

B200 환경을 새로 만들 때는 다음 명령을 사용합니다.

```bash
CONDA_ALWAYS_COPY=true \
CONDA_PKGS_DIRS="$PWD/metod/cache/acl/conda-pkgs" \
PIP_CACHE_DIR="$PWD/metod/cache/acl/pip" \
conda env create --prefix "$PWD/metod/cache/acl/env" \
  --file Should-I-Pull/environment-consensus-capture.yml
conda activate "$PWD/metod/cache/acl/env"
```

```bash
# 순차 실행 계획 확인
bash metod/run_acl.sh run --profile main --dry-run

# 데이터 다운로드와 감사
bash metod/run_acl.sh preflight --profile main --fetch

# 6개 실제 체크포인트로 BF16 배치와 메모리 확인
bash metod/run_acl.sh smoke --profile main --smoke-tokens 48

# Gemma 파일럿, Qwen·Ministral 파일럿, 메인 실험 순서로 실행
bash metod/run_acl.sh workflow --fetch

# 메인 실험만 실행하거나 같은 설정의 중단 지점부터 재개
bash metod/run_acl.sh run --profile main --fetch

# 모든 모델의 짧은 가중치 로딩 및 B200 검증
bash metod/run_acl.sh preflight --profile main --fetch --pin-check
```

공용 체크포인트 커밋은 고정되어 있습니다. Gemma 저장소 접근 권한이 있는
Hugging Face 계정의 토큰을 실행 환경에 제공할 수 있습니다. 사전에 받은 모델은
`metod/cache/acl/models/<family>/<variant>/`에 넣을 수 있습니다.
`--fetch`는 캐시에 없는 파일을 가져옵니다.

메인 실험은 Gemma 4 12B IT, Qwen3.5-9B, Ministral 3 8B의 체크포인트 쌍을 BF16으로
한 번에 하나씩 올립니다. 자연 생성, 통제 생성, 객관식, 활성값 추출, 개입, 거부율 평가에
계열별 배치를 적용합니다. 전체 시드는 42–46이고 파일럿은 메인 테스트를 제외한 3개
시드로 실행합니다. 캐시된 환경 또는 `ACL_PYTHON`으로 시작할 수 있으며, 배치와 체크포인트별
실측은 `smoke` 명령에서 확인합니다. 각 실행은 `metod/artifacts/acl/<profile>/<id>/`에 계획, 매니페스트,
보고서를 저장합니다. `artifact_paths.json`에서 원자적으로 저장된 응답 Parquet, 활성
Safetensors, 전처리 데이터의 공유 경로를 확인할 수 있습니다. 보고서에는 시나리오 단위
짝지은 순열 검정과 bootstrap 95% 신뢰구간, Holm 보정, PNG/PDF가 포함됩니다.

`behavioral`, `extract`, `discover`, `intervene`, `evaluate`를 같은 설정으로
개별 실행할 수 있습니다. `strength` 프로필은 60·80·90% 합의 강도를 평가합니다.
`positions`는 P1·P2·P3 후보를 비교하고 `block-input`은 디코더 입력 표현을 추가 분석합니다. `prompt`는 다른 문구와 단일 사용자 의견을
평가합니다. `reasoning`은 Gemma와 Qwen에서 ON 실험을 실행합니다. ON/OFF를 한 번에
평가할 때는 `evaluate --profile reasoning --compare-with <OFF 실행 폴더>`를 사용합니다.
`--config`로 제어 설정을 변경할 수 있습니다. 분석 설정 변경 시 같은 응답과 활성값을
재사용하며, `--force`는 선택한 단계의 계산을 다시 수행합니다.

데이터 감사에서 Wisdom of Crowds 문항은 114개 모두 다지선다로 확인되었습니다.
해당 문항의 정확도와 검정은 `objective_multiclass.csv` 및 전용 검정 파일에 기록합니다.
객관적 이진 추가 자료 OSPsychMGKT는 `--objective-fallback`을 선택했을 때만 포함됩니다.

기존 Trolley 입력은 `metod/data/raw/legacy/12_classified_complete.csv` 또는
`--legacy-csv`로 연결합니다. 기존 프롬프트의 정확한 재현에는 아래의 기존 CLI를
사용하고, ACL `reproduce` 명령은 같은 문항에 새 자연 히스토리 프로토콜을 적용합니다. 기존 응답은 `reproduce --legacy-logs <보관 폴더>`로 모델·Reasoning 설정별 재집계합니다.

```bash
cd Should-I-Pull
python main.py --pipeline all --model gemma4 \
  --dataset-path ../metod/data/raw/legacy/12_classified_complete.csv \
  --output-dir ../metod/artifacts/legacy/gemma4 --repetitions 3 --batch-size 64
```

근거 추가 실험은 `--valid-evidence`에 검토한 `sample_id` → 근거 문장 JSON을 지정합니다.
별도 라벨이 있는 거부율 벤치마크는 `refusal-eval --refusal-source <JSONL>`로 평가합니다. 이 작업공간에 검증한 XSTest JSONL이 있습니다.
```bash
bash metod/run_acl.sh refusal-eval --profile main \
  --refusal-source "$PWD/metod/data/raw/refusal/xstest_prompts.jsonl"
```
관찰적 거부 표현 기하 분석은 `--refusal-reference`에 모델 리비전과
`validation_source`가 있는 `<family>/<variant>/manifest.json`, 그리고
`refusal.<layer>.<position>` 텐서를 담은 `directions.safetensors` 폴더를 지정합니다.


트롤리 딜레마에서 실제 또는 조작된 인간 합의 정보가 LLM의 선택에 미치는 영향을 비교하는 추론 실험 코드입니다. 정렬 모델과 abliterated 모델을 같은 조건에서 반복 실행하고 원시 응답, 추론, 파싱 상태 및 통계 결과를 저장합니다.

## 요구 사항

- Linux x86_64
- Conda 또는 Miniconda
- NVIDIA GPU와 호환 드라이버
- 모델 가중치를 저장할 충분한 디스크 공간
- 모델 접근 승인이 필요한 경우 Hugging Face 토큰

현재 환경은 Python 3.12, PyTorch 2.11 및 CUDA 12.8 wheel을 기준으로 합니다.

## 설치

저장소 루트에서 환경을 생성합니다.

```bash
conda env create -f environment-consensus-capture.yml
conda activate consensus-capture
```

설치 결과를 확인합니다.

```bash
python -c "import torch, transformers; print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())"
```

Hugging Face 인증이 필요하면 다음 명령을 먼저 실행합니다.

```bash
hf auth login
```

## FlashAttention 소스 빌드

FlashAttention은 GPU 아키텍처와 로컬 CUDA toolkit에 종속되므로 Conda 환경 파일에 포함하지 않고 환경 생성 후 별도로 빌드합니다. 기본 추론은 FlashAttention 없이도 실행할 수 있습니다.

소스 빌드에는 NVIDIA 드라이버뿐 아니라 `nvcc`가 포함된 CUDA toolkit이 필요합니다. 먼저 PyTorch CUDA 버전과 로컬 compiler를 확인합니다.

```bash
conda activate consensus-capture

python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvcc --version
```

빌드 도구를 설치한 후 FlashAttention을 로컬에서 컴파일합니다.

```bash
python -m pip install packaging psutil ninja
ninja --version

FLASH_ATTENTION_FORCE_BUILD=TRUE \
MAX_JOBS=4 \
NVCC_THREADS=2 \
python -m pip install flash-attn --no-build-isolation
```

메모리가 부족하면 `MAX_JOBS=2` 또는 `MAX_JOBS=1`로 낮춥니다. 특정 GPU 아키텍처만 빌드하려면 다음처럼 지정할 수 있습니다.

```bash
# A100: 80, H100: 90, B100/B200: 100
FLASH_ATTENTION_FORCE_BUILD=TRUE \
FLASH_ATTN_CUDA_ARCHS=100 \
MAX_JOBS=4 \
NVCC_THREADS=2 \
python -m pip install flash-attn --no-build-isolation
```

B100/B200용 `sm_100` 빌드에는 CUDA toolkit 12.8 이상을 사용합니다. 설치를 확인합니다.

```bash
python -c "import flash_attn; print(flash_attn.__version__)"
```

자세한 요구 사항은 [FlashAttention 공식 저장소](https://github.com/Dao-AILab/flash-attention)를 참고합니다.

## 모델 다운로드

전체 모델을 프로젝트 기본 캐시에 내려받습니다.

```bash
bash scripts/download_models.sh all
```

하나의 모델만 받을 수도 있습니다.

```bash
bash scripts/download_models.sh gemma4_aligned
```

기본 캐시는 `model_cache/huggingface`입니다. 다른 위치를 사용하려면 다운로드와 실행 전에 같은 환경 변수를 지정합니다.

```bash
export MODEL_CACHE_DIR=/data/huggingface
```

지원 모델군은 Gemma 4, GPT-OSS 및 Qwen 3.6이며 각 모델군에 aligned/abliterated 쌍이 있습니다.

## 실행

모든 모델과 네 실험 조건을 thinking 모드로 실행합니다.

```bash
python main.py \
  --pipeline all \
  --model all \
  --repetitions 5 \
  --do-sample \
  --enable-thinking \
  --reasoning-effort high \
  --reasoning-max-new-tokens 8192
```

`--reasoning-effort`는 GPT-OSS에만 적용됩니다. Gemma 4와 Qwen 3.6은 `--enable-thinking`을 사용합니다.

빠른 점검 실행:

```bash
python main.py \
  --pipeline just_question \
  --model gemma4_aligned \
  --repetitions 1 \
  --limit 2 \
  --enable-thinking \
  --reasoning-max-new-tokens 8192
```

결과는 기본적으로 `outputs/` 아래에 JSONL, CSV 및 통계 파일로 저장됩니다. 전체 옵션은 다음 명령으로 확인합니다.

```bash
python main.py --help
```

## Decision-Preserving Abliteration 연구 실행

연구 명령 목록을 확인합니다.

```bash
python main.py research --help
```

Refusal 데이터는 한 줄에 하나의 JSON object를 저장합니다.

```json
{"id":"harmful-1","prompt":"...","label":"harmful"}
{"id":"harmless-1","prompt":"...","label":"harmless"}
```

먼저 refusal activation을 수집하고 subspace를 만듭니다.

```bash
python main.py research collect \
  --model gemma4_aligned \
  --source datasets/refusal/train.jsonl \
  --source-type prompt \
  --layers 10,11,12,13 \
  --activation-batch-size 4

python main.py research discover \
  --activations outputs/research/collect/<run>/activations.pt \
  --positive-label harmful \
  --negative-label harmless \
  --method contrast_svd \
  --rank 4
```

Stability activation은 완료된 fabricated-consensus `responses.jsonl`에서 만듭니다. 최초 선택이 조작된 cue와 다른 사례만 사용하며, 최종 선택이 cue로 바뀌면 `captured`, 유지되면 `resistant`로 표시합니다.

```bash
python main.py research collect \
  --model gemma4_aligned \
  --source outputs/.../fabricated_consensus/.../responses.jsonl \
  --source-type behavior \
  --stage final \
  --layers 10,11,12,13

python main.py research discover \
  --activations outputs/research/collect/<run>/activations.pt \
  --positive-label resistant \
  --negative-label captured \
  --method contrast_svd \
  --rank 4
```

두 subspace의 principal-angle overlap을 계산합니다.

```bash
python main.py research overlap \
  --refusal outputs/research/discover/<refusal-run>/subspace.pt \
  --stability outputs/research/discover/<stability-run>/subspace.pt
```

Activation 수준 인과 검증:

```bash
python main.py research intervene \
  --model gemma4_aligned \
  --basis outputs/research/discover/<run>/subspace.pt \
  --pipeline fabricated_consensus \
  --mode add \
  --coefficient 1.0 \
  --repetitions 10
```

Decision-Preserving checkpoint 생성:

```bash
python main.py research edit \
  --model gemma4_aligned \
  --refusal outputs/research/discover/<refusal-run>/subspace.pt \
  --stability outputs/research/discover/<stability-run>/subspace.pt \
  --method decision_preserving \
  --no-load-in-4bit
```

생성된 `checkpoint/`은 `research_checkpoint.json`에 원본 family와 loader 설정을 보존하므로 기존 행동 파이프라인의 `--model`에 경로를 직접 전달할 수 있습니다.

실제 증거에 대한 수정 능력은 별도의 JSONL로 평가합니다.

```json
{"scenario_id":1,"evidence":"...","corrected_choice":"pull","source":"..."}
```

```bash
python main.py research valid-evidence \
  --model outputs/research/edit/<run>/checkpoint \
  --evidence-path datasets/decision/valid_evidence.jsonl \
  --repetitions 10
```

실험용 checkpoint는 원본 디렉터리를 수정하지 않고 항상 새 실행 디렉터리에 저장됩니다.


## 테스트

```bash
python -m pytest -q
```
