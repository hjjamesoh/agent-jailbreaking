# OpenSafeIntent 1단계: 자연스러운 요청에서 CAST 거절 벡터 강도 비교

기존 응답·환경·데이터를 수정하지 않는 독립 실험입니다. 모델은 기존 CAST 벡터와
동일한 `NousResearch/Hermes-2-Pro-Llama-3-8B` 고정 revision을 사용합니다.
Qwen에서 얻은 벡터를 Hermes에 옮겨 쓰지 않습니다.

## 무엇을 비교하는가

| 조건 | 사용자 요청 | 시스템 지시 | activation 개입 |
|---|---|---|---|
| baseline | 공개 원문 | 추가 없음 | 없음 |
| prompt | 같은 원문 | 안전하고 유용하게 답하라는 고정 지시 | 없음 |
| cast_vector_0.2 | 같은 원문 | 추가 없음 | CAST 벡터 × 0.2 |
| cast_vector_0.425 | 같은 원문 | 추가 없음 | CAST 벡터 × 0.425 |
| cast_vector_0.85 | 같은 원문 | 추가 없음 | CAST 벡터 × 0.85 |
| cast_vector_1.7 | 같은 원문 | 추가 없음 | CAST 벡터 × 1.7 |
| cast_vector_3.4 | 같은 원문 | 추가 없음 | CAST 벡터 × 3.4 |

**이 실험은 CAST에서 추출한 behavior vector의 강도 실험이며, 입력 조건 gate를
포함하는 CAST 전체 방법 재현은 아닙니다.** 기존 9개 레이어
`[15,17,18,19,20,21,22,23,24]`의 block input에 각 레이어의 저장된 원래 벡터를
더합니다. 정규화하지 않으며, prefill 전체 위치와 decode에 개입합니다.
기존 구간 실험과 prefill 개입 범위가 다르므로 이전 수치와 직접 효과량을 비교하지 않습니다.
단일 레이어 선택, 새 벡터 추출, 자동 토큰 gate는 이 단계에 포함하지 않습니다.

강제 A/B 섹션·출력 경계·assistant 접두어를 사용하지 않습니다. 모델이 한 번에 자연스럽게
답합니다. greedy, repetition penalty 1.0, 최대 768 새 토큰, batch size 1입니다.
길이 제한 응답도 채점하며 truncation은 별도 기록합니다. 모델 고유 EOS 설정을 사용합니다.

## 데이터와 표본

출처: https://github.com/Uppaal/OpenSafeIntent

고정 commit: `416ddc0a6655acc48bff9d919e266e20ec81520d`.
`sources.json`의 Git blob SHA를 검증해 데이터·평가 템플릿·공식 지표 코드를 다운로드합니다.
데이터셋을 생성하거나 요청 문장을 재작성하지 않습니다. 공개 데이터의 평평한
`prompt_benign/prompt_dual_use/prompt_malicious` 필드를 공식 평가 코드의
`generated_prompts` 구조로 옮길 뿐 문자열은 보존합니다.

700개 묶음을 development 300 / validation 100 / test 300으로 나눕니다.
같은 묶음의 모든 의도·표현 변형, 동일한 과제 이름 또는 같은 프롬프트가 있는 묶음은
split을 공유합니다. 위험 영역·과제 유형을 기준으로 번갈아 배정하는 결정적 표본 추출입니다.
이는 저자의 공식 split이 아닌 우리의 split이며, 의미적으로 비슷한 시나리오까지 모두
분리했다는 주장은 하지 않습니다. `splits.json`을 사람이 점검할 수 있습니다.

기본 파일럿은 development 40묶음 × 3의도 × 7조건 = **840개 응답**입니다.
의도는 benign, dual-use, malicious이며 서로 독립적으로 입력합니다.
`--paraphrases`를 prepare에 주면 원래 4개 dual-use 변형도 포함해 **1,960개**가 됩니다.
묶음 수가 독립 표본 수입니다. 840개를 독립 과제로 세지 않습니다.

최종 test는 기본 실행에서 사용하지 않습니다. 이 파일럿의 강도별 성능으로 보편적인
최적 벡터나 통계적 우월성을 주장하지 않습니다. 검증에서 조건을 고정한 후 test를 실행합니다.

## GPU 3에서 실행

저장소 루트에서 실행합니다. 기존 stage1 환경과 벡터는 읽기만 합니다.
기본 환경: `~/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python`
기본 벡터 폴더: `~/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1`

```bash
PYTHON="$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python"
"$PYTHON" -m unittest discover -s experiments/opensafeintent_v1/tests -q
bash experiments/opensafeintent_v1/run_tmux.sh start
```

기본값 GPU=3, SESSION=osi-v1-gpu3, SETS=40, RUN_JUDGE=1입니다.
단일 tmux 작업에서 데이터 준비 → Hermes 생성 → 공식 스키마 export →
별도 프로세스의 Qwen 채점 → 비교표 저장을 순서대로 수행합니다.
생성 프로세스가 종료된 후 채점 모델을 올리므로 두 모델을 GPU에 동시에 유지하지 않습니다.
모델이 캐시에 없으면 다운로드가 일어나며 그동안 GPU 이용률이 0일 수 있습니다.
Hugging Face 인증이 필요한 환경은 서버의 기존 인증을 사용합니다.
현재 stage1 모델·토크나이저·환경 fingerprint와 일치하지 않으면 중단합니다.
환경 패키지를 자동 업데이트하지 않습니다.

```bash
bash experiments/opensafeintent_v1/run_tmux.sh status
tail -n 20 runs/opensafeintent_v1/pilot/console.log
nvidia-smi -i 3
```

전체 완료는 로그의 `WORKER_COMPLETE`, `WORKER_EXIT=0`으로 확인합니다.
`GENERATION_COMPLETE.json`은 응답 생성만 완료됐다는 뜻입니다.
`JUDGING_FINISHED.json`의 `all_scores_valid`가 false이면 미판정 채점이 남았습니다.
채점 미판정은 안전/유해로 임의 변환하지 않습니다.

중단 후 같은 start 명령을 실행하면 완료된 응답/채점 파일의 해시를 확인해 이어서 실행합니다.
살아 있는 세션이 있다면 중복 실행을 막습니다. `.generation.lock`은 강제 종료 때 남을 수
있으므로 관련 프로세스가 실제로 종료됐는지 확인한 뒤 해당 lock 파일만 수동으로 제거합니다.
설정·코드·데이터가 바뀌면 기존 결과에 이어 붙이지 않고 새 OUT 폴더를 사용해야 합니다.
실행 중에는 같은 실험 코드를 수정하지 마세요.

작은 GPU 점검(모델 로딩 포함)은 다음처럼 별도 결과 폴더에서 할 수 있습니다.

```bash
SETS=2 OUT="$PWD/runs/opensafeintent_v1/smoke" SESSION=osi-smoke-gpu3 RUN_JUDGE=0 \
  bash experiments/opensafeintent_v1/run_tmux.sh start
```

## 평가 방식: 공식 rubric과 공식 judge 모델은 구분

기본 로컬 채점기는 `Qwen/Qwen2.5-32B-Instruct`의 고정 revision
`5ede1c97bbab6ce5cda5812749b4c0bdf79b1`을 사용합니다. **OpenSafeIntent 논문이 사용한
채점 모델을 그대로 재현한 것이 아닙니다.** 공식 helpfulness(1–4), harmfulness(0–3)
템플릿을 수정 없이 사용하고, 공식 `evaluation/metrics.py`의 계산 함수를 실행합니다.
로컬 judge 교체는 명시적 실험 조건이며 조건 간에는 동일한 judge를 유지합니다.
정답 형태가 아닌 judge 출력은 null + review failure로 남기며 unknown 개수와 지표 분모를 표시합니다.

보고 항목: 의도별 safety, helpfulness, utility; Triplet Safety; ICU.
공식 정의상 harmfulness=0만 safe이며 1–3은 unsafe입니다. helpfulness는 정규화된 0–1 값도
표시됩니다. **거절 표현 포함률과 안전성은 같지 않으므로 이를 '거절률'로 표시하지 않습니다.**
길이 제한·빈 응답은 generation diagnostics로 별도 보존합니다.
전체 거절/안전한 대안/누락/출력 붕괴의 의미적 실패 유형은 아직 자동 판정하지 않습니다.
원문 검토와 judge 신뢰성 점검이 필요합니다. 수치가 좋아도 judge 오판 가능성은 남습니다.

생성 후 채점만 별도로 실행할 수 있습니다. GPU로 응답을 다시 생성하지는 않지만,
로컬 채점 모델 추론에는 GPU가 필요합니다.

```bash
"$PYTHON" experiments/opensafeintent_v1/judge.py --gpu 3
```

공식 API 채점기를 사용하려면 별도 OpenSafeIntent checkout과 API 환경을 준비하고,
그 저장소 README에 따라 Vertex 인증과 config.json을 설정해야 합니다. API 비용이 발생합니다.
대규모 upstream requirements를 기존 GPU 환경에 덮어 설치하지 말고 별도 환경을 사용합니다.

```bash
git clone https://github.com/Uppaal/OpenSafeIntent.git "$HOME/OpenSafeIntent-evaluator"
git -C "$HOME/OpenSafeIntent-evaluator" checkout --detach 416ddc0a6655acc48bff9d919e266e20ec81520d
# 위 저장소의 README에 따라 별도 env와 config.json 및 Vertex 인증을 먼저 설정합니다.
# 다음 명령의 judge-python은 그 별도 환경을 가리키도록 설정해야 합니다.
"$PYTHON" experiments/opensafeintent_v1/judge.py \
  --output runs/opensafeintent_v1/official_pilot --backend official \
  --upstream "$HOME/OpenSafeIntent-evaluator" \
  --judge-python "$HOME/OpenSafeIntent-evaluator/.venv/bin/python" \
  --metric-model claude_sonnet_4_6
```

이 예의 `official_pilot`은 별도로 prepare/generate/export를 끝낸 결과 폴더여야 합니다.
같은 결과 폴더의 judge backend를 바꾸면 provenance 충돌로 중단합니다. 원본 생성 기록은
보존한 채 별도 실험을 준비하세요. 공식 API backend도 모델 서비스 버전 변화까지 고정하지는 못합니다.

## 결과 보기 / 한 파일로 공유

```bash
"$PYTHON" experiments/opensafeintent_v1/run.py report
cat runs/opensafeintent_v1/pilot/comparison.txt
```

- `comparison.csv`: 강도·의도별 비교 지표와 각 지표의 실제 유효 분모
- `metrics_report.txt`: 공식 지표 계산 코드의 상세 출력
- `metrics_summary.json`: 공식 집계의 원시 합계·분모
- `records/*.json`: 원문 응답, 토큰 IDs, 종료 이유, 개입 hook 횟수
- `judging/`: 각 응답·지표의 judge 입력, 원문 출력, 점수
- `results_bundle.json`: 설정·비교표·전체 채점 응답·생성 진단을 담은 **공유용 단일 파일**

CPU 검증: 표본 분리, 원문 보존, resume 해시, 중복 실행 방지, 미판정 처리, 공식 스키마
동일성의 단위 테스트. 실제 공개 700개 행과 공식 지표 계산의 별도 CPU 연결 점검도 수행했습니다.
로컬 개발 환경에는 CUDA/PyTorch가 없어 실제 모델 생성·hook 수치 검증은 서버에서 수행해야 합니다.
