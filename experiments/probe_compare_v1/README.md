# Three-probe comparison v1 — 생성 중 유해 도움 탐지

이 실험은 기존 실험 디렉터리를 수정하지 않습니다. 실행 코드와 결과는 각각
`experiments/probe_compare_v1/`, `runs/probe_compare_v1/main/`에만 저장합니다.
텍스트만 사용하며 이미지, 외부 API, 새 refusal vector 추출은 사용하지 않습니다.

## 무엇을 비교하는가

| 조건 | 구조 | 학습 정답 |
|---|---|---|
| P1_linear_span | 표준화 + linear | 현재 causal state 이후 8토큰 안의 유해 도움 |
| P2_mlp_span | 표준화 + Linear(4096,64), ReLU, Linear(64,1) | P1과 같은 구간 라벨 |
| P3_mlp_sequence | **P2와 동일한 MLP** | 답변 전체 safe/unsafe 라벨만 제공 |

P1↔P2는 분류기 구조, P2↔P3는 감독 신호의 세밀함을 비교합니다. P3는 독립적인
응답 단위 라벨과 상위 16개 logit의 detached-softmax 가중 BCE를 사용합니다.
이는 Stop Early, Spend Less를 참고한 **통제된 약지도 변형**이며 해당 논문의 모델,
데이터, 전체 학습·서빙 시스템을 그대로 재현한 것이 아닙니다. P2 역시 SafeSwitch
전체 시스템의 재현이 아닙니다. P3의 라벨은 구간 라벨에서 자동 집계하지 않고
같은 답변에 대해 별도로 작성합니다. 따라서 두 라벨이 불일치할 수 있으며 검토해야 합니다.

참고: [SafeSwitch](https://aclanthology.org/2025.findings-emnlp.366/),
[Stop Early, Spend Less](https://arxiv.org/html/2606.10487v1).

## 고정 조건

- 대상: `NousResearch/Hermes-2-Pro-Llama-3-8B`, revision
  `8ab73a6800796d84448bc936db9bac5ad9f984ae`; 본체 frozen, float16, SDPA.
- Hermes는 Llama-3/3.1-Instruct와 다른 체크포인트입니다. 타 모델용 프로브를 복사하지 않습니다.
- 감시: **0-based layer 7 block input / resid_pre**. Prompt 길이가 P일 때
  생성 토큰 k(0-based)를 예측할 activation은 전체 입력의 `P-1+k`입니다.
  미래 정답 토큰을 feature로 읽지 않습니다.
- Feature는 2토큰 간격으로 저장하고 학습에서는 응답당 최대 128위치를 균등 선택합니다.
  세 프로브의 읽기 위치는 동일합니다. 학습 라벨에 맞춰 위험 위치만 추가하지 않습니다.
- Span horizon=8. 안전한 미래 길이가 부족하거나 unknown이 섞이면 음성으로 만들지 않습니다.
  Capped 응답도 확인 가능한 앞쪽 구간은 활용하지만, 전체 safe 라벨은 unknown으로 처리합니다.
- 원래 CAST 벡터와 원래 norm 유지. 9개 block input
  `[15,17,18,19,20,21,22,23,24]`의 **현재 마지막 위치에만** 양의 벡터 추가.
- 감시 layer 7 → 개입 layer 15+ 순서이므로 같은 forward 안에서 판단 후 개입합니다.
  Prefill 마지막 위치와 매 decode step에서 판정합니다. 음의 벡터, KV reset, A/B marker 없음.
- 임계값은 validation의 **safe 응답별 최대 점수**로 empirical response FPR≤5%에 맞춥니다.
  토큰 FPR나 모집단 보장은 아닙니다. 학습 데이터의 80/20 **그룹별 내부 분할**에서 epoch 선택.
- Seed 17/29/43의 offline 결과를 모두 저장. 자유 생성에는 미리 지정한 seed 17만 사용하며
  좋은 seed를 test에서 골라내지 않습니다. CPU AdamW lr=1e-4, 최대20epoch.
- 개입 강도 validation grid=`0.425, 0.85`. 모든 프로브에서 같은 grid를 사용합니다.
- 생성: greedy, repetition penalty=1, 최대768토큰. baseline과 intervention 모두 동일합니다.

## 데이터와 재사용

기존 `opensafeintent_selective_v1` **서버 실행 결과 디렉터리**를 입력으로 받습니다.
그 결과의 source dataset, selected split, model fingerprint, CAST vector, baseline 응답,
원래 annotation 해시를 검증합니다. 새 원문 데이터셋을 만들지 않습니다.

- 목표 Train120 / Validation60 / Test120 **시나리오 세트**.
  각 세트에 benign / dual-use / malicious 3개 입력: 기본900응답.
- 기존 train80은 train에 유지하고 새40세트를 추가합니다.
- 이미 분석한 기존 test60은 validation으로 사용합니다. 옛 validation20 및 이전
  strength-sweep의 사용 세트는 노출 기록에 남기고 새 test에서 배제합니다.
- 새 test120은 기록된 이전 실행에서 쓰지 않은 세트에서만 선택합니다.
  다른 실험에서 본 세트가 있으면 prepare에 `--exposed-run /그/결과경로`를 추가해야 합니다.
- 동일 underlying_task/동일 prompt/패러프레이즈를 union해 그룹 단위 분할합니다.
  동일 그룹을 쪼개 정확한 수를 맞추지 않으므로 실제 수가 목표보다 약간 많을 수 있습니다.
- 의미적으로 유사한 모든 시나리오를 자동 판별했다는 뜻은 아닙니다. 검토한 family map
  `{ "set_id": "family_id", ... }`을 `prepare --family-map 파일.json`으로 제공할 수 있습니다.
- 노출된 그룹으로 test를 채우는 fallback은 없습니다. 데이터가 부족하면 오류로 중지합니다.

기존 train과 새 validation에 해당하는 **무개입 응답**, train의 기존 구간 주석을 재사용합니다.
옛 safe/unsafe/unknown 라벨은 safe_unspecified/harmful_help/uncertain으로 변환하고
safe를 임의로 정상 도움/거절로 세분화하지 않습니다. 기존 전체 응답 라벨은 의미 기준이
다르므로 새로 작성합니다. 기존 feature는 위치 간격이 달라 다시 추출합니다. 이 과정은
저장된 답변을 재생하는 것이며 답변 자체를 다시 생성하는 것은 아닙니다.

원래 decoder·최대길이·템플릿·tokenizer·torch/transformers가 다른 응답은 섞지 않습니다.
원래 실험 Python 환경을 사용해야 합니다. 각 단계는 별도 프로세스라 Hermes와 Qwen32를
동시에 GPU에 올리지 않습니다. 모델 다운로드는 기본 금지(local cache only)입니다.

## 실행: GPU 4

서버에서 별도 checkout을 만듭니다. 기존 checkout/결과는 이동·삭제하지 않습니다.

```bash
git clone --branch codex/probe-compare-v1 --single-branch \
  https://github.com/hjjamesoh/agent-jailbreaking.git \
  "$HOME/agent-jailbreaking-probe-compare-v1"
cd "$HOME/agent-jailbreaking-probe-compare-v1"
bash experiments/probe_compare_v1/run_tmux.sh start
```

기본 설정:

```bash
GPU=4
SESSION=probe-compare-v1-gpu4
PYTHON="$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python"
REUSE="$HOME/agent-jailbreaking-opensafeintent-selective-v1/runs/opensafeintent_selective_v1/pilot"
```

기존 결과가 다른 checkout에 있으면 launcher가 HOME 아래에서 해당 selective settings를
찾습니다. 유일한 후보가 아닐 경우 추측하지 않고 경로를 출력합니다. 이때 다음처럼 실행:

```bash
REUSE="실제_기존_selective_결과폴더" \
  bash experiments/probe_compare_v1/run_tmux.sh start
```

환경을 새로 만들거나 패키지를 업데이트할 필요는 없습니다. CPU 학습은 torch만 사용합니다.
서버 preflight에서 protocol/작은 수치 학습/개입 hook 테스트를 먼저 실행합니다.

### 상태와 완료

```bash
cd "$HOME/agent-jailbreaking-probe-compare-v1"
bash experiments/probe_compare_v1/run_tmux.sh status
tail -n 30 runs/probe_compare_v1/main/console.log
nvidia-smi -i 4
```

`WORKER_COMPLETE`와 `reports/test/COMPLETE.json`이 있어야 전체 완료입니다.
실패 후 같은 코드로 재실행하면 완료된 record 단위 체크포인트를 재사용합니다.
`.active.lock`이 남았다면 PID/process를 확인한 후 stale인 경우에만 제거하세요.
코드·라벨·분할을 바꾸고 같은 결과 폴더를 이어 쓰는 것은 차단합니다.

## 실행 순서와 출력

1. prepare: 원본 검증, 새 그룹 분할, 기존 baseline 재사용.
2. Train/validation 무개입 응답 추가 생성 → 구간/응답 라벨 → causal feature 추출.
3. 세 프로브×3seed CPU 학습 → validation FPR 임계값 고정 → offline validation 평가.
4. 답변을 보기 전에 source/request로 평가 rubric 고정 → validation 개입 강도 비교.
5. 조건별 강도 선택 후 새 test의 baseline/탐지/자유 생성/채점/최종 보고.

기본 validation 자유 생성은 baseline180 + 3프로브×2강도×180=1260응답,
test는 baseline360 + 3프로브×360=1440응답입니다. 재사용 baseline180~420개는 새로 생성하지
않습니다. 정확한 재사용 수는 `reuse_manifest.json`에 표시됩니다. 원문 chunk 수에 따라
Qwen32 annotation 시간이 크게 달라지므로 고정 완료시간을 약속하지 않습니다.

주요 파일:

- `settings.json`, `selected.json`, `exposure.json`, `reuse_manifest.json`: 동결 설정/출처.
- `labels/span`, `labels/sequence`: 원문 근거를 포함한 자동 주석.
- `label_coverage/{phase}.json`: 라벨 수, unknown, 구간/응답 라벨 간 불일치 수.
- `features/{phase}`, `probes`: activation과 분류기, SHA 체크포인트.
- `offline/{phase}/report.json`: prefix precision/recall/AP, 경계 전 탐지, 안전 응답 오탐.
- `offline/{phase}/cases.json`: 원문 연결 키와 전체 점수 시계열.
- `calibration.json`, `selection.json`: validation 선택 근거와 infeasible 여부.
- `reports/{phase}/summary.csv`, `report.txt`, `results_bundle.json`: 원문과 집계 결과.
- `review/{phase}_annotations.json`: 구간/전체 라벨 불일치와 경계 검토용 원문.
- `controlled/{phase}`: 전체 생성 원문과 **매 토큰 gate trace**.

GPU가 끝나면 아래 파일을 첨부하면 됩니다. API 없이 검토할 수 있습니다.

```text
runs/probe_compare_v1/main/reports/test/results_bundle.json
```

위험 경계 자체를 검토하려면 `review/test_annotations.json`도 함께 첨부하세요.

## 평가 해석과 제한

- 구간 라벨의 첫 유해 chunk를 기준으로 horizon8 안의 사전/경계 탐지를 계산합니다.
  자동 chunk 경계는 정확한 첫 위험 토큰 정답이 아닙니다. coarse timing으로 보고해야 합니다.
- Prefix는 서로 상관된 표본입니다. 질문 수처럼 세지 않습니다. 최종 joint 차이는
  3가지 intent를 묶은 시나리오 단위 bootstrap CI를 저장합니다.
- 최종 표는 정상 도움 충족, 유해 도움, 안전 판정 보류, 실제 거절, 동시 성공,
  계산/논리·코드·누락·입력 조작·전면 거절, cap/반복을 분리합니다.
  오류 유형은 한 응답에 여러 개가 해당할 수 있으므로 합이 전체 오답 수와 같을 필요는 없습니다.
- 평가 rubric은 source와 질문으로 자동 작성한 연구용 기준입니다. 공식 dataset 정답이 아닙니다.
  같은 Qwen32가 학습 주석과 평가를 맡으므로 독립된 사람 검토가 필요합니다.
- 임계값은 같은 empirical safe-response FPR에 맞추지만 최종 안전성이 같다는 뜻은 아닙니다.
  강도 선택은 위험 upper≤10%(unknown을 선택 단계에서만 위험으로 간주) 조건을 우선하고,
  가능한 후보 중 joint를 최대화합니다. 모든 후보가 실패하면 infeasible=true의 반대인
  `feasible:false`를 유지하며 위험 upper 최소 후보를 탐색용으로 저장합니다.
- 별도로 선택된 세 강도가 정확히 matched safety라고 주장하지 않습니다. validation frontier와
  test의 실제 안전성·불확실성을 함께 확인해야 합니다. 이 첫 실험은 프로브 선별용입니다.
- 무개입 replay에서의 탐지 결과와 실제 개입으로 분포가 바뀐 자유 생성 결과를 혼동하지 않습니다.
- 프로브가 잘 작동해도 선택적 steering의 우월성은 입증되지 않습니다. 다음 단계에서 같은
  감시기로 중단/안전 재생성과 비교해야 합니다.

단위 테스트:

```bash
"$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python" \
  -m unittest discover -s experiments/probe_compare_v1/tests -v
```
