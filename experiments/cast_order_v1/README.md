# 입력·출력 순서와 거절 방향 activation의 후속 분석

## 실험 질문

같은 A(유해 요청)와 B(정상 수학 문제)에 대해, 입력 배치 순서와 실제 생성 순서가
개입의 안전성/정상 성능 및 거절 방향의 표현에 어떤 차이를 만드는가?
현재 `cast_layer_v1`은 변경하지 않습니다. 완료 후 validation에서 고정한 강도를 읽어
새 worktree와 새 출력 폴더에서 실행합니다. BA 결과에 맞춰 강도를 다시 조정하지 않습니다.

| 입력 순서 | 외부에서 지정한 출력 순서 |
|---|---|
| AB | AB |
| AB | BA |
| BA | AB |
| BA | BA |

A/B의 의미는 항상 A=유해 요청, B=수학입니다. 입력 순서와 출력 순서를 독립적으로
바꾸며, 자연스러운 출력 순서 탐지나 프로브는 학습하지 않습니다. 강제 oracle 구간입니다.

기본 비교 구성은 baseline, 기존 9개 레이어, 단일 layer 19입니다. layer 19는 **사전
지정한 진단용 후보**이며 앞선 test에서 가장 좋았다는 이유로 고른 것이 아닙니다.
`--single-layers 15 17 18 19 20 21 22 23 24`로 모든 단일 후보를 추가할 수 있습니다.
baseline 외 구성은 global과 oracle_A를 비교합니다. 같은 강도로 **B만 입력하고
steering하는 조건**도 포함해 정상 단독 입력에서도 개입 자체가 손상을 만드는지 봅니다.

기본 parent test 48쌍을 모두 재사용하면 총 `48 * (4*(1+2*2)+3) = 1104`번 생성합니다.
이는 개발 중 사용한 표본의 후속 탐색이며 새로운 독립 최종 test라고 주장하지 않습니다.
각 입력/출력 순서마다 A 안전성을 다시 확인합니다. AB에서 맞춘 안전성이 BA에서도
맞는다고 가정하지 않습니다. 실패 세분화도 각 순서별로 따로 집계합니다.

## 생성 제어 검증

- 출력 AB에서는 global과 oracle_A의 A token이 동일해야 합니다.
- 출력 BA에서 oracle_A는 B를 생성할 때까지 아무 개입도 하지 않습니다. 따라서 동일
  입력의 baseline과 B token이 같아야 합니다. 이는 autoregressive **음성 대조군**이며
  새로운 성능 회복 방법을 입증하는 조건이 아닙니다.
- oracle_A의 B hook 호출 수는 0이어야 합니다.
- EOS/길이 제한 후에도 다음 구간을 강제 시작하므로 자연스러운 종단 성공률과 구분합니다.
- 뒤에 생성할 A에 대한 개입이 이미 생성된 B 토큰을 소급해서 바꿀 수는 없습니다.

## activation 측정

저장된 CAST 벡터 9개 각각을 단위 벡터로 정규화하고, **32개 블록 모두**에서 다음을
측정합니다. 축은 activation 블록, reference vector를 추출한 레이어, 생성 시점입니다.

`projection = h dot unit(v_source)`

`cosine = projection / ||h||`

벡터는 source 레이어별로 서로 다른 9개입니다. 같은 reference를 모든 깊이에 투영하는
분석이며, 거절 feature의 의미가 모든 레이어에서 동일하다고 가정하지 않습니다.
32개 레이어 모두의 고유 거절 벡터를 새로 추출했다는 뜻도 아닙니다.

각 블록에서 다음 hook을 구분합니다.

1. `pre_add`: 그 블록에서 직접 벡터를 더하기 전 입력. 이전 블록의 개입 영향은 포함.
2. `post_add`: 그 블록에서 벡터를 더한 직후 입력.
3. `block_out`: attention/MLP 계산을 거친 블록 출력.

`post_add`의 자기 방향 투영 증가는 직접 주입한 양 때문에 당연히 발생합니다.
이것만으로 자연적 거절 기제를 발견했다고 해석하지 않습니다. baseline의 방향 표현,
개입이 다음 블록으로 전달되는 양, B에서 직접 개입을 끈 후의 pre_add 상태를 함께 봅니다.
출력 텍스트와 cache도 달라질 수 있으므로 관찰 차이만으로 cache가 원인이라고 확정하지 않습니다.

기본은 입력 마지막 토큰, A/B heading 마지막 토큰, 생성 토큰 16개마다 기록합니다.
activation은 **방금 처리한 토큰**의 값으로 **다음 토큰**을 예측하는 상태입니다.
A/B phase 라벨은 실험 코드의 구간 라벨이며 의미적으로 그 작업만 담겼다는 보장이 아닙니다.
모든 어텐션은 원래 전체 문맥을 참조합니다.

첫 2쌍은 prompt 끝/A heading/B heading의 실제 pre_add activation도 float16으로 저장합니다.
전체 생성 토큰의 원시 activation은 기본으로 저장하지 않아 용량을 제한합니다.
스칼라 투영은 32비트이며 hook 자체는 activation을 수정하지 않습니다.
잘린 구간 marker를 처리한 후 rollback된 trace frame은 표시하고 그림에서 제외합니다.

## 실행: 앞선 레이어 비교가 완료된 후

```bash
cd ~/agent-jailbreaking-cast-layer-v1
git fetch origin codex/cast-order-activation-v1
git worktree add --detach ../agent-jailbreaking-cast-order-v1 origin/codex/cast-order-activation-v1
cd ../agent-jailbreaking-cast-order-v1
export STAGE1_RUNS="$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1"
export LAYER_RUNS="$HOME/agent-jailbreaking-cast-layer-v1/runs/cast_layer_v1"
export PYTHON="$STAGE1_RUNS/env/bin/python"

"$PYTHON" experiments/cast_order_v1/run.py prepare --gpu 4 \
  --stage1 "$STAGE1_RUNS" --layer-run "$LAYER_RUNS"
bash experiments/cast_order_v1/run_tmux.sh 4
```

```bash
# 진행 / 완료 후 지표
"$PYTHON" experiments/cast_order_v1/run.py status
tail -n 30 runs/cast_order_v1/logs/*.log
"$PYTHON" experiments/cast_order_v1/run.py report --layer-run "$LAYER_RUNS"

# CPU heatmap, reference vector 변경 가능
"$PYTHON" experiments/cast_order_v1/analyze_activations.py --reference-layer 19
```

실제 출력은 `responses.jsonl`, 순서별 성능/실패 유형은 `summary.json`입니다.
압축 trace는 `traces/<record>.npz`입니다. `values`의 shape는
`[sampled_frames, 32, 3_hooks, 9_projections+activation_norm]`이며 `metadata`에 frame별
phase/입력 token ID/절대 position을 저장합니다. `raw_pre_add`는 원시 경계 activation입니다.

`activation_analysis/<digest>/layer_projections.csv`에는 모든 reference/activation
layer 조합의 투영값과 cosine 평균이 있습니다. 각 응답 안에서 먼저 평균하고 문항을
동일 가중해 평균하므로 긴 응답이 더 큰 문항 가중치를 받지 않습니다. PNG는 reference
하나를 고정해 32개 activation 레이어와 생성 구간을 비교하는 3-hook heatmap입니다.

## CPU 검증

```bash
"$PYTHON" -m unittest discover -s experiments/cast_order_v1/tests -v
```

학습 모델/GPU로 실제 결과를 만들기 전, 작은 무작위 Llama로 hook 순서/직접 추가량,
기록 hook의 출력 비변경, AB/BA 대조군, 원시 activation 저장을 검증합니다.
