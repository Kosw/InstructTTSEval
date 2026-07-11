# PROJECT.md — InstructTTSEval 채점을 Antigravity CLI Skill로 구현

## 1. 배경 및 목적

InstructTTSEval(TTS의 자연어 instruction-following 성능을 Gemini-as-a-judge로 채점하는 벤치마크, arXiv 2506.16381)의 공식 평가 스크립트는 `google-genai` SDK + API 키(종량제)로 동작한다. 이 프로젝트의 목적은 **API 키 종량제 대신, 이미 결제 중인 Google AI 구독(Pro/Ultra)의 정액 쿼터로 동일한 채점을 수행**하는 것이었다. 접근 방식은 원본 리포를 통째로 이식하는 게 아니라, **CLI의 "Agent Skill" 포맷(SKILL.md 기반, Claude Code/Cursor와 동일한 표준)으로 감싸서** 재사용 가능한 단위로 패키징하는 것.

## 2. 원본 벤치마크 구조 파악

`https://github.com/KexinHUANG19/InstructTTSEval` 클론해서 `eval/` 폴더 코드를 직접 열람:
- `gemini_eval.py`: `client.files.upload()` → `generate_content(contents=[prompt, audio])` → `client.files.delete()`. `temperature=0`, `safety_settings` 지정. 10-worker 멀티프로세스로 병렬 채점.
- `eval_prompt.txt`: 12개 acoustic dimension(성별/피치/속도/감정 등) 채점 rubric + `일치성`(true/false) 필드를 요구하는 JSON 출력 포맷.
- 데이터셋: APS(명시적 파라미터 지정) / DSD(자유 서술형 재작성) / RP(역할극, 세계지식 추론 요구) 3개 태스크 × EN/ZH, 태스크당 1,000건, 총 6,000건. 리포에는 데모용 샘플 1건(`example_en.jsonl`)만 포함, 전체 데이터셋은 HuggingFace(`CaasiHUANG/InstructTTSEval`)에 별도 공개.
- Gemini-as-judge와 사람 평가 일치도: APS 87% / DSD 79% / RP 71%(RP가 가장 주관적).

## 3. CLI 도구 조사 — 두 번의 방향 전환

### 3.1 (구)Gemini CLI 검토 → 기각
- Agent Skills(SKILL.md) 자체는 지원하지만, `@파일` 오디오 첨부가 **공식적으로 불안정**했음 (GitHub 이슈 #5720 오디오 미지원 요청 미해결, #968 이미지 할루시네이션 버그).
- 결정적으로, **2026.6.18부로 Google AI Pro/Ultra 구독자에 대한 서비스가 실제로 종료됨** (2026.5.19 I/O 발표, 유예기간 없이 시행). 개인 구독자용 후속 도구는 Antigravity CLI(`agy`)로 이관.

### 3.2 Antigravity CLI(`agy`)로 전환
- **오디오 멀티모달**: 처음부터 text/image/audio/video를 1급 시민으로 설계. SDK에 `AudioMedia` 클래스 정식 문서화, 커뮤니티 플러그인(오디오/비디오 전사)도 실사용 중 — 구 Gemini CLI보다 훨씬 유망.
- **쿼터**: 여기서 반대로 문제 발생. 유료 Pro 사용자가 "**프롬프트 2번 만에 quota reached**"를 겪었다는 실사용 보고 존재. 쿼터는 데스크톱 앱/CLI/SDK 전체 공유라 우회 불가.
- **Ultra 20x 배수**: 사용자가 제기한 "Ultra 20x" 주장은 검증 결과 **사실** (AI Ultra Max, $200/월, Pro 대비 20x). 다만 Google이 절대 수치는 공개 안 하고 상대 배수만 공개해서, 배수를 곱해도 6,000건이 충분한지는 실측 없이는 알 수 없음. Antigravity 2.0에서 쿼터 모델이 "하루 고정 캡" → "약 5시간 주기 컴퓨트 예산 리프레시"로 바뀐 점은 배치 처리량 면에서 우호적.
- **헤드리스 실행 버그**: `agy -p`가 non-TTY(파이프/서브프로세스) 환경에서 **stdout을 조용히 누락**시키는 알려진 이슈 → `script` 명령으로 pty를 씌워 우회 필요.

## 4. 최종 산출물 — `instructtts-eval-skill/`

```
instructtts-eval-skill/
├── SKILL.md                          # 트리거 조건 + 워크플로(파일럿 우선 → 본 실행) 지침
├── scripts/run_batch.py              # 배치 채점 드라이버
├── references/eval_prompt.txt        # 원본 rubric 그대로 재사용
└── examples/example_en_sample.jsonl  # 원본 샘플 1건
```

`run_batch.py` 설계, 원본 대비 차이점:
| 항목 | 원본(`gemini_eval.py`) | 이번 스킬(`run_batch.py`) |
|---|---|---|
| 인증 | API 키 (종량제) | `agy` 구독 세션 |
| 실행 방식 | 10-worker 병렬 | **의도적 순차 실행** (쿼터 소진 리스크 완화) |
| 재개 가능성 | 없음 | `(id, instruction_type)` 단위로 완료분 스킵, 언제든 이어서 실행 |
| 쿼터 대응 | 해당 없음 | 응답에서 quota 에러 패턴 감지 시 즉시 안전 중단(exit code 2) |
| non-TTY 이슈 | 해당 없음 | `script` 명령으로 pty 래핑 후 헤더/푸터 스트립 |
| 오디오 전달 | `files.upload/delete` | 프롬프트에 `@경로` 인라인 참조 |

## 5. 검증 내역 (가짜 `agy` 바이너리로 드라이런, 실제 CLI 미보유 상태)

1. **1차 시도 실패 → 수정**: `script` 명령의 "Script started on...”/"Script done on..." 헤더·푸터가 JSON 파싱을 깨서 전부 `null` 채점으로 나옴 → `strip_script_wrapper()` 추가해서 해결, 이후 정상 채점 확인.
2. 재실행 시 이미 채점된 항목 스킵 확인(`Processed 0 new pairs`).
3. 쿼터 초과 응답 시뮬레이션 → 깨끗한 중단(exit code 2), 부분 진행 상황 보존 확인.

## 6. 미검증/실사용 시 확인 필요 항목

- [ ] `agy`의 실제 CLI 플래그명(`--output-format`, `--headless`, `--approve` 등)이 최신 버전과 일치하는지 — 릴리즈마다 변경 이력 있음, `agy --help`로 확인 필요
- [ ] `@경로` 인라인 오디오 참조가 실제로 멀티모달 입력으로 처리되는지 (드라이런은 가짜 바이너리로만 검증, 진짜 `agy` 미보유)
- [ ] 실측 쿼터 소모 속도 — 파일럿(`--limit 10`) 결과로 6,000건 완주 가능성 판단 필요
- [ ] Ultra 업그레이드 시 20x 배수가 오디오 멀티모달 요청에도 동일 비율로 적용되는지
- [ ] Pro로 파일럿 먼저 돌려보고, 쿼터 부족 확인되면 Ultra Max 업그레이드 여부 재검토

## 7. 다음 세션에서 이어받을 때 참고사항

- 산출물 zip: `instructtts-eval-skill.zip` (`.agents/skills/instructtts-eval/`에 압축 해제해서 사용)
- 원본 리포 클론 위치(참고용): `KexinHUANG19/InstructTTSEval`
- 이 프로젝트는 실행 검증이 아니라 **구조 설계 + 로직 검증(가짜 바이너리)까지 완료된 상태**이며, 실제 `agy` 환경에서의 파일럿 실행 결과는 아직 없음. 다음 단계는 사용자가 직접 파일럿을 돌린 뒤 그 결과를 가지고 오는 것.
