# grok-collab (로컬 xAI / 그록봇 협업 스크립트)

사용자 컴퓨터의 `/workspace/xai-new-key-20261224.txt` 키 파일만 읽어 xAI API(`https://api.x.ai/v1`)를 호출하는 **Python 3.9+ 표준 라이브러리 전용** CLI 도구입니다. 별도 패키지 설치가 필요 없습니다.

## 보안 원칙
- **기존 `XAI_API_KEY` 미참조**: 오직 `--key-file` → `XAI_GROK_BOT_KEY_FILE` → `/workspace/xai-new-key-20261224.txt` 순서로만 키를 읽습니다. 기존 `XAI_API_KEY`("킥업")는 절대 건드리지 않습니다.
- **키 값 비노출**: 출력에는 끝 4자리(예: `...VNuy`)만 마스킹해서 표시하며, HTTP 오류 메시지에 키가 포함될 경우 자동 치환합니다.
- **데이터 펜싱**: 리뷰 대상 파일과 토론 상대 요약은 `<<<..._DATA>>>` 태그로 감싸 프롬프트 인젝션을 방지합니다.
- **원격 전송 없음**: 이 스크립트는 사용자님 컴퓨터에서 직접 실행됩니다.

## 사용법

### 1. 연결 확인 및 모델 12개 목록 보기
```bash
python3 grok_collab.py models
```

원하는 모델 ID를 기본으로 쓰고 싶으면 `--model <모델ID>` 또는 환경변수 `GROK_MODEL`을 지정합니다. 생략하면 `models` 결과 중 최신 텍스트 모델을 자동 선택합니다.

### 2. 단일 질문 (`ask`)
```bash
python3 grok_collab.py ask \
  --model <모델ID> \
  --prompt "유튜브 쇼츠 훅 아이디어 5개만 제안해줘." \
  --out result.md
```

파일이나 파이프로도 넘길 수 있습니다:
```bash
python3 grok_collab.py ask --prompt-file question.txt --json
```

### 3. 문서·코드 교차 리뷰 (`review`)
```bash
python3 grok_collab.py review \
  --target ./draft.md \
  --focus "근거 부족, 과장 표현, 구조적 약점" \
  --out review.md
```

### 4. 문맥 격리형 다중 라운드 토론 (`debate`)
`Master-skill`의 `/master-debate` 방식에서 착안해, **매 라운드를 독립된 API 호출**로 실행하고 상대방의 전체 발언 대신 짧은 요약(기본 240자 이하)만 전달해 동조 편향을 줄입니다. 마지막에 중립 종합 정리를 붙입니다.

```bash
python3 grok_collab.py debate \
  --topic "AI 콘텐츠 자동화에서 품질과 속도 중 무엇을 우선해야 할까?" \
  --role-a "품질·신뢰성 우선 아키텍트" \
  --role-b "속도·실험 우선 그로스 마케터" \
  --rounds 4 \
  --out debate.md \
  --json-out debate.json
```

## Antigravity ↔ 로컬 그록봇 비동기 협업 예시
1. Antigravity가 초안/코드/프롬프트를 작성해 파일(또는 GitHub 브랜치·PR)로 남김
2. 로컬에서 `python3 grok_collab.py review --target ... --out review.md` 실행
3. `review.md` 또는 `debate.md` 결과를 Antigravity에 공유하거나 저장소에 커밋해 다음 수정 반영

## 단위 테스트 실행
실제 API 호출이나 키 파일 없이 로컬 모의 서버로 검증됩니다:
```bash
python3 -m unittest test_grok_collab.py -v
```
