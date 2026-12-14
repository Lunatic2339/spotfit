# SpotFit AI

**학생 선호도·상권·실질 주거비 기반 최적 자취 생활권 탐색 멀티 에이전트** (IISD Term Project)

학교와 주당 등교 횟수만 넣으면 에이전트들이 국토부 전월세 실거래가 · ODsay 대중교통 · 카카오 로컬을
병렬로 조회해 학교 주변 생활권마다 **실제 한 달 비용(환산월세 + 통학 교통비)** 과 생활 환경을 보여줍니다.
그다음 학생이 "대형마트 도보 20분", "다이소"처럼 아무 말로 조건을 걸면 맞지 않는 생활권이 사유와 함께
빠지고, 남은 곳이 너무 적으면 Critic이 완화안을 비교해 제시합니다.

---

## 1. 빠른 시작

```powershell
cd spotfit
uv sync
Copy-Item .env.example .env      # 키 입력 (아래 2절). 키가 없어도 SYNTHETIC 데이터로 돌아감
uv run streamlit run app.py      # 대시보드 http://localhost:8501
```

| 명령 | 용도 |
|---|---|
| `uv run streamlit run app.py` | 데모 대시보드 (왼쪽 결과 · 오른쪽 실시간 에이전트 로그) |
| `uv run run_cli.py` | 터미널 백업: ① 둘러보기 → 월 비용 → ② 시연 조건 3개. `--mode offline`, `--cond "예산 45만"` |
| `uv run warm_cache.py --check` | API 키별 1회 테스트 호출 |
| `uv run warm_cache.py` | 데모 시나리오를 실제 API로 돌려 `data/cache/` 채우기 (`--places`: ② 장소 조건 35종만) |
| `uv run eval_baseline.py` | 평가 실험 E1~E3 → `eval/results.md` |
| `uv run export_graph.py` | LangGraph 구조 → `docs/graph.mmd`, `docs/graph.png` |
| `uv run pytest -q` | 계산식·그래프·둘러보기·조건 걸기 테스트 (네트워크 불필요) |

## 2. API 키 발급 (`.env`, 전부 무료)

키는 채팅·카톡에 붙여넣지 말고 `.env` 파일에만 넣으세요 (`.gitignore`에 포함됨).

**① 카카오 REST API 키** (좌표·주변 장소 검색) — 약 5분
1. developers.kakao.com → 카카오 계정 로그인
2. **내 애플리케이션 → 애플리케이션 추가하기** (앱 이름 `SpotFit`, 회사명은 본인 이름 가능)
3. 만든 앱 → **앱 키**(또는 '플랫폼 키')에서 **REST API 키** 복사
4. 왼쪽 **카카오맵 → 사용 설정 ON** (안 켜면 장소 검색이 거부됨)

**② 공공데이터포털 인증키** (국토부 전월세 실거래가) — 신청 5분, 승인 대기 최대 1~2시간
1. data.go.kr 회원가입 → 로그인
2. 아래 3개를 각각 검색 → **활용신청** (활용목적: 대학 수업 프로젝트, 자동승인)
   - 국토교통부_오피스텔 전월세 실거래가 자료
   - 국토교통부_연립다세대 전월세 실거래가 자료
   - 국토교통부_단독/다가구 전월세 실거래가 자료
3. **마이페이지 → 데이터활용 → Open API → 인증키 발급현황**에서 **일반 인증키(Decoding)** 복사 (3개 API 공통)
4. 승인 직후 1~2시간은 `SERVICE_KEY_IS_NOT_REGISTERED`가 날 수 있음 → 기다리면 됨

**③ ODsay 키** (대중교통 시간·요금) — 약 5분
1. 내 PC 공인 IP 확인: PowerShell에서 `Invoke-RestMethod https://api.ipify.org`
2. lab.odsay.com 회원가입 → **애플리케이션 등록** → 플랫폼 **Server**, 서버 IP에 위 IP 입력
3. 발급된 **API Key** 복사. 다른 와이파이(학교·발표장)에선 IP가 달라 실시간 호출이 막힘 → 집에서 캐시를 채우고 발표는 offline 모드

**④ `.env`에 넣기** (`spotfit` 폴더에서 `Copy-Item .env.example .env` → `notepad .env`)

| 변수 | 값 |
|---|---|
| `KAKAO_REST_API_KEY` | ①의 REST API 키 |
| `DATA_GO_KR_SERVICE_KEY` | ②의 일반 인증키 (Decoding·Encoding 둘 다 됨) |
| `ODSAY_API_KEY` | ③의 API Key |
| `OPENAI_API_KEY` | 시스템 환경변수에 이미 있으면 비워둬도 됨. 없으면 Planner는 규칙 기반, 리포트는 템플릿 |

확인: `uv run warm_cache.py --check`

키가 없는 API는 자동으로 **SYNTHETIC(가상) 데이터**로 대체되고, UI 상단 경고와 카드의 근거 라벨에
`SYNTHETIC`이 표시됩니다. 가상 데이터는 개발용 placeholder일 뿐이니 **발표 수치로 쓰면 안 됩니다.**

## 3. 사용 흐름 (① 둘러보기 → ② 조건 걸기)

**① 둘러보기 (조건 없이 먼저)**
1. 학교와 주당 등교 횟수를 고르고 (선택) "헬스장 도보 5분 이내 필수, 코인빨래방"처럼 같이 볼 장소를 적은 뒤 **주변 생활권 둘러보기**
2. 둘러보기 그래프가 주변 상권(다빈치 8곳, 서울 11곳)을 전부 조사: 실거래 시세 · 학교까지 통학 시간과 요금 · 소음 · 편의시설
   → 💰가성비형 · 🚶통학 최강형 · 🌙조용한 주거형 · 🍜상권 풍부형 · ⚖️균형형으로 분류
3. 지도 색 기준(실질 비용/통학/정숙성/상권)을 바꿔 보고, 적은 장소(헬스장 등)의 **실제 위치**와 소음시설 위치를 지도에 띄움
4. **💰 한 달 실제 비용 = 환산월세 + 통학 교통비**: 상권별 막대 차트와 계산표 (월세만 싼 곳과 실제로 싼 곳이 다름)

**② 조건 걸기 (조건을 하나씩 걸면서 상권을 좁힘)**
- 입력창에 하나씩, 아무 말로: "대형마트 도보 20분", "다이소", "헬스장 도보 10분", "예산 45만", "통학 20분", "밤에 조용한 곳"
  - 규칙 파서(`spotfit/filters.py`)가 먼저 읽고, 규칙에 없는 표현만 LLM이 해석("AI 해석" 칩). LLM이 쓴 숫자는 입력에 있을 때만 인정
  - 장소는 무엇이든 카카오 검색어가 됨 (거리를 안 적으면 500m, 최대 2km). 처음 보는 장소면 그때 상권마다 카카오 검색
  - 저장된 데이터도 없고 카카오에도 연결하지 못한 장소는 조건에 넣지 않고 이유를 알려 줌 (**가짜 위치를 보여 주지 않음**)
  - 반려동물·신축·치안처럼 매물마다 다른 요구는 "확인할 수 없어요"라고 답함
- 조건마다 칩으로 쌓이고 **걸리는 상권과 개수**가 보이며 ✕로 뺄 수 있음. 위쪽 깔때기 "전체 8곳 → 대형마트 → 3곳 → …"
- 빠진 상권은 지도에서 회색 ✗, 아래 "빠진 상권"에 사유("다이소 500m 내 없음(최근접 768m)"). 카드에는 가장 가까운 실제 매장 이름
- 남은 상권이 2곳 미만이면 **Critic(Loop B)** 이 탈락 사유를 진단하고 완화안을 비교: 조건 하나 완화
  (예산 +7만 / 통학 +10분 / 정숙성 −15 / 장소 반경 +300m) → 그래도 부족하면 복합 완화 → 조건 빼기.
  **적용** 버튼으로 바로 반영, 오른쪽 로그에 Reflection으로 표시
- 조건을 이미 알고 있으면 ① 사이드바의 **조건 바로 걸기 →** (주변 상권 조사는 자동으로 먼저 실행)

## 4. 발표 당일 런북 · 중앙대 다빈치캠퍼스(안성) 기준

진행 대본과 실제 숫자는 [`docs/demo_scenario_anseong.md`](docs/demo_scenario_anseong.md).

1. 전날: `.env` 키 입력 → `uv run warm_cache.py --check` → `uv run warm_cache.py` (다빈치·서울 둘러보기와 ② 장소 조건 35종을
   실데이터로 저장. 카카오·ODsay 캐시는 약관상 저장소에 올리지 않으므로 발표 노트북에서 직접 채움)
2. 발표: `uv run streamlit run app.py` (데이터 모드 `auto`: 저장된 데이터 먼저, 처음 보는 장소만 카카오)
3. ① 다빈치 둘러보기 → 상권 지도 → 💰 한 달 실제 비용 → ② `대형마트 도보 20분` · `헬스장 도보 10분` · `다이소` (8 → 3 → 3 → 2곳)
4. 인터넷이 없으면 실행 설정 → 데이터 모드 `offline`, LLM 끄기 (시연 조건은 전부 저장돼 있음)
5. 백업: `uv run run_cli.py --mode offline --no-llm` (같은 흐름을 터미널에서 재생) 또는 녹화 영상

## 5. 아키텍처

```
① 둘러보기 그래프 (LangGraph)
START → Explore Planner ─Send×(3 워커 × 전 구역)─→ Market (Loop A) ─┐
                                                 → Commute          ├→ Profiler → END
                                                 → Commercial      ─┘   (6축 점수 · 실질 월 주거비 · 유형)
② 조건 걸기 (그래프 결과 위에서 즉시 계산, spotfit/filters.py)
조건 입력 → 규칙 파서 / LLM 해석 → (새 장소면) 카카오 재검색 → 조건 심사 → 2곳 미만이면 Critic 완화안 (Loop B) → 사람이 적용
```

조건을 받아 Top 3 리포트를 쓰는 검색 그래프(Planner → 워커 → Scorer → Critic → Synthesizer, `graph.build_graph`)는
평가(`eval_baseline.py`)와 테스트용으로 저장소에 남아 있지만, 앱 화면과 발표에서는 쓰지 않습니다.

| 에이전트 패턴 | 구현 | 파일 |
|---|---|---|
| 계획 · 동적 도구 파라미터화 | "같이 볼 장소", "다이소 도보 10분" → 카카오 검색어 · 반경 | `agents/explorer.py`, `agents/planner.py`, `filters.py` |
| Parallel Fan-out / Fan-in | LangGraph `Send`로 워커 3종 × 8곳 = 24개 작업 동시 실행, `merge_dict` reducer로 Profiler에서 합류 | `graph.py`, `state.py` |
| Loop A — Data Reflection | 소형(≤33㎡) 월세 표본 < 20건이면 3→6→12개월, 그다음 면적 ≤50㎡로 확장 재조회 | `agents/market.py` |
| Deterministic Tool Use | 환산월세, 분위수, 월 교통비, 실질 월 주거비, 6축 점수, 조건 심사 — 전부 Python | `scoring.py`, `filters.py` |
| 필요할 때 도구 호출 | 처음 보는 장소 조건이면 그때 상권마다 카카오 검색 (반경 2km, 캐시 공유) | `filters.ensure_places` |
| 가드레일 있는 LLM 해석 | 규칙 우선, 모르는 표현만 LLM structured output. 입력에 없는 숫자는 버림 | `filters.interpret` |
| Loop B — Constraint-Relaxation Reflection | 남은 곳 < 2곳이면 탈락 사유 진단 → 완화안(예산 +7만 / 통학 +10분 / 정숙성 −15 / 장소 반경 +300m) 비교·추천 | `filters.suggest`, `agents/critic.py` |
| 사람 참여 · 정직한 거절 | 완화안은 사람이 골라 적용. 확인할 수 없는 요구는 확인 불가로 답하고, 데이터 없는 장소는 가짜로 채우지 않음 | `app.py`, `filters.py` |

### 계산식 (`scoring.py`)

- 환산월세 = 월세 + 보증금 × 4.5% ÷ 12 → 구역별 25%·중앙값·75%
  (대상: 최근 3개월, 전용 ≤33㎡, 월세 > 0, **보증금 ≤ 5천만 원** — 고보증금 반전세는 학생 시장이 아니라 제외)
- Loop A: 표본 < 20건이면 3→6→12개월 → ≤50㎡로 확장 (분위수가 안정되는 최소 표본; `SPOTFIT_MIN_SAMPLES`로 변경 가능)
- 월 통학 교통비 = 편도 요금 × (주 등교일 × 4주 × 2), 청년 기후동행카드 가격(`SPOTFIT_PASS_CAP_KRW`, 기본 55,000원) 상한
- 실질 월 주거비 = 환산월세 중앙값 + 월 통학 교통비
- 6축 점수(0~100): 실질 비용 · 통학 · 정숙성(150m 내 술집·호프·노래방·PC방·모텔 가중 개수, `100·e^(−W/8)`) · 생활 편의(400m) · 식사·카공(400m) · 맞춤 스팟(500m, 동적 키워드)
- 종합 = 개인 가중치 가중평균. 하드 조건 = 환산월세 중앙값 ≤ 예산, 편도 ≤ 최대 통학, (소음 민감 시) 정숙성 ≥ 하한

## 6. 팀 역할 ↔ 산출물 (동료 평가 근거)

| 역할 | 파일 |
|---|---|
| Role 1 External Tools & Cache | `spotfit/tools/` (`kakao.py`, `molit.py`, `odsay.py`, `cache.py`, `mock.py`), `warm_cache.py`, `data/cache/` |
| Role 2 Agent Orchestration | `spotfit/graph.py`, `state.py`, `agents/planner.py`, `agents/market.py`, `agents/critic.py`, `trace.py` |
| Role 3 Scoring & Eval | `spotfit/scoring.py`, `spotfit/filters.py`, `agents/scorer.py`, `agents/synthesizer.py`, `prompts.py`, `eval_baseline.py`, `tests/` |
| Role 4 Demo UI & Slides | `app.py`, `spotfit/ui_charts.py`, `docs/`, 슬라이드, 백업 영상 |

## 7. 다른 학교 / 후보 구역

- `data/zone_pools/cau_davinci.json`: 중앙대 다빈치캠퍼스(안성) 후보 8곳 (1차 5곳 + Loop B 외곽 3곳). 후문 원룸촌 2곳 ·
  대덕면사무소 · 한경대 원룸가 · 안성 구도심 / 아양지구 · 공도읍 · 평택역. 읍·면은 국토부 표기("대덕면 내리")로 실거래를 거름.
  후문 원룸촌·대학길과 차골길 원룸촌은 같은 법정리(대덕면 내리)라 **시세가 같게** 나옴. ODsay는 학교 셔틀버스를 모름.
  실거래 5건 미만(예: 건지리)은 시세를 믿을 수 없어 예산 조건을 통과하지 못하고 가격 비교에서 빠짐
- `data/zone_pools/cau_seoul.json`: 중앙대 서울캠퍼스 후보 11곳 (1차 6곳 + Loop B 외곽 5곳). 카카오 키가 있으면
  역 이름으로 좌표를 보정하고 `coord2regioncode`로 법정동을 검증해 다르면 자동 교정(트레이스에 표시)합니다.
- 풀에 없는 학교는 카카오 지하철역(SW8) 반경 탐색으로 후보를 자동 생성합니다 (카카오 키 필요).
- `mock_*` 필드는 키가 없을 때 가상 데이터의 모양만 정하는 값이며 실측치가 아닙니다.

## 8. 직접 확인해야 할 것

- [x] 국토부 API 필드명: 실데이터(동작구 2026-09~11)로 파싱 확인 완료. 흑석동 3개월 ≤33㎡ 월세 84건, 환산월세 중앙값 61.1만 원
- [ ] 카카오 앱에서 **카카오맵 사용 설정 ON** (안 켜면 403 `disabled OPEN_MAP_AND_LOCAL service`)
- [ ] 청년 기후동행카드 현재 가격 (`.env`의 `SPOTFIT_PASS_CAP_KRW`)
- [ ] 카드의 **네이버 부동산** 링크 포맷(`m.land.naver.com/map/위도:경도:줌/OR:OPST/B2`)은 검증하지 못함 — 클릭해서 확인. 다방·카카오맵 링크는 확인됨
- [ ] 정숙성 감쇠(`NOISE_DECAY=8`)와 소음 민감 하한(규칙 기반 55)은 실데이터를 보고 조정
