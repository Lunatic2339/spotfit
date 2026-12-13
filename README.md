# SpotFit AI

**학생 선호도·상권·실질 주거비 기반 최적 자취 생활권 탐색 멀티 에이전트** (IISD Term Project)

학교 · 주당 등교 횟수 · 환산월세 예산 · 최대 통학 시간 · 자유 텍스트 성향을 넣으면, 에이전트들이
국토부 전월세 실거래가 · ODsay 대중교통 · 카카오 로컬을 병렬로 조회하고, 조건을 만족하는 구역이
없으면 스스로 조건을 완화해 재탐색한 뒤 Top 3 생활권과 트레이드오프를 보여줍니다.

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
| `uv run run_cli.py` | 터미널 실행 (데모 시나리오). `--mode offline`, `--budget 60 --commute 25 ...` |
| `uv run warm_cache.py --check` | API 키별 1회 테스트 호출 |
| `uv run warm_cache.py` | 데모 시나리오를 실제 API로 돌려 `data/cache/` 채우기 |
| `uv run eval_baseline.py` | 평가 실험 E1~E3 → `eval/results.md` |
| `uv run export_graph.py` | LangGraph 구조 → `docs/graph.mmd`, `docs/graph.png` |
| `uv run pytest -q` | 계산식·그래프·둘러보기·조건 걸기 테스트 (25개, 네트워크 불필요) |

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

**① 둘러보기 (조건을 아직 모를 때)**
1. 학교만 고르고 (선택) "헬스장 도보 5분 이내 필수, 코인빨래방"처럼 같이 볼 장소를 적은 뒤 **주변 생활권 둘러보기**
2. 주변 11개 상권(역세권 생활권)을 전부 조사: 실거래 시세(환산월세 중앙값) · 학교까지 통학 시간과 월 교통비 · 소음 · 편의시설
   → 💰가성비형 · 🚶통학 최강형 · 🌙조용한 주거형 · 🍜상권 풍부형 · ⚖️균형형으로 분류
3. 지도 색 기준(실질 비용/통학/정숙성/상권)을 바꿔 보고, 적은 장소(헬스장 등)의 **실제 위치**와 소음시설 위치를 지도에 띄움
4. 마음에 드는 곳 **♥ 찜** → 공통점 분석("찜한 곳은 주변 평균보다 정숙성 +36점 → 조용한 동네 선호") → 가중치·예산·통학·정숙성 추론
5. **이 선호로 ② 조건 걸기 →** 추론한 예산·통학·정숙성이 첫 조건으로 들어감 (찜 없이 **② 조건 걸기로 →** 도 가능)

**② 조건 걸기 (조건을 하나씩 걸면서 상권을 좁힘)**
- 입력창에 하나씩: "예산 50만", "통학 20분", "헬스장 도보 5분", "코인빨래방 300m", "밤에 조용한 곳"
  (`spotfit/filters.py`가 규칙으로 읽음, 키 불필요). 같은 종류를 다시 쓰면 값이 바뀜. 빠른 추가 버튼도 있음
- 조건마다 칩으로 쌓이고 **걸리는 상권과 개수**가 보이며 ✕로 뺄 수 있음. 위쪽 깔때기 "전체 11곳 → 예산 → 2곳 → …"
- 빠진 상권은 지도에서 회색 ✗, 아래 "빠진 상권"에 사유("예산 6.9만 원 초과", "헬스장 375m 내 없음(최근접 505m)")
- 남은 상권이 2곳 미만이면 **Critic(Loop B)** 이 탈락 사유를 진단하고 완화안을 비교: 조건 하나 완화
  (예산 +7만 / 통학 +10분 / 정숙성 −15 / 장소 반경 +300m, 그래프의 Critic과 같은 폭) → 그래도 부족하면 복합 완화 → 조건 빼기.
  **적용** 버튼으로 바로 반영, 오른쪽 로그에 Reflection으로 표시
- 이미 계산된 둘러보기 결과로 거르므로 즉시 반영. 새 장소 종류만 카카오로 추가 조회
- **남은 n곳으로 Top 3 리포트 받기** → 걸어 둔 조건 그대로 Planner → 병렬 조사 → Scorer → Critic(Loop B) → Synthesizer.
  남은 곳이 2곳 미만이면 그래프의 Critic이 Loop B로 완화 트랙을 비교함. 결과에서 **← ② 조건 다시 걸기**로 돌아감
- 조건을 이미 알고 있으면 ① 사이드바의 **조건 바로 걸기 →** (주변 상권 조사는 자동으로 먼저 실행)

## 4. 발표 당일 런북 (Fake-Live) · 중앙대 다빈치캠퍼스(안성) 기준

1. 전날: `.env` 키 입력 → `uv run warm_cache.py --check` → `uv run warm_cache.py` (실데이터 캐시 확보. 다빈치 둘러보기·데모 시나리오와
   모든 구역의 장소 키워드를 먼저 채우고, 서울캠퍼스도 채움). 지금 저장소에는 다빈치의 국토부 실거래만 캐시돼 있고 카카오·ODsay는 없음
2. `uv run eval_baseline.py` 로 평가 슬라이드용 표 생성 (`eval/results.md`)
3. 발표 직전: UI 사이드바 **실행 설정 → 데이터 모드 `offline`** (네트워크 없이 캐시만 사용, 쿼터·지연 0)
4. (20~30초) **둘러보기**: 학교는 기본값(중앙대학교 다빈치캠퍼스) → 주변 8곳 조사 → 지도에서 헬스장 위치 보여주기 → 2곳 찜 → "선호 추론" 문장 보여주기
5. **이 선호로 ② 조건 걸기 →** → "헬스장 도보 5분", "예산 45만"처럼 조건을 하나씩 걸어 상권이 줄어드는 것 보여주기 →
   0곳이 되면 Critic 완화안 **적용** → **남은 n곳으로 Top 3 리포트 받기**. Fake-Live 속도 0.25초면 로그가 읽힐 만큼 천천히 흐름
   (바로 Loop B를 보이려면 **실행 설정 → "데모: 불가능 조건"**: 예산 38만·통학 15분·헬스장 500m가 채워져 0/8곳에서 시작 →
   Critic 추천 "예산 +7만 원 → 후문 원룸촌·차골길 원룸촌 2곳". 그래프의 Loop B도 같은 트랙을 채택. "예시: 여유 조건" = 50만·25분 → 4곳)
6. Q&A에서 "진짜 API냐?" → 모드 `auto`로 바꿔 조건을 바꿔 실행 (캐시에 없는 호출만 실시간)
7. 백업: `uv run run_cli.py --mode offline` (다빈치·38만·15분·헬스장 필수: Loop A 건지리 확장 + Loop B 예산 +7만) 또는 녹화 영상

> 데모 조건은 다빈치의 실거래(2026-09~11, 원룸촌 환산월세 중앙값 40.6만)에 맞췄지만 통학 시간·헬스장·소음은 아직
> 가상 데이터입니다. 카카오·ODsay 캐시를 채운 뒤 "데모: 불가능 조건"이 0곳 → 완화 → 2곳 이상으로 이어지는지 다시 확인하고,
> 아니면 `spotfit/runner.py`의 `PRESENTATION_REQUEST`(앱·CLI가 같이 씀)를 고치세요.
> `eval_baseline.py`와 테스트는 서울캠퍼스(`DEMO_REQUEST`) 기준 그대로입니다.

## 5. 아키텍처

```
START → Planner ─Send×(3 워커 × N 구역)─→ Market (Loop A) ─┐
                                        → Commute          ├→ Scorer → Critic ─synthesize→ Synthesizer → END
                                        → Commercial      ─┘           │
                         ┌─────────────── expand: 외곽 구역 재평가 ─────┤ (Loop B)
                         └─ rescore: 완화 조건으로 재필터 ──────────────┘
```

| 에이전트 패턴 (평가 3번) | 구현 | 파일 |
|---|---|---|
| Planning & Dynamic Tool Parameterization | 자연어 → 6축 가중치 · 동적 카카오 키워드 · **필수 장소(키워드+반경)** · 정숙성 하한 (LLM structured output, 실패 시 규칙 기반) → 1차 후보 구역 | `agents/planner.py`, `prompts.py` |
| Preference Elicitation (둘러보기) | 조건 없이 전 구역 프로파일링 → 유형 분류 → 찜한 구역의 상대 강점으로 가중치·하드 조건 추론 → 검색 그래프로 전달 | `agents/explorer.py`, `explore.py`, `graph.build_explore_graph` |
| Parallel Fan-out / Fan-in | LangGraph `Send`로 (워커 × 구역) 작업을 동시에 실행, `merge_dict` reducer로 Scorer에서 합류 | `graph.py`, `state.py` |
| Loop A — Data Reflection | 소형(≤33㎡) 월세 표본 < 5건이면 3→6→12개월, 그다음 면적 ≤50㎡로 확장 재조회 | `agents/market.py` |
| Loop B — Constraint-Relaxation Reflection | 탈락 사유 진단(예산/통학/소음/필수 장소, 단독 사유) → 트랙 생성(통학+10분·외곽 확장 / 예산+7만 / 정숙성−15 / 필수 장소 반경+300m) → 신규 구역만 재수집 → 통과 수·점수·완화 비용으로 트랙 선택, 최대 2회. ② 조건 걸기에서도 같은 진단·완화 폭으로 완화안을 즉시 제시 | `agents/critic.py`, `filters.py` |
| Deterministic Tool Use | 환산월세, 분위수, 월 교통비, 실질 월 주거비, 6축 점수, 하드 조건 — 전부 Python | `scoring.py`, `agents/scorer.py` |
| Trade-off Synthesizer + 수치 가드레일 | 트레이드오프 문장은 결정론적으로 생성, LLM 서술은 FACTS에 없는 숫자가 나오면 재작성(1회) → 실패 시 템플릿 | `agents/synthesizer.py`, `llm.py` |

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
