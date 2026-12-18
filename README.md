# SpotFit AI

**학교 주변 자취 생활권을 실데이터로 비교하고, 원하는 조건으로 좁혀 주는 LangGraph 멀티 에이전트**
중앙대학교 IISD(Interactive Intelligent System Design) 텀 프로젝트 · 데모 기준: 중앙대학교 다빈치캠퍼스(안성)

학교와 주당 등교 횟수만 넣으면 에이전트들이 국토부 전월세 실거래가, ODsay 대중교통, 카카오 로컬을 동시에 조회해
학교 주변 상권마다 **한 달 실제 비용(환산월세 + 통학 교통비)** 과 생활 환경(통학 시간, 소음, 편의시설, 헬스장 같은 장소)을 보여 줍니다.
그다음 학생이 "대형마트 도보 20분", "다이소"처럼 평소 말투로 조건을 걸면 맞지 않는 상권이 사유와 함께 빠지고,
남은 곳이 너무 적으면 Critic이 무엇을 얼마나 완화하면 되는지 비교해 제안합니다.

---

## 목차

1. [왜 만들었나](#1-왜-만들었나)
2. [데모 결과 (실데이터)](#2-데모-결과-실데이터)
3. [빠른 시작](#3-빠른-시작)
4. [API 키 발급](#4-api-키-발급-env-전부-무료)
5. [화면 사용법](#5-화면-사용법)
6. [아키텍처](#6-아키텍처)
7. [에이전트 패턴 (수업 내용 기준)](#7-에이전트-패턴-수업-내용-기준)
8. [계산식](#8-계산식)
9. [데이터와 캐시](#9-데이터와-캐시)
10. [후보 상권은 어떻게 골랐나](#10-후보-상권은-어떻게-골랐나)
11. [한계와 향후 과제](#11-한계와-향후-과제)
12. [프로젝트 구조](#12-프로젝트-구조)
13. [테스트와 평가](#13-테스트와-평가)
14. [팀 역할](#14-팀-역할--산출물)
15. [발표 자료](#15-발표-자료)

---

## 1. 왜 만들었나

자취방을 구하는 학생은 세 군데서 막힙니다.

| 막히는 점 | SpotFit이 하는 일 |
|---|---|
| 매물 앱은 방 하나만 보여 준다. 헬스장·대형마트가 가까운지, 밤에 시끄러운지는 따로 찾아야 한다 | **① 둘러보기:** 조건 없이 학교 주변 상권 전부를 에이전트들이 동시에 조사해 시세·통학·소음·편의시설을 한 화면에 보여 준다 |
| 월세만 보면 착각한다. 버스로 다니면 교통비가 한 달 5만 원 넘게 더 든다 | **한 달 실제 비용:** 환산월세 + 통학 교통비를 Python으로 계산해, 월세만 싼 곳과 실제로 싼 곳을 구분한다 |
| 조건을 걸면 0건에서 끝난다. 왜 0건인지, 무엇을 양보하면 되는지 알려 주지 않는다 | **② 조건 걸기:** 평소 말투로 조건을 걸면 안 맞는 상권이 사유와 함께 빠지고, 막히면 Critic이 완화안을 비교해 제시한다 |

원칙
- **숫자는 전부 Python이 계산합니다.** LLM은 학생의 말을 조건으로 옮기는 데만 쓰고, 입력에 없는 숫자는 쓰지 못합니다.
- **실데이터만 보여 줍니다.** 데이터가 없는 장소는 가짜 위치로 채우지 않고 "데이터가 없다"고 알립니다.
- **확인할 수 없는 건 확인할 수 없다고 답합니다.** 반려동물 가능, 신축, 치안처럼 매물마다 다른 요구는 동네 단위 데이터로 판단하지 않습니다.

## 2. 데모 결과 (실데이터)

중앙대학교 다빈치캠퍼스, 주 4회 등교, 2026-12-14 기준 카카오 로컬·국토부 실거래·ODsay 실데이터입니다.
둘러보기는 저장된 API 응답 379건만으로 재현되며 가짜(SYNTHETIC) 데이터는 0건입니다.

### ① 둘러보기: 한 달 실제 비용

| 상권 | 실거래 | 환산월세 중앙값 | 통학 | 월 교통비 | 실질 월 주거비 |
|---|---|---|---|---|---|
| 대덕면사무소·건지리 | 3건 ⚠ | 31.1만 원 | 도보 17분 | 0원 | 31.1만 원 (시세 신뢰 낮음) |
| 후문 원룸촌·대학길 | 28건 | 40.6만 원 | 도보 12분 | 0원 | 40.6만 원 |
| 차골길 원룸촌 | 28건 | 40.6만 원 | 도보 15분 | 0원 | 40.6만 원 |
| 공도읍 만정·마정리 | 87건 | 40.1만 원 | 버스 35분 | 5.3만 원 (1,650원 × 32회) | 45.4만 원 |
| 안성 구도심·중앙시장 | 32건 | 46.1만 원 | 버스 24분 | 5.3만 원 | 51.4만 원 |
| 평택역·평택동 | 187건 | 47.9만 원 | 버스 59분 | 5.5만 원 (기후동행카드 상한) | 53.4만 원 |
| 한경대 원룸가·석정동 | 26건 | 51.9만 원 | 버스 22분 | 5.3만 원 | 57.2만 원 |
| 아양지구·아양동 | 25건 | 61.9만 원 | 버스 28분 | 5.3만 원 | 67.2만 원 |

월세만 보면 공도읍(40.1만)이 학교 앞 원룸촌(40.6만)보다 싸지만, 교통비 5.3만 원을 더하면 원룸촌이 한 달 4.8만 원 더 쌉니다.

### ② 조건 걸기: 평소 말투로 하나씩

| 입력 | 남은 상권 | 빠지는 곳 (실제 거리) |
|---|---|---|
| `대형마트 도보 20분` (1,500m) | 8 → **3곳** | 후문·차골길 원룸촌, 공도읍, 평택역: 2km 안에 대형마트 없음 · 건지리: 이마트 1,614m |
| `헬스장 도보 10분` (750m) | 3 → **3곳** | (건지리는 이미 빠짐: 헬스장 1,154m) |
| `다이소` (거리 생략 = 500m) | 3 → **2곳** | 한경대 원룸가: 다이소 768m |

남는 곳은 **안성 구도심**(다이소 안성2호점 55m, 동현피트니스 164m, 안성성경마트 1,164m)과
**아양지구**(다이소 하나로마트안성농협점 434m, 아트짐 249m, 이마트 안성점 1,001m)입니다. 카드에는 가장 가까운 실제 매장 이름이 나옵니다.

조건을 더 좁혀 `대형마트 도보 10분`(750m)으로 바꾸면 0곳이 되고, Critic이 완화안을 비교합니다.

| Critic 완화안 | 결과 |
|---|---|
| ⭐ 대형마트 반경 +300m (750m → 1,050m) | 1곳 (아양지구) |
| 장소 반경 모두 +300m | 2곳 (한경대 원룸가, 아양지구) |
| '대형마트' 조건 빼기 | 5곳 |

학생이 하나를 골라 **적용**하면 바로 다시 거르고, 그래도 2곳 미만이면 Critic이 다시 진단합니다.
진행 대본과 질문 대비는 [`docs/demo_scenario_anseong.md`](docs/demo_scenario_anseong.md)에 있습니다.

## 3. 빠른 시작

필요한 것: Python 3.11 이상, [uv](https://docs.astral.sh/uv/). 키가 하나도 없어도 SYNTHETIC(가상) 데이터로 화면은 돌아갑니다.

```powershell
cd spotfit
uv sync
Copy-Item .env.example .env        # 키 입력 (4절)
uv run warm_cache.py --check       # 키마다 1회 테스트 호출
uv run warm_cache.py               # 실데이터 캐시 채우기 (카카오·ODsay 캐시는 저장소에 없음, 9절)
uv run streamlit run app.py        # http://localhost:8501
```

| 명령 | 용도 |
|---|---|
| `uv run streamlit run app.py` | 대시보드 (왼쪽 화면 · 오른쪽 실시간 에이전트 로그) |
| `uv run run_cli.py --mode offline --no-llm` | 터미널 백업: ① 둘러보기 → 월 비용 표 → ② 시연 조건 3개를 저장된 데이터로 재생 |
| `uv run run_cli.py --cond "예산 45만" --cond "통학 20분"` | 원하는 조건으로 터미널 실행 (`--school`, `--days`도 가능) |
| `uv run warm_cache.py --check` | API 키별 1회 테스트 호출 |
| `uv run warm_cache.py` | 다빈치·서울 둘러보기, 평가 시나리오, ② 장소 조건 35종을 실제 API로 받아 `data/cache/`에 저장 |
| `uv run warm_cache.py --places` | ② 장소 조건 35종만 (대형마트, 다이소, 헬스장, 올리브영 ...) |
| `uv run warm_cache.py --refresh` | 캐시를 무시하고 전부 다시 받기 |
| `uv run export_graph.py` | LangGraph 구조 → `docs/graph.mmd/png` (둘러보기), `docs/graph_search.mmd/png` (평가용 검색) |
| `uv run eval_baseline.py` | 평가 실험 E1~E3 → `eval/results.md` (13절) |
| `uv run pytest -q` | 테스트 32개 (네트워크 불필요) |

## 4. API 키 발급 (`.env`, 전부 무료)

키는 채팅·메신저에 붙여넣지 말고 `.env` 파일에만 넣으세요 (`.gitignore`에 포함).

**① 카카오 REST API 키** (좌표, 법정동, 주변 장소 검색) · 약 5분
1. developers.kakao.com → 카카오 계정 로그인
2. **내 애플리케이션 → 애플리케이션 추가하기** (앱 이름 `SpotFit`)
3. 만든 앱 → **앱 키**에서 **REST API 키** 복사
4. 왼쪽 **카카오맵 → 사용 설정 ON** (안 켜면 403 `disabled OPEN_MAP_AND_LOCAL service`)

**② 공공데이터포털 인증키** (국토부 전월세 실거래가) · 신청 5분, 승인 대기 최대 1~2시간
1. data.go.kr 회원가입 → 로그인
2. 아래 3개를 각각 검색해 **활용신청** (활용목적: 대학 수업 프로젝트, 자동승인)
   - 국토교통부_오피스텔 전월세 실거래가 자료
   - 국토교통부_연립다세대 전월세 실거래가 자료
   - 국토교통부_단독/다가구 전월세 실거래가 자료
3. **마이페이지 → 데이터활용 → Open API → 인증키 발급현황**에서 **일반 인증키(Decoding)** 복사 (3개 API 공통)
4. 승인 직후 1~2시간은 `SERVICE_KEY_IS_NOT_REGISTERED`가 날 수 있음 → 기다리면 됨

**③ ODsay 키** (대중교통 시간·요금) · 약 5분
1. 내 PC 공인 IP 확인: PowerShell에서 `Invoke-RestMethod https://api.ipify.org`
2. lab.odsay.com 회원가입 → **애플리케이션 등록** → 플랫폼 **Server**, 서버 IP에 위 IP 입력
3. 발급된 **API Key** 복사. 다른 와이파이(학교·발표장)에서는 IP가 달라 실시간 호출이 막히므로 등록한 곳에서 캐시를 채워 둠

**④ `.env`에 넣기**

| 변수 | 값 |
|---|---|
| `KAKAO_REST_API_KEY` | ①의 REST API 키 |
| `DATA_GO_KR_SERVICE_KEY` | ②의 일반 인증키 (Decoding·Encoding 둘 다 됨) |
| `ODSAY_API_KEY` | ③의 API Key |
| `OPENAI_API_KEY` | 시스템 환경변수에 있으면 비워도 됨. 없으면 조건 해석은 규칙만 사용 |
| `SPOTFIT_DATA_MODE` | `auto`(기본) · `offline` · `refresh` · `mock` (9절) |
| `SPOTFIT_USE_LLM` | `auto`(키 있으면 사용) · `on` · `off` |
| `SPOTFIT_PASS_CAP_KRW` | 월 교통비 상한 (청년 기후동행카드, 기본 55,000원. 0이면 상한 없음) |

키가 없는 API는 SYNTHETIC 데이터로 대체되고, 화면 위쪽 경고와 카드의 근거 라벨에 `SYNTHETIC`이 표시됩니다.
가상 데이터는 개발용이므로 발표 수치로 쓰면 안 됩니다.

## 5. 화면 사용법

### ① 둘러보기 (조건 없이 먼저)
1. 사이드바에서 학교(기본값: 중앙대학교 다빈치캠퍼스)와 주당 등교 횟수를 고르고 **🗺️ 주변 생활권 둘러보기**
2. 오른쪽 로그에 Explore Planner → Market·Commute·Commercial 24개 작업 → Profiler가 실시간으로 흐름
3. 지도: 상권 8곳, 색 기준(실질 비용 / 통학 / 정숙성 / 상권) 선택, 헬스장·스터디카페·코인빨래방·공원의 실제 위치, 150m 내 소음시설
4. **💰 한 달 실제 비용 = 환산월세 + 통학 교통비**: 상권별 막대 차트와 계산 과정 표 (편도 요금 × 32회, 상한 적용 여부까지)
5. 상권 카드: 💰가성비형 · 🚶통학 최강형 · 🌙조용한 주거형 · 🍜상권 풍부형 · ⚖️균형형, 실질 비용, 통학, 소음, 편의시설, 가장 가까운 장소 이름, 다방·카카오맵 링크

### ② 조건 걸기 (하나씩 걸면서 좁히기)
사이드바 **② 조건 걸기로 →** 를 누르고 "조건 추가" 칸에 한 줄씩 입력합니다.

| 입력 예 | 해석 |
|---|---|
| `대형마트 도보 20분`, `다이소 걸어서 10분`, `대형마트 1.5km` | 장소 조건 (도보 1분 = 75m, 최대 2km) |
| `다이소`, `올리브영`, `스타벅스 근처` | 거리를 안 적으면 500m |
| `역세권` | 지하철역 도보 10분 |
| `예산 45만`, `통학 20분`, `밤에 조용한 곳` | 예산(환산월세) · 편도 통학 · 정숙성 |
| `월 40 이하로` | 규칙에 없는 말투 → LLM이 해석, 칩에 "AI 해석" 표시 |
| `반려동물 가능`, `신축`, `치안` | "매물마다 달라 확인할 수 없어요" |

- 조건이 칩으로 쌓이고 위쪽 깔때기("전체 8곳 → 대형마트 → 3곳 → …")와 조건별 걸리는 상권이 보입니다. ✕로 언제든 뺄 수 있습니다.
- 처음 보는 장소면 그때 상권 8곳 주변을 카카오에서 검색합니다(반경 2km, 한 번 찾으면 캐시).
- 빠진 상권은 지도에서 회색 ✗, 아래 "빠진 상권"에 사유("다이소 500m 내 없음(최근접 768m)")가 나옵니다.
- 남은 상권이 2곳 미만이면 **🔁 Critic · Loop B** 상자가 탈락 사유와 완화안(조건 하나 완화 → 복합 완화 → 조건 빼기)을 보여 주고, **적용**을 누르면 바로 반영됩니다.
- 조건을 이미 알고 있다면 ①의 **조건 바로 걸기 →** 로 바로 와도 됩니다 (상권 조사는 자동으로 먼저 실행).

### 실행 설정 (사이드바 아래)
- **데이터 모드:** `auto`(저장된 데이터 먼저, 없는 것만 실시간) · `offline`(저장된 데이터만) · `refresh` · `mock`
- **LLM 사용:** 끄면 조건 해석이 규칙만으로 동작
- **Fake-Live 속도:** 오른쪽 로그가 흐르는 속도 (발표 때 읽힐 만큼 천천히)
- **데모 버튼:** "데모: 불가능 조건"(헬스장 필수 · 통학 15분 · 예산 38만 → 0곳에서 시작해 Critic 시연), "예시: 여유 조건"

## 6. 아키텍처

SpotFit은 **LangGraph 그래프 하나(① 둘러보기)** 와, 그 결과 위에서 즉시 계산하는 **② 조건 걸기 루프**로 이루어집니다.

### ① 둘러보기 그래프 (LangGraph)

```mermaid
flowchart TD
    S([START]) --> EP["Explore Planner<br/>학교 좌표 · 후보 상권 8곳 · 기본 장소 4종"]
    EP -- "Send × 24 (워커 3종 × 8곳)" --> M["Market<br/>국토부 실거래 → 환산월세 분포 · Loop A"]
    EP -- "Send" --> C["Commute<br/>ODsay 통학 시간·요금"]
    EP -- "Send" --> K["Commercial<br/>카카오 로컬 편의시설·소음·장소"]
    M -- "merge_dict" --> P["Profiler<br/>6축 점수 · 실질 월 주거비 · 유형"]
    C -- "merge_dict" --> P
    K -- "merge_dict" --> P
    P --> E([END])
```

LangGraph가 그린 실제 그래프: [`docs/graph.png`](docs/graph.png) (`uv run export_graph.py`로 다시 생성)

| 노드 | 하는 일 | 데이터 | 파일 |
|---|---|---|---|
| Explore Planner | 학교 이름을 후보 목록과 맞추고 카카오 지오코딩으로 좌표 확인 → 상권마다 좌표·법정동 검증 → 상권 × 워커 작업을 `Send`로 분배 | 카카오 로컬 | `agents/explorer.py`, `agents/planner.py`, `zones.py` |
| Market | 상권 법정동의 소형(≤33㎡) 월세 실거래를 모아 환산월세 분포 계산. 표본이 20건 미만이면 기간·면적을 넓혀 다시 조회 (Loop A) | 국토부 전월세 실거래 3종 | `agents/market.py`, `tools/molit.py` |
| Commute | 상권 → 학교 대중교통 경로의 시간·요금·환승. 700m 이내는 도보로 계산 | ODsay | `agents/commute.py`, `tools/odsay.py` |
| Commercial | 편의점·식당·카페 개수(400m), 150m 내 소음시설(술집·노래방·PC방·모텔), 장소 키워드별 가장 가까운 곳 | 카카오 로컬 | `agents/commercial.py`, `tools/kakao.py` |
| Profiler | 워커 결과를 합쳐 6축 점수, 실질 월 주거비, 상권 유형 계산 | (계산만) | `agents/explorer.py`, `scoring.py`, `explore.py` |

**상태와 리듀서** (`spotfit/state.py`): 같은 단계에서 24개 작업이 같은 칸에 결과를 쓰므로, 칸마다 합치는 방법을 정해 둡니다.
리듀서가 없으면 LangGraph가 `InvalidUpdateError: Can receive only one value per step`으로 멈춥니다.

```python
def merge_dict(left, right):                         # 상권별 결과 {zone_id: ...}를 하나로 합침
    return {**(left or {}), **(right or {})}

class SpotFitState(TypedDict, total=False):
    market_data: Annotated[dict, merge_dict]         # Market 8개 작업의 결과
    commute_data: Annotated[dict, merge_dict]
    commercial_data: Annotated[dict, merge_dict]
    execution_trace: Annotated[list[dict], operator.add]   # 24개 작업의 로그를 이어 붙임
```

**실시간 로그:** 각 노드가 `get_stream_writer()`로 이벤트를 내보내고(LangGraph custom stream, `trace.py`), 화면 오른쪽이 그대로 받아 그립니다.

### ② 조건 걸기 루프 (그래프 결과 위에서 즉시 계산)

```mermaid
flowchart TD
    A["조건 입력<br/>예: 대형마트 도보 20분"] --> B{"규칙 파서가<br/>읽었나?"}
    B -- "예" --> D{"처음 보는<br/>장소인가?"}
    B -- "아니오" --> C["LLM structured output<br/>입력에 없는 숫자는 버림"]
    C --> D
    D -- "예" --> K["카카오 검색<br/>상권 8곳 × 반경 2km"]
    D -- "아니오" --> F
    K --> F["조건 심사<br/>8곳 전부를 조건 전체로 다시 심사"]
    F --> G{"남은 상권<br/>2곳 미만?"}
    G -- "예" --> H["Critic<br/>탈락 사유 진단 · 완화안 비교 (Loop B)"]
    G -- "아니오" --> I
    H --> I["학생<br/>완화안 적용 · 조건 추가 · 조건 빼기"]
    I --> A
```

- 조건이 바뀔 때마다 한 바퀴 돕니다. 바뀐 것만이 아니라 **8곳 전부를 지금 걸린 조건 전체로 처음부터** 다시 심사하므로, 조건을 빼면 빠졌던 상권이 바로 돌아옵니다.
- 이미 검색한 장소는 저장된 결과를 다시 쓰고, 처음 보는 장소만 카카오를 부릅니다.
- 코드: `spotfit/filters.py` (`interpret` 해석, `ensure_places` 장소 검색, `apply` 심사, `suggest` Critic 완화안), 화면은 `app.py`의 `render_filter`.

### 평가용 검색 그래프 (앱에서는 쓰지 않음)

조건을 받아 Top 3 리포트를 쓰는 그래프(Planner → 워커 → Scorer → Critic → Synthesizer, Critic이 expand / rescore / synthesize로 라우팅)는
`graph.build_graph`로 저장소에 남아 있고 `eval_baseline.py`와 테스트가 씁니다. 그림: [`docs/graph_search.png`](docs/graph_search.png)

## 7. 에이전트 패턴 (수업 내용 기준)

수업(9~11주차)에서 다룬 패턴 중 SpotFit이 실제로 구현한 것만 적었습니다.

| 패턴 (수업) | SpotFit 구현 | 고른 이유 |
|---|---|---|
| **Parallelization · Send (fan-out / fan-in)** · 9주차 | Explore Planner가 `Send`로 24개 작업(워커 3종 × 상권 8곳)을 동시에 보내고, `merge_dict` 리듀서로 합쳐 Profiler에 넘김 (`graph.py`, `state.py`) | 상권별 API 조회는 서로 독립이라 동시에 돌리는 게 맞고, 결과는 상권 키로 겹치지 않게 합칠 수 있음 |
| **Reflection (Iterative)** · 10주차 | **Loop A:** Market이 표본 수를 평가 → 20건 미만이면 기간 3→6→12개월, 면적 ≤50㎡로 넓혀 다시 조회 (단계 제한).<br>**Loop B:** Critic이 남은 상권 수를 평가 → 탈락 사유를 세어 조건 수정안을 만들고 비교 | 안성 같은 지역은 거래가 적어 한 번 조회로는 시세를 믿을 수 없고, 조건을 걸면 0건으로 끝나기 쉬움 |
| **Human-in-the-Loop** · 10주차 | Critic의 완화안 중 무엇을 적용할지 학생이 고름 (화면의 "적용" 버튼) | 예산을 늘릴지 거리를 늘릴지는 학생의 가치 판단이라 시스템이 정하면 안 됨 |
| Routing (보조) · 9주차 | 입력 한 줄을 규칙 / LLM / "확인 불가"로 보내는 분기, Critic은 2곳 미만일 때만 작동 | 정해진 표현은 규칙으로 빠르고 정확하게, 모르는 표현만 LLM으로 |

수업 예제와 다른 점
- Reflection의 평가자가 LLM이 아니라 **규칙(Python)** 입니다. 평가 대상이 "표본 수", "남은 상권 수" 같은 숫자라서 결정론적으로 판단합니다.
- Human-in-the-Loop은 LangGraph `interrupt()`가 아니라 Streamlit 화면의 버튼으로 구현했습니다.
- Routing은 그래프의 조건부 엣지가 아니라 코드 안의 분기입니다 (그래프의 조건부 라우팅은 평가용 검색 그래프의 Critic에 있음).

함께 쓴 수업 기술: **Tool Use**(워커가 외부 API 3종 호출, 단 LLM이 도구를 고르는 function calling은 아님), **Structured Output**(조건 해석 LLM이 Pydantic 스키마로 답함),
**Custom Stream**(실시간 로그), **State + Reducer**.

쓰지 않은 패턴: Plan-and-Execute(Explore Planner는 LLM 계획 없이 후보 상권을 고정으로 조사), Supervisor / Network / Agent-as-Tool(에이전트 간 위임 없음),
Reflexion(실패 기억 없음), Prompt Chaining(LLM 호출을 잇지 않음), Persistence(checkpointer 없음).

## 8. 계산식

모두 `spotfit/scoring.py`(결정론적 Python). 상수는 `spotfit/config.py`.

- **환산월세** = 월세 + 보증금 × 4.5% ÷ 12 → 상권별 25% · 중앙값 · 75%
  - 대상: 최근 3개월, 전용 ≤33㎡, 월세 > 0, 보증금 ≤ 5천만 원 (고보증금 반전세는 학생 시장이 아니라 제외)
  - Loop A: 표본 < 20건이면 3 → 6 → 12개월, 그다음 ≤50㎡로 확장 (`SPOTFIT_MIN_SAMPLES`로 변경)
  - 표본 < 5건이면 시세를 믿지 않음: 카드에 ⚠, 예산 조건 통과 불가
- **월 통학 교통비** = 편도 요금 × (주 등교일 × 4주 × 2), 청년 기후동행카드 가격(기본 55,000원) 상한. 700m 이내는 도보로 0원
- **실질 월 주거비** = 환산월세 중앙값 + 월 통학 교통비
- **6축 점수(0~100):** 실질 비용 · 통학 · 정숙성(150m 내 술집·호프·노래방·PC방·모텔 가중 개수 W, `100·e^(−W/8)`) · 생활 편의(400m) · 식사·카공(400m) · 맞춤 장소(500m)
- **종합 점수** = 6축 가중평균 (② 남은 상권 순위에 사용)
- **장소 조건:** 상권 중심에서 가장 가까운 장소까지 거리 ≤ 조건 거리 (도보 1분 = 75m, 거리 생략 = 500m, 최대 2km)
- **Critic 완화 폭:** 예산 +7만 원 / 통학 +10분 / 정숙성 −15 / 장소 반경 +300m. 남은 상권이 2곳 미만일 때 작동

## 9. 데이터와 캐시

모든 API 응답은 `data/cache/<API>/`에 저장되고, 응답마다 출처(`live` · `cache` · `synthetic`)가 붙습니다.

| 데이터 모드 | 동작 |
|---|---|
| `auto` (기본) | 캐시가 있으면 캐시, 없으면 실제 API 호출 후 저장 (키가 없으면 synthetic) |
| `offline` | 캐시만 사용, 네트워크 호출 없음 |
| `refresh` | 캐시를 무시하고 다시 호출해 갱신 |
| `mock` | 전부 synthetic (테스트용) |

- **저장소에 있는 캐시:** 국토부 실거래(`data/cache/molit_rent/`, 공공데이터)만 포함합니다.
- **저장소에 없는 캐시:** 카카오·ODsay 응답은 약관상 재배포하지 않으므로 `.gitignore` 처리했습니다. 처음 받으면 `uv run warm_cache.py`로 채우세요.
- **② 장소 조건:** 상권마다 반경 2km로 한 번만 검색해 캐시하므로, 나중에 어떤 거리를 입력해도 같은 캐시를 씁니다. `warm_cache.py`가 자주 쓰는 장소 35종을 미리 받아 둡니다.
- **가짜 위치 금지:** ②에서 데이터가 없는 장소(offline 모드의 캐시 미스, 호출 실패)는 synthetic으로 채우지 않고 조건에서 빼며 이유를 알립니다.
- **검색 결과 정리:** 카카오 키워드 검색은 이름에 검색어가 들어간 곳도 찾아 주므로("공원"으로 "공원식당", "…낙원공원점"), 검색어가 더 긴 단어 안에만 있고 카카오 분류에도 없는 결과는 버립니다 (`tools/kakao.py`의 `relevant`).

## 10. 후보 상권은 어떻게 골랐나

다빈치캠퍼스의 상권 8곳은 [`data/zone_pools/cau_davinci.json`](data/zone_pools/cau_davinci.json)에 **직접 고른 후보 목록**입니다.
자동 탐색은 학교 주변 지하철역을 기준으로 하는데, 안성에는 지하철이 없어서 목록을 만들었습니다.

1. **학생이 실제로 자취하는 곳:** 원룸·편의점·부동산이 모인 곳을 카카오 로컬 데이터로 확인
2. **중심점은 데이터로:** 원룸촌 2곳은 후문 서쪽·남쪽에서 편의점·원룸·부동산이 몰린 지점, 안성 시내는 500m 격자로 훑어서 편의점·식당·원룸이 가장 많은 칸. 장소 조건은 이 중심점에서 잽니다
3. **시세를 낼 수 있게:** 국토부 실거래는 법정동(리) 단위로만 나오므로, 상권마다 법정동을 연결 (예: 구도심은 인지동 등 11개 동). 읍·면은 국토부 표기("대덕면 내리")를 씀
4. **통학 거리별로:** 학교 앞 도보권(후문 원룸촌, 차골길 원룸촌, 건지리) · 버스로 다니는 시내(한경대 원룸가, 구도심) · 외곽 대안(아양지구, 공도읍, 평택역)

- Explore Planner는 상권마다 기준 지명을 카카오에서 다시 찾아 좌표를 맞추고, 좌표의 법정동이 파일과 다르면 고친 뒤 로그에 남깁니다 (예: `안성 구도심: 좌표→법정동 보정 인지동 → 서인동`).
- 서울캠퍼스는 [`cau_seoul.json`](data/zone_pools/cau_seoul.json)에 11곳이 있습니다.
- 목록이 없는 학교는 카카오 지하철역(SW8) 반경 6km 탐색으로 후보를 자동으로 만듭니다 (2.5km 이내 1차, 그 밖은 외곽, 단계별 최대 6곳).
- 상권을 늘리려면 목록 파일에 추가하면 됩니다. `mock_*` 필드는 키가 없을 때 가상 데이터의 모양만 정하는 값입니다.

## 11. 한계와 향후 과제

- **시세는 법정동 단위입니다.** 장소 조건은 상권을 남기거나 뺄 뿐, 시세를 바꾸지 않습니다. 국토부는 단독·다가구 거래의 지번을 가리는데, 안성시 2026-11 월세 거래 155건 중 112건(72%)이 단독·다가구입니다. 원룸 건물 대부분이 다가구라 "대형마트 근처 건물만의 월세"는 계산할 수 없습니다.
  → 향후: 연립다세대·오피스텔(지번 있음)을 좌표로 바꿔 장소 근처 거래만의 시세를 내기. 다만 표본이 4분의 1로 줄어 Loop A가 자주 걸림
- **장소 조건은 상권 중심점 기준입니다.** 같은 상권 안에서도 집마다 거리가 다릅니다.
- **후보 상권을 사람이 골랐습니다.** 목록 밖의 동네는 보지 않습니다. → 향후: 버스 정류장·원룸 밀집도로 후보 자동 생성
- **학교 셔틀버스는 ODsay에 없습니다.** 셔틀이 다니는 외곽은 실제보다 불리하게 나올 수 있습니다.
- **매물 단위 정보(반려동물, 신축, 옵션, 관리비 등)는 보지 않습니다.** 카드의 다방·카카오맵 링크로 직접 확인해야 합니다.
- **Reflection의 평가자가 규칙 기반이고, Human-in-the-Loop은 화면 버튼입니다.** → 향후: LangGraph `interrupt()`와 checkpointer로 그래프 안에서 사람의 선택을 기다리기

미확인 사항
- [ ] 카드의 네이버 부동산 링크 포맷(`m.land.naver.com/map/위도:경도:줌/OR:OPST/B2`)은 검증하지 못함 (다방·카카오맵 링크는 확인)
- [ ] 정숙성 감쇠(`scoring.py`의 `NOISE_DECAY=8`)와 "조용한 곳" 기준(55점)은 실데이터로 더 조정할 여지가 있음
- [ ] 청년 기후동행카드 가격이 바뀌면 `SPOTFIT_PASS_CAP_KRW` 수정

## 12. 프로젝트 구조

```
spotfit/
├─ app.py                     Streamlit 화면: ① 둘러보기 · ② 조건 걸기 · 실시간 에이전트 로그
├─ run_cli.py                 터미널 백업 (같은 흐름을 저장된 데이터로 재생)
├─ warm_cache.py              실데이터 캐시 채우기 (--check / --places / --refresh)
├─ eval_baseline.py           평가 실험 E1~E3 → eval/results.md
├─ export_graph.py            LangGraph 구조 → docs/graph*.mmd, docs/graph*.png
├─ spotfit/
│  ├─ graph.py                build_explore_graph (앱) · build_graph (평가용 검색 그래프)
│  ├─ state.py                SpotFitState, merge_dict 리듀서
│  ├─ runner.py               그래프 실행과 이벤트 스트림, 데모 요청값
│  ├─ agents/
│  │  ├─ explorer.py          Explore Planner, Profiler
│  │  ├─ planner.py           학교·후보 상권 결정, 장소 표현 규칙 (검색 그래프의 Planner 포함)
│  │  ├─ market.py            국토부 실거래 → 환산월세 분포, Loop A
│  │  ├─ commute.py           ODsay 통학 시간·요금
│  │  ├─ commercial.py        카카오 로컬 편의시설·소음·장소
│  │  ├─ critic.py            탈락 사유 진단, 완화 폭 (② Critic과 검색 그래프가 공유)
│  │  ├─ scorer.py            검색 그래프의 Scorer
│  │  └─ synthesizer.py       검색 그래프의 리포트 (앱은 매물 링크 함수만 사용)
│  ├─ filters.py              ② 조건 해석 · 장소 검색 · 심사 · Critic 완화안
│  ├─ scoring.py              환산월세 · 교통비 · 6축 점수 (결정론적)
│  ├─ explore.py              상권 유형 분류, 지도 색 기준
│  ├─ zones.py                후보 목록 로드, 좌표·법정동 검증, 지하철역 기반 자동 탐색
│  ├─ llm.py, prompts.py      OpenAI 연결, 프롬프트
│  ├─ trace.py                에이전트 로그 (LangGraph custom stream)
│  ├─ ui_charts.py            Plotly 지도·차트
│  ├─ config.py               상수와 .env 설정
│  └─ tools/                  kakao.py · molit.py · odsay.py · cache.py(캐시·출처 태그) · mock.py(synthetic)
├─ data/
│  ├─ zone_pools/             cau_davinci.json (8곳) · cau_seoul.json (11곳)
│  └─ cache/                  API 응답 캐시 (molit_rent만 저장소에 포함)
├─ docs/                      발표 PPT · 데모 대본 · 그래프 그림
└─ tests/                     pytest 32개
```

## 13. 테스트와 평가

`uv run pytest -q` → 32개, 네트워크 없이 mock 데이터로 실행합니다.

| 파일 | 개수 | 확인하는 것 |
|---|---|---|
| `tests/test_scoring.py` | 7 | 환산월세 공식, 분위수, 교통비 횟수·상한, 축 점수, 가중치·종합 점수, 하드 조건 |
| `tests/test_graph.py` | 5 | 검색 그래프에서 Loop A·B가 둘 다 발동하는 시나리오, 완화가 필요 없는 시나리오, 실질 비용 = 월세 + 교통비, 규칙 파서, 조사·가드레일 |
| `tests/test_explore.py` | 6 | 둘러보기 그래프가 모든 상권을 조사, 상권 유형 분류, 필수 장소 파싱과 완화 (화면에서 뺀 찜 기능의 선호 추론 테스트 포함) |
| `tests/test_filters.py` | 7 | ② 조건 종류별 파싱, 같은 종류 조건 교체, 깔때기와 탈락 사유, Critic 완화안 순서 |
| `tests/test_places.py` | 7 | 아무 장소 조건("대형마트 도보 20분", "다이소"), 데이터 없는 장소를 가짜로 채우지 않기, 카카오 검색 결과 정리 |

`uv run eval_baseline.py` (평가용 검색 그래프 사용, 결과는 `eval/results.md`)
- **E1 계산 정확도:** 환산월세 + 교통비를 LLM 단독으로 계산했을 때와 Python 계산 비교
- **E2 단일 LLM 추천:** 같은 시나리오에서 LLM 혼자 추천한 답과 SpotFit의 답을 나란히 저장
- **E3 0건 복구:** Loop B 없는 정적 필터와 SpotFit을 빡빡한 조건 묶음에서 비교, Loop A 확장 통계

## 14. 팀 역할 ↔ 산출물

| 역할 | 파일 |
|---|---|
| Role 1 External Tools & Cache | `spotfit/tools/` (`kakao.py`, `molit.py`, `odsay.py`, `cache.py`, `mock.py`), `warm_cache.py`, `data/cache/` |
| Role 2 Agent Orchestration | `spotfit/graph.py`, `state.py`, `agents/explorer.py`, `agents/planner.py`, `agents/market.py`, `agents/critic.py`, `trace.py` |
| Role 3 Scoring & Eval | `spotfit/scoring.py`, `spotfit/filters.py`, `agents/scorer.py`, `agents/synthesizer.py`, `prompts.py`, `eval_baseline.py`, `tests/` |
| Role 4 Demo UI & Slides | `app.py`, `spotfit/ui_charts.py`, `run_cli.py`, `docs/` |

## 15. 발표 자료

- [`docs/spotfit_agentic_patterns.pptx`](docs/spotfit_agentic_patterns.pptx): 영어 슬라이드 6장 (Why we built SpotFit · How SpotFit works · Monthly cost · Agent patterns · Two reflection loops), 발표자 노트 포함
- [`docs/demo_scenario_anseong.md`](docs/demo_scenario_anseong.md): 시연 순서, 실제 숫자, 즉석 요구 받기, 질문 대비
- [`docs/graph.png`](docs/graph.png) / [`docs/graph_search.png`](docs/graph_search.png): LangGraph가 그린 그래프
