---
title: "[Docker] 3. Docker Compose로 FastAPI와 Elasticsearch 연결하기 — 데이터 영속화부터 연결 장애 진단까지"
categories:
  - Docker
tags:
  - Docker
toc: true
toc_sticky: true
toc_label: "Docker Compose로 FastAPI와 Elasticsearch 연결하기 — 데이터 영속화부터 연결 장애 진단까지"
---

# 개요

FastAPI의 `/info`가 HTTP 200을 반환했을 때, 제가 확인한 것은 API가 요청을 받는다는 사실이었습니다. FastAPI가 Elasticsearch를 찾고 응답까지 읽었는지는 `/es-info`를 호출한 뒤에야 확인할 수 있었습니다. 응답에는 제가 설정한 클러스터 이름 `docker-learning`과 Elasticsearch 버전 `9.5.6`이 들어 있었습니다.

이 글에서는 그 두 요청이 지나가는 경로를 출발점으로, 금융 RAG 서비스의 검색 API를 컨테이너 두 개로 구성한 과정을 정리합니다. 입력 데이터는 테스트 문서 한 건입니다. 학습 당시 결과와 독자가 다시 실행할 수 있도록 정리한 예제를 함께 담았습니다. 첫 번째 본편에서는 이미지·컨테이너·Dockerfile·빌드 캐시를, 별도 환경 준비 글에서는 iwinv Ubuntu VM과 Docker 설치를 다뤘습니다.

# 1. 어디에서 누구에게 요청하는지 먼저 정합니다

| 요청을 보내는 곳 | 실습 당시 요청 주소 | 확인하는 내용 |
| --- | --- | --- |
| SSH로 접속한 Ubuntu VM | `http://127.0.0.1:18080/info` | VM의 호스트 포트를 통해 FastAPI가 응답하는지 확인합니다. |
| Ubuntu VM | `http://127.0.0.1:18080/es-info` | FastAPI가 설정된 Elasticsearch 주소로 요청을 보내고 그 응답을 읽는지 확인합니다. |
| `api` 컨테이너 | `http://elasticsearch:9200/` | 같은 Docker 네트워크에서 서비스 이름과 컨테이너 포트로 Elasticsearch에 접근합니다. |
| `elasticsearch` 컨테이너 | `http://127.0.0.1:9200/_cluster/health` | Elasticsearch 자신이 보고하는 클러스터 상태를 확인합니다. |

실습 서버는 Ubuntu 24.04 LTS, 4 vCPU, RAM 4 GB, NVMe 50 GB였습니다. SSH 접속 뒤 VM에서 `free -h`, `df -h /`, `sysctl vm.max_map_count`를 실행했습니다. 통합 실습 직전 가용 메모리는 약 3.3 GiB, 루트 파일시스템의 가용 공간은 약 44 GB였고 `vm.max_map_count`는 `1048576`이었습니다. 이 글의 통합 예시는 이 VM에서 Elasticsearch 한 개를 실행하는 조건입니다.

아래 명령은 **같은 Ubuntu Bash 셸**에서 실행합니다. 재현용 리소스에는 `blog-` 이름을 사용합니다. 통합 API의 재현용 호스트 포트는 `18180`입니다. 고정된 ID나 시간을 비교할 때에는 자기 터미널의 값을 사용합니다. 파일 권한 실습은 원래 환경과 같은 rootful Docker 및 VM의 root 셸을 기준으로 합니다.

```bash
mkdir -p "$HOME/docker-blog-labs"
lab_root=$(mktemp -d "$HOME/docker-blog-labs/compose.XXXXXX")
cd "$lab_root"
```

---

# 2. 컨테이너가 파일을 썼을 때 어디에 남는지 실험합니다

컨테이너 안에서는 모두 파일 경로로 보입니다. 파일의 수명은 **그 경로에 어떤 저장공간을 연결했는지**에 따라 달라집니다.

| 저장 방식 | 파일이 놓이는 곳 | 이 프로젝트에서의 용도 |
| --- | --- | --- |
| 컨테이너 쓰기 가능 계층 | 해당 컨테이너의 파일시스템 변경분 | 교체할 때 사라져도 되는 임시 파일 |
| Named Volume | Docker가 이름으로 관리하는 저장공간 | Elasticsearch가 기록한 인덱스 데이터 |
| Bind Mount | Docker 호스트의 지정한 파일 또는 디렉터리 | VM에 이미 있는 금융 CSV를 읽는 작업 |

## 같은 컨테이너의 재시작과 새 컨테이너의 차이

```bash
docker run -d --name blog-fs busybox:1.37 sleep 3600
docker exec blog-fs sh -c 'mkdir -p /data && echo first > /data/result.txt'
docker stop blog-fs
docker start blog-fs
docker exec blog-fs cat /data/result.txt

docker stop blog-fs
docker rm blog-fs
docker run --rm busybox:1.37 sh -c 'test ! -e /data/result.txt && echo missing'
```

첫 번째 `cat`의 예상 출력은 `first`이고, 마지막 명령의 예상 출력은 `missing`입니다. `stop`과 `start`는 기존 컨테이너의 쓰기 가능 계층을 재사용합니다. 같은 이미지로 새 컨테이너를 만들면 자체 쓰기 가능 계층으로 시작합니다.

## Named Volume과 Bind Mount를 각각 연결합니다

```bash
docker volume create blog-rag-volume
docker run --rm --mount type=volume,src=blog-rag-volume,dst=/data \
  busybox:1.37 sh -c 'echo volume-data > /data/result.txt'
docker run --rm --mount type=volume,src=blog-rag-volume,dst=/data \
  busybox:1.37 cat /data/result.txt

mkdir -p "$lab_root/input"
printf 'ticker,price\nDEMO,100\n' > "$lab_root/input/prices.csv"
docker run --rm --mount "type=bind,src=$lab_root/input,dst=/input,readonly" \
  busybox:1.37 cat /input/prices.csv
```

두 번째 컨테이너에서 `volume-data`를 읽을 수 있습니다. 첫 번째 컨테이너를 `--rm`으로 제거했더라도 **같은 이름의 Volume**을 연결했기 때문입니다. CSV는 VM 디렉터리에 있는 원본을 `/input/prices.csv`로 읽습니다. SSH를 시작한 MacBook에만 있는 파일을 쓰려면 먼저 VM으로 전달해야 합니다. `readonly`는 컨테이너가 이 마운트를 통해 원본을 수정하는 것을 막습니다.

이 절의 `blog-rag-volume`에는 위에서 만든 예제 파일만 있습니다. 확인을 마쳤으면 `docker volume rm blog-rag-volume`으로 정리할 수 있습니다.

---

# 3. 호스트 포트를 열지 않고 컨테이너끼리 연결합니다

검색 서버를 사용자 정의 브리지 네트워크에 연결하면 같은 네트워크의 클라이언트가 이름으로 서버를 찾을 수 있습니다. 먼저 Elasticsearch보다 시작이 빠른 HTTP 서버로 **이름 해석과 요청 경로**만 확인했습니다.

```bash
docker network create blog-rag-net
docker run -d --name blog-search --network blog-rag-net python:3.12-slim \
  python -m http.server 8000 --bind 0.0.0.0

docker run --rm --network blog-rag-net python:3.12-slim \
  python -c "from urllib.request import urlopen; print(urlopen('http://blog-search:8000/', timeout=3).status)"

docker run --rm --network blog-rag-net python:3.12-slim \
  python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/', timeout=3)"
```

첫 번째 요청은 `200`을 반환하고, 두 번째 요청은 연결 오류를 냅니다. 두 번째 명령에서 `127.0.0.1`은 방금 실행한 **클라이언트 컨테이너 자신**입니다. 두 요청 모두 같은 Docker 네트워크에서 발생했고, HTTP 서버를 띄울 때 호스트 포트를 게시하지 않았습니다. `-p` 없이 접근할 수 있는 이유는 네트워크가 두 컨테이너 사이에 통신 경로를 제공하기 때문입니다. 이름 해석은 그 경로에서 서버 주소를 찾는 일을 담당합니다. [Docker의 브리지 네트워크 설명](https://docs.docker.com/engine/network/drivers/bridge/)

자동 생성된 기본 `bridge`에서는 사용자 정의 브리지처럼 컨테이너 이름이 자동 등록된다고 가정할 수 없습니다. IP를 알고 있으면 접근 가능한 경우에도 컨테이너를 교체하면 IP가 바뀔 수 있습니다. 금융 RAG의 설정에는 같은 네트워크에 등록된 **Compose 서비스 이름**을 사용했습니다. [Compose 네트워킹](https://docs.docker.com/compose/how-tos/networking/)

```bash
docker stop blog-search
docker rm blog-search
docker network rm blog-rag-net
```

두 컨테이너를 모두 기본 `bridge`에 놓고 같은 요청을 보내는 재현 방법도 있습니다. 일반적인 기본 설정에서 이 브리지는 임의로 붙인 컨테이너 이름을 DNS에 자동 등록하지 않습니다. 직접 확인한 IP로는 수신 중인 서버에 접속할 수 있습니다.

```bash
docker run -d --network bridge --name blog-default-search python:3.12-slim \
  python -m http.server 8000 --bind 0.0.0.0
default_ip=$(docker inspect blog-default-search | python3 -c \
  'import json, sys; print(json.load(sys.stdin)[0]["NetworkSettings"]["Networks"]["bridge"]["IPAddress"])')
docker run --rm --network bridge python:3.12-slim python -c \
  "import socket; print(socket.gethostbyname('blog-default-search'))"
docker run --rm --network bridge python:3.12-slim python -c \
  "import sys; from urllib.request import urlopen; print(urlopen('http://' + sys.argv[1] + ':8000/', timeout=3).status)" \
  "$default_ip"
docker stop blog-default-search
docker rm blog-default-search
```

별도 DNS나 링크를 구성하지 않은 실습 VM에서 이름 조회 명령은 오류가 예상되며, 그다음 IP 주소를 사용한 요청의 예상 결과는 `200`입니다. 애플리케이션 설정에는 교체 때 달라질 수 있는 IP 주소를 고정해 두지 않습니다.

---

# 4. Compose의 재시작과 재생성을 구별합니다

Dockerfile로 이미지 하나를 만드는 방법을 정의했다면, `compose.yaml`에는 여러 서비스가 어떤 이미지와 설정으로 함께 실행될지 적습니다. 이번에는 서버 포트를 바꾼 뒤 **어느 명령에서 실제 컨테이너가 교체되는지** 확인합니다.

```bash
mkdir "$lab_root/lifecycle"
cd "$lab_root/lifecycle"
cat > compose.yaml <<'YAML'
name: blog-compose-lifecycle
services:
  server:
    image: python:3.12-slim
    command: ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
  client:
    image: python:3.12-slim
    command: ["sleep", "infinity"]
YAML

docker compose up -d
docker compose ps -q server
docker compose exec -T client python -c \
  "from urllib.request import urlopen; print(urlopen('http://server:8000/', timeout=3).status)"
```

`networks:`와 `ports:`를 생략해도 기본 Compose 네트워크가 생기고, `client`에서 `server:8000`으로 요청할 수 있습니다. 다음은 방금 만든 예제 파일의 포트를 `9000`으로 바꾸는 과정입니다.

```bash
sed -i 's/"8000"/"9000"/' compose.yaml
docker compose stop
docker compose start
docker compose ps -q server
docker compose exec -T client python -c \
  "from urllib.request import urlopen; print(urlopen('http://server:8000/', timeout=3).status)"

docker compose up -d
docker compose ps -q server
docker compose exec -T client python -c \
  "from urllib.request import urlopen; print(urlopen('http://server:9000/', timeout=3).status)"
```

학습 당시 `stop` 후 `start`에서는 ID와 `8000` 응답이 유지됐습니다. `up -d` 뒤에는 서버 ID가 바뀌고 `9000`에서 응답했습니다. 마지막으로 `down` 이후의 동작도 확인했습니다.

```bash
docker compose down
docker compose start
docker compose ps -a
docker compose up -d
docker compose exec -T client python -c \
  "from urllib.request import urlopen; print(urlopen('http://server:9000/', timeout=3).status)"
docker compose down
```

`down` 직후 `start`에서는 시작할 기존 컨테이너가 없어 실습에서 오류가 나왔습니다. `up -d`를 실행하면 파일에 선언한 구성으로 다시 생성합니다. 서버를 시작한 직후 요청했다면 `docker compose logs server`로 수신 준비 상태를 확인하고 요청을 다시 보냅니다. [Compose up](https://docs.docker.com/reference/cli/docker/compose/up/) · [Compose down](https://docs.docker.com/reference/cli/docker/compose/down/)

---

# 5. 설정 변경, 소스 변경, 데이터 보존을 한 환경에서 비교합니다

금융 RAG API에서 접속 주소는 실행 환경마다 바뀌고, 소스는 배포 버전마다 바뀌며, 검색 데이터는 컨테이너보다 오래 보존해야 합니다. 서로 어떻게 다르게 적용되는지 보려고 작은 프로젝트를 만들었습니다.

```bash
mkdir -p "$lab_root/config/api"
cd "$lab_root/config"
printf 'API_HOST_PORT=18181\n' > .env
printf 'LOG_LEVEL=INFO\n' > app.env
cat > api/show.py <<'PY'
import os

print("revision=1")
for name in ("APP_ENV", "LOG_LEVEL", "API_HOST_PORT"):
    print(name, os.getenv(name))
PY

cat > api/Dockerfile <<'DOCKERFILE'
FROM python:3.12-slim
WORKDIR /srv
COPY show.py .
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
DOCKERFILE

cat > compose.yaml <<'YAML'
name: blog-compose-data
services:
  api:
    build: ./api
    env_file: app.env
    environment:
      APP_ENV: demo
      LOG_LEVEL: DEBUG
    ports:
      - "127.0.0.1:${API_HOST_PORT}:8000"
    volumes:
      - api-data:/data
volumes:
  api-data: {}
YAML

docker compose up -d --build
docker compose port api 8000
docker compose exec -T api python show.py
docker volume ls --filter name=blog-compose-data_api-data
```

이름이 같은 셸 환경변수를 따로 지정하지 않았다고 가정합니다. 재현 예제의 호스트 포트는 `18181`입니다. 컨테이너에서 읽은 값은 `APP_ENV demo`, `LOG_LEVEL DEBUG`, `API_HOST_PORT None`입니다. `environment`에서 지정한 값이 서비스의 `env_file` 값보다 우선합니다. `.env`의 포트 값은 Compose 파일의 `${API_HOST_PORT}` 자리를 채웠고, 이 예제에서는 컨테이너 환경에 전달하는 항목을 두지 않았습니다. [Compose의 환경변수 설정](https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/) · [Compose 파일의 변수 치환](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)

```bash
docker compose ps -q api
docker compose exec -T api sh -c \
  'echo volume-data > /data/result.txt && echo container-data > /srv/result.txt'
sed -i 's/APP_ENV: demo/APP_ENV: test/' compose.yaml
docker compose up -d
docker compose ps -q api
docker compose exec -T api python show.py
docker compose exec -T api cat /data/result.txt
docker compose exec -T api sh -c 'test ! -e /srv/result.txt && echo missing'
```

재생성 뒤 ID가 바뀌고 환경값은 `test`가 됩니다. `/data/result.txt`는 유지되고 `/srv/result.txt`는 사라집니다. 최상위 `volumes` 선언은 저장공간을 정의하고, 서비스 아래의 `api-data:/data`가 실제 쓰기 경로를 연결합니다. 원래 실습에서 확인한 Volume 이름은 `compose-api-lab_api-data`였습니다. 재현본에서는 프로젝트 이름이 달라 `blog-compose-data_api-data`를 사용합니다.

```bash
sed -i 's/revision=1/revision=2/' api/show.py
docker compose up -d
docker compose exec -T api python show.py
docker compose up -d --build
docker compose exec -T api python show.py
```

처음에는 이미지에 복사했던 `revision=1`을 읽습니다. `--build`로 소스 변경을 포함한 이미지를 만든 뒤에는 `revision=2`를 읽습니다. 실행 중 소스를 연결하는 Bind Mount를 쓰면 이 예제와 변경 반영 방식이 달라집니다.

```bash
docker compose down
docker compose up -d
docker compose exec -T api cat /data/result.txt

# 이 명령은 blog-compose-data 프로젝트의 실험용 Volume과 그 안의 파일을 삭제합니다.
docker compose down -v
docker compose up -d
docker compose exec -T api sh -c 'test ! -e /data/result.txt && echo missing'
docker compose down -v
```

일반 `down` 후에는 `volume-data`가 남습니다. `down -v` 뒤 `up`을 하면 Volume이 같은 이름으로 새로 생기지만 이전 결과 파일은 없습니다. `-v`를 사용하면 이 프로젝트에 선언한 Named Volume과 컨테이너에 연결했던 익명 Volume을 제거합니다. 외부 리소스로 지정한 Volume은 별도로 관리합니다. 뒤의 Elasticsearch 영속화 실습에서는 일반 `down`을 사용합니다. [Volume의 수명](https://docs.docker.com/engine/storage/volumes/) · [Compose down의 옵션](https://docs.docker.com/reference/cli/docker/compose/down/)

---

# 6. 컨테이너 시작과 HTTP로 요청을 받을 준비를 구분합니다

`running`은 컨테이너의 주 프로세스가 실행 중이라는 뜻입니다. `healthy`는 지정한 검사 명령의 결과를 반영하는 별도 상태입니다. 예를 들어 API가 자기 `/info`만 검사하면, Elasticsearch의 주소를 잘못 설정해도 API 자체의 상태는 `healthy`일 수 있습니다.

| 설정 | 판단 기준 |
| --- | --- |
| `timeout` | 한 번의 검사가 응답을 기다릴 수 있는 시간입니다. |
| `start_period` | 초기화 중이고 아직 한 번도 성공하지 않았다면, 이 기간에 시작한 검사의 실패는 연속 실패 횟수에서 제외합니다. 검사 한 건의 `timeout`은 그대로 적용합니다. |
| `retries` | 몇 번 연속 실패하면 `unhealthy`로 표시할지 지정합니다. |
| `depends_on`의 `condition: service_healthy` | Compose가 의존 서비스의 건강 상태를 확인한 뒤 다음 서비스를 시작합니다. |

초기 유예 기간 안에도 검사는 실행될 수 있습니다. 한 번 성공하면 즉시 `healthy`가 될 수 있고 이후 실패는 연속 실패 횟수에 들어갑니다. 실습 중 헷갈렸던 두 질문, 즉 “한 번의 검사가 얼마나 기다리는가”와 “그 실패를 횟수에 넣는가”는 서로 다른 설정으로 답할 수 있습니다. [Dockerfile HEALTHCHECK](https://docs.docker.com/reference/dockerfile/#healthcheck) · [Compose 시작 순서](https://docs.docker.com/compose/how-tos/startup-order/)

## 준비 전후를 HTTP 응답으로 확인합니다

다음은 실습에서 확인한 동작을 짧게 재현한 예제입니다. 서버 프로세스는 바로 시작하고, VM에서 `gate/ready` 파일을 만드는 순간 `GET /ready`의 응답이 404에서 200으로 바뀝니다. 클라이언트에는 서버가 `healthy`가 된 뒤 시작하는 조건을 붙였습니다.

```bash
mkdir -p "$lab_root/ready/gate"
cd "$lab_root/ready"
cat > compose.yaml <<'YAML'
name: blog-http-ready
services:
  server:
    image: python:3.12-slim
    command: ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0", "--directory", "/gate"]
    volumes:
      - ./gate:/gate:ro
    healthcheck:
      test: ["CMD", "python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=1).close()"]
      interval: 2s
      timeout: 2s
      retries: 2
      start_period: 30s
      start_interval: 1s
  client:
    image: python:3.12-slim
    command: ["sleep", "infinity"]
    depends_on:
      server:
        condition: service_healthy
YAML

docker compose pull
docker compose up -d server
docker compose ps
(sleep 6 && touch gate/ready) &
docker compose up -d --wait
docker compose ps
docker compose exec -T client python -c \
  "from urllib.request import urlopen; print(urlopen('http://server:8000/ready', timeout=3).status)"
```

첫 번째 `ps`에서는 준비 파일이 생기기 전의 서버 상태를 볼 수 있습니다. `up -d --wait`는 서비스의 실행·건강 상태를 기다리고, `client`에서 보낸 요청은 `200`을 반환합니다. 명령을 한 줄씩 천천히 실행해 이미 서버가 `unhealthy`가 됐다면 `gate/ready` 파일이 생긴 뒤 `docker compose up -d --wait`로 확인합니다.

```bash
rm gate/ready
# 연속 두 번의 검사 이후 server가 unhealthy가 될 때까지 상태를 확인합니다.
docker compose ps
docker compose logs --tail 10 server
docker compose ps
touch gate/ready
docker compose up -d --wait
docker compose down
```

서버의 검사가 실패해도 이미 시작한 클라이언트는 계속 실행될 수 있습니다. `depends_on`의 시작 조건, 실행 중인 서비스의 재시도 처리, 컨테이너 재시작 정책은 각각 다른 일을 합니다.

# 7. FastAPI와 ElasticSearch로 같은 구조를 구성합니다

이제 HTTP 서버 두 개의 역할을 실제 애플리케이션으로 바꿉니다. `/info`는 FastAPI 자체 상태를, `/es-info`는 FastAPI가 Elasticsearch 루트 API를 호출한 결과를 보여 줍니다. `/secret-status`는 실습용 키 파일을 읽을 수 있는지만 확인합니다.

## FastAPI 파일과 이미지

```bash
mkdir -p "$lab_root/stack/api" "$lab_root/stack/secrets"
cd "$lab_root/stack"
printf 'fastapi==0.163.1\nuvicorn==0.54.0\n' > api/requirements.txt
cat > api/main.py <<'PY'
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException

app = FastAPI()


@app.get("/info")
def info():
    return {"service": "rag-api", "environment": os.environ["APP_ENV"]}


@app.get("/es-info")
def es_info():
    url = os.environ["ES_URL"].rstrip("/") + "/"
    try:
        with urlopen(url, timeout=3) as response:
            cluster = json.load(response)
    except (URLError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail="Elasticsearch connection failed") from exc
    return {
        "connected": True,
        "cluster_name": cluster["cluster_name"],
        "version": cluster["version"]["number"],
    }


@app.get("/secret-status")
def secret_status():
    key_file = Path(os.environ["LLM_API_KEY_FILE"])
    return {"configured": bool(key_file.read_text(encoding="utf-8").strip())}
PY

cat > api/Dockerfile <<'DOCKERFILE'
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home app
COPY --chmod=0644 main.py .
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
DOCKERFILE

cat > api/.dockerignore <<'IGNORE'
.git
.env
.env.*
secrets/
__pycache__/
*.pyc
.venv/
IGNORE

chmod 700 secrets
(umask 077; printf '%s\n' 'example-only' > secrets/llm_api_key.txt)
chmod 600 secrets/llm_api_key.txt
```

빌드 컨텍스트는 `./api`입니다. 키 파일은 그 바깥인 `./secrets`에 두고 실행 시점에 연결합니다. 이미지에 복사하는 소스 파일은 UID 10001도 읽을 수 있도록 설정했습니다. 기본 프로세스는 셸을 거치지 않고 Uvicorn을 시작합니다. 실습 키는 외부 LLM 서비스에 사용할 수 없는 예제 문자열입니다.

## compose.yaml

```bash
cat > compose.yaml <<'YAML'
name: blog-fastapi-es
services:
  api:
    build: ./api
    ports:
      - "127.0.0.1:18180:8000"
    environment:
      APP_ENV: lab
      ES_URL: http://elasticsearch:9200
      LLM_API_KEY_FILE: /run/secrets/llm_api_key
    secrets:
      - llm_api_key
    depends_on:
      elasticsearch:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/info', timeout=2).close()"]
      interval: 10s
      timeout: 3s
      retries: 5
      start_period: 15s
    networks:
      - app-net
  elasticsearch:
    image: docker.elastic.co/elasticsearch/elasticsearch:9.5.6
    environment:
      discovery.type: single-node
      cluster.name: docker-learning
      xpack.security.enabled: "false"
    mem_limit: 2g
    volumes:
      - es-data:/usr/share/elasticsearch/data
    healthcheck:
      test:
        - CMD-SHELL
        - >-
          curl -fsS --max-time 4
          'http://127.0.0.1:9200/_cluster/health?wait_for_status=yellow&timeout=3s'
          | grep -Eq '"status"[[:space:]]*:[[:space:]]*"(yellow|green)"'
      interval: 10s
      timeout: 5s
      retries: 12
      start_period: 60s
    networks:
      - app-net
networks:
  app-net:
    driver: bridge
volumes:
  es-data: {}
secrets:
  llm_api_key:
    file: ./secrets/llm_api_key.txt
YAML

docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:18180/info
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:18180/es-info
docker compose exec -T elasticsearch curl -fsS \
  'http://127.0.0.1:9200/_cluster/health?pretty'
docker stats --no-stream
```

이 단일 노드 실습은 테스트 데이터만 사용했고, Elasticsearch의 인증을 꺼 둔 상태에서 ES 포트를 호스트에 게시하지 않았습니다. API만 VM의 루프백에 게시했습니다. 외부에서 사용하는 배포 환경에서는 Elasticsearch의 인증과 TLS를 구성합니다. [Elastic의 단일 노드 실습](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-docker-basic) · [Docker 배포 환경 설정](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-docker-prod)

## VM에서 확인한 결과

| 관찰 항목 | 당시 결과 | 해석 |
| --- | --- | --- |
| `docker compose ps` | API와 Elasticsearch가 모두 `healthy` | 각 서비스가 자기 Healthcheck 조건을 충족했습니다. |
| `/info` | `{"service":"rag-api","environment":"lab"}`, HTTP 200 | API가 실행 환경값을 읽고 요청에 응답했습니다. |
| `/es-info` | `{"connected":true,"cluster_name":"docker-learning","version":"9.5.6"}`, HTTP 200 | API가 실제 Elasticsearch에 접속해 응답 본문까지 읽었습니다. |
| 클러스터 상태 | `green`, 노드 1개, 활성 primary shard 2개, 미할당 shard 0개 | 이 시점에는 할당 대상 shard가 모두 배치돼 있었습니다. |
| Elasticsearch 메모리 | `1.427 GiB / 2 GiB` | 관찰 시점의 컨테이너 사용량과 한도입니다. |

`wait_for_status=yellow`는 **적어도 yellow**를 기다리는 조건이므로 `green`도 통과합니다. `yellow`는 모든 primary shard가 할당됐지만 적어도 하나의 replica shard가 미할당이라는 뜻입니다. 두 색은 메모리 사용률로 결정되지 않습니다. [Elasticsearch 클러스터 상태 API](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-cluster-health)

`mem_limit: 2g`는 컨테이너 전체의 메모리 한도입니다. Elasticsearch의 기본 JVM 힙 크기는 시작할 때 노드 역할과 사용할 수 있는 메모리 등을 바탕으로 정해집니다. 문서가 증가하면 실제 힙 사용량은 달라질 수 있고, 시작할 때 정한 최대 힙이 문서 수에 맞춰 자동으로 커지는 것은 아닙니다. [Elasticsearch JVM 설정](https://www.elastic.co/docs/reference/elasticsearch/jvm-settings)

---

# 8. 검색 문서가 이미지와 독립적으로 보존되는지 확인합니다.

단순히 컨테이너를 재시작하면 쓰기 가능 계층도 남습니다. 그래서 문서 한 건을 저장한 뒤 **기존 컨테이너를 제거하고**, 새 컨테이너에서 같은 문서를 읽었습니다. 아래 명령은 `blog-fastapi-es` 예제 디렉터리에서 실행합니다.

```bash
cd "$lab_root/stack"
docker compose exec -T elasticsearch curl -fsS -X PUT \
  -H 'Content-Type: application/json' \
  'http://127.0.0.1:9200/docker-volume-lab/_doc/1?refresh=wait_for' \
  -d '{"message":"saved-in-es-volume"}'
docker compose ps -q elasticsearch
docker compose down
docker compose up -d --wait
docker compose ps -q elasticsearch
docker compose exec -T elasticsearch curl -fsS \
  'http://127.0.0.1:9200/docker-volume-lab/_doc/1?pretty'
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:18180/es-info
```

학습 당시 Elasticsearch 컨테이너 ID가 바뀌었습니다. 다시 `PUT`하지 않았는데도 `found: true`와 기존 `message`를 읽을 수 있었고 `/es-info`도 다시 200이었습니다. API는 ES 데이터 Volume을 마운트하지 않습니다. 검색 요청을 HTTP로 보내면 Elasticsearch가 자신에게 연결된 저장공간에서 문서를 읽습니다.

새 VM에도 같은 이름의 로컬 Volume을 만들 수 있지만 이전 VM에 쓴 문서는 원래 디스크에 남습니다. 실제로 검색 데이터를 이전하려면 별도의 이전 절차가 필요합니다. Elasticsearch가 지원하는 백업·복구 방식은 스냅샷입니다. [Docker의 저장공간](https://docs.docker.com/engine/storage/) · [Elasticsearch 스냅샷 및 복구](https://www.elastic.co/docs/deploy-manage/tools/snapshot-and-restore)

---

# 9. 파일 기반 Secret과 non-root 사용자가 만나는 지점을 확인합니다

`secrets`의 최상위 선언은 Secret의 원본을 정합니다. 서비스 아래의 `secrets`가 접근할 서비스를 지정합니다. `LLM_API_KEY_FILE`은 프로그램이 열어야 할 파일 경로입니다. Python 코드는 그 파일을 직접 읽습니다. 로컬 Compose의 파일 기반 Secret은 원본 파일을 bind mount하므로 VM 파일 권한이 실제 읽기 성공 여부에 영향을 줍니다. VM의 원본은 별도 보호가 필요한 파일로 남습니다. [Compose Secrets](https://docs.docker.com/compose/how-tos/use-secrets/)

```bash
cd "$lab_root/stack"
docker compose exec -T api python -c \
  "import os; print(os.getenv('LLM_API_KEY_FILE'), 'LLM_API_KEY' in os.environ)"
docker compose exec -T elasticsearch sh -c \
  'test ! -e /run/secrets/llm_api_key && echo no-key-file'
api_image=$(docker compose images -q api)
docker run --rm --entrypoint python "$api_image" -c \
  "from pathlib import Path; print(Path('/run/secrets/llm_api_key').exists())"
```

첫 줄의 검사에서는 `/run/secrets/llm_api_key False`가 예상됩니다. 앱에 전달된 환경변수는 파일 경로이고 `LLM_API_KEY`라는 환경변수는 만들지 않았습니다. 다음 두 검사는 Secret을 부여하지 않은 Elasticsearch와, 같은 API 이미지로 따로 실행한 컨테이너를 확인합니다. 예상 결과는 각각 `no-key-file`과 `False`입니다. 어떤 검사도 키의 실제 내용을 출력할 필요가 없습니다.

```bash
cd "$lab_root/stack"
docker compose exec -T api sh -c 'grep -E "^(Uid|Gid):" /proc/1/status'
docker compose exec -T api ls -ln /run/secrets/llm_api_key
curl -sS -o /dev/null -w 'HTTP %{http_code}\n' \
  http://127.0.0.1:18180/secret-status
docker compose logs --tail 40 api
```

VM에 root로 SSH 접속해 Docker를 실행했지만, API 주 프로세스의 UID와 GID는 모두 `10001`이었습니다. 원본 Secret 파일이 `root:root` 소유이고 권한이 `600`일 때 `/secret-status`는 HTTP 500이었습니다. 로그에는 다음 오류가 남았습니다.

```text
PermissionError: [Errno 13] Permission denied: '/run/secrets/llm_api_key'
```

파일 내용을 공개하지 않고 **API 프로세스의 그룹에만 읽기 권한**을 추가했습니다. 현재 마운트한 파일 자체의 소유 그룹과 권한을 변경합니다.

```bash
chgrp 10001 secrets/llm_api_key.txt
chmod 640 secrets/llm_api_key.txt
docker compose exec -T api ls -ln /run/secrets/llm_api_key
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:18180/secret-status
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:18180/es-info
```

두 경로 모두 HTTP 200으로 응답했습니다. 권한 `640`의 가운데 숫자 `4`가 그룹의 읽기 권한입니다. 소유자 쓰기와 그룹 읽기를 구분했기 때문에 API 프로세스는 키를 읽을 수 있고 파일 수정 권한은 얻지 않습니다. `/secret-status`가 확인한 범위는 키 파일 읽기까지입니다. 실제 LLM 인증 여부는 외부 서비스 호출에서 별도로 확인해야 합니다.

# 10. 두 서비스가 healthy인데 연결이 실패할때 확인해야 할 것들

FastAPI의 `/info`와 Elasticsearch의 자체 검사에는 `api`에서 `elasticsearch`로 가는 요청이 들어 있지 않습니다. 이 구간에 장애가 생기면 **요청을 보내는 컨테이너에서, 앱이 실제로 읽은 주소로** 확인합니다.

```bash
cd "$lab_root/stack"
docker compose exec -T api python - <<'PY'
import os
from urllib.request import urlopen

base_url = os.environ["ES_URL"].rstrip("/")
print("ES_URL =", base_url)
with urlopen(base_url + "/", timeout=3) as response:
    print("HTTP", response.status)
PY
docker compose logs --tail 30 api elasticsearch
```

이 예제의 `ES_URL`에는 인증 정보가 들어 있지 않습니다. `http://elasticsearch:9200`이 출력되면 같은 네트워크의 서비스 이름과 컨테이너 포트를 사용하고 있습니다. `http://localhost:9200`이 출력되면 FastAPI 자신에게 요청하고 있는 것입니다. 올바른 주소로는 직접 호출할 수 있는데 `/es-info`만 실패한다면 응답 처리와 API 로그로 조사 범위를 줄일 수 있습니다.

면접에서는 다음 변형으로 점검했습니다. Elasticsearch의 서비스 이름이 `search`이고 포트 매핑이 `127.0.0.1:19200:9200`이라면, **FastAPI 컨테이너에서는 `http://search:9200/`, Ubuntu VM에서는 `http://127.0.0.1:19200/`**입니다. Elasticsearch 컨테이너에서 `localhost:9200`에 요청해 얻은 응답은 자신의 HTTP 서버 상태를 보여 줍니다.

실습 스택을 내릴 때에는 해당 디렉터리에서 `docker compose down`을 사용합니다. 같은 프로젝트에서 `up`하면 저장해 둔 문서를 다시 읽을 수 있습니다.

# 11. 이미지 하나를 올렸다가 다시 받아 실행합니다

빌드 머신에서 테스트한 FastAPI를 새 VM에 배포할 때는 이미지 레지스트리가 두 머신 사이에서 이미지를 전달합니다. 실습에서는 한 대의 VM에 레지스트리 서버를 실행했습니다. `registry:3`은 Docker Hub의 `docker.io/library/registry:3`에서 받는 **레지스트리 서버용 이미지**입니다. 여기에 제가 만든 **실습용 이미지**를 별도로 올렸습니다. [Docker 공식 Registry 이미지](https://hub.docker.com/_/registry)

```bash
docker run -d --rm --name blog-registry \
  -p 127.0.0.1:15000:5000 registry:3

docker build -t blog-registry-build:local - <<'DOCKERFILE'
FROM busybox:1.37
CMD ["echo", "registry-lab v2"]
DOCKERFILE

lab_image=127.0.0.1:15000/registry-demo:lab-v2
docker tag blog-registry-build:local "$lab_image"
curl -sS -o /dev/null -w 'HTTP %{http_code}\n' \
  http://127.0.0.1:15000/v2/registry-demo/tags/list

docker push "$lab_image"
curl -fsS http://127.0.0.1:15000/v2/registry-demo/tags/list
```

새로 띄운 레지스트리를 처음 조회했을 때의 실제 결과는 `HTTP 404`였습니다. `docker tag`는 로컬 이미지에 이름을 추가합니다. `push` 뒤에는 다음과 같이 태그를 조회했습니다.

```json
{"name":"registry-demo","tags":["lab-v2"]}
```

가장 최근에 올린 이미지여도 무엇을 `latest`로 받을지는 게시자가 지정한 태그에 달려 있습니다. 이때 등록된 태그는 `lab-v2` 하나였습니다. 다음은 로컬 이름 두 개를 제거한 뒤 레지스트리에서 다시 받는 과정입니다. 레이어가 로컬에 남아 있으면 Docker는 그 레이어를 재사용할 수 있습니다.

```bash
docker image rm "$lab_image" blog-registry-build:local
docker pull "$lab_image"
docker run --rm --pull=never "$lab_image"
```

이 Dockerfile의 **예상 실행 출력**은 `registry-lab v2`입니다. 당시 기록에 남긴 문자열은 `registry-lab`이었고, 원래 정리 명령인 `docker stop registry-lab`도 같은 문자열을 출력할 수 있었습니다. 그래서 실행 문구는 예상값으로 기록했습니다. `push` 전후의 HTTP 상태와 태그 목록은 실제로 확인한 값입니다.

```bash
docker image rm "$lab_image"
docker stop blog-registry
```

`--rm`으로 만든 임시 레지스트리의 실습용 저장공간도 정리됩니다. 실제 프로젝트에서 개인용 Docker Hub 저장소를 사용하면 빌드 서버는 배포 태그를 `push`하고, 새 VM은 배포용 `compose.yaml`의 `image:`에 같은 검증본을 지정해 `docker compose pull api` 후 `docker compose up -d`로 실행할 수 있습니다. 파일 기반 Secret과 Elasticsearch 데이터는 배포 환경에서 준비합니다. 이 실습의 실제 업로드 대상은 VM 내부 레지스트리였습니다. [레지스트리와 리포지토리](https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-registry/) · [로컬 레지스트리 실습](https://distribution.github.io/distribution/about/deploying/)

---

# 12. 운영 기본기에서 남긴 세 가지 판단

**종료 신호와 로그를 함께 봅니다.** 앞선 수명주기 실습에서 `docker stop`을 실행하자 앱은 `shutdown requested`를 남기고 `Exited (0)`으로 종료됐습니다. Docker는 구성된 종료 신호를 주 프로세스에 보내며 기본 신호는 `SIGTERM`입니다. 유예 시간 안에 프로세스가 끝나지 않으면 강제로 종료합니다. API 이미지는 실행할 프로세스를 exec 형식 `CMD`로 지정했습니다. [docker stop](https://docs.docker.com/reference/cli/docker/container/stop/)

**재시작 정책은 프로세스의 종료를 기준으로 선택합니다.** `on-failure`는 비정상 종료 코드를 기준으로 하고, `unless-stopped`는 장기 실행 서비스에서 수동으로 중지한 상태를 존중할 때 고려할 수 있습니다. HTTP 500이나 `unhealthy`가 기록된 순간에도 주 프로세스는 계속 실행 중일 수 있습니다. 이 경우에는 로그와 실패한 요청을 먼저 봅니다. 재시작 정책은 이번 과정에서 개념으로 정리했습니다. [Docker 재시작 정책](https://docs.docker.com/engine/containers/start-containers-automatically/)

**빌드 전용 도구가 필요할 때 멀티 스테이지를 선택합니다.** C 확장 패키지를 소스에서 컴파일해야 한다면 `builder` 단계에 컴파일러를 설치하고, `runtime` 단계로 실행에 필요한 파일만 복사할 수 있습니다. 예를 들어 `COPY --from=builder /opt/venv /opt/venv`의 두 경로는 각각 builder와 runtime 파일시스템의 루트에서 시작합니다. 패키지가 실행 중 사용하는 시스템 공유 라이브러리는 runtime에도 준비해야 합니다. 이런 분리는 최종 이미지의 크기와 포함되는 도구를 줄입니다. 이 글의 FastAPI 이미지는 단일 스테이지로 빌드했고, 멀티 스테이지의 선택 기준과 경로 해석은 개념으로 학습했습니다. [Docker 멀티 스테이지 빌드](https://docs.docker.com/build/building/multi-stage/) · [이미지 빌드 권장 사항](https://docs.docker.com/build/building/best-practices/)

## 실습 중 다시 찾아본 옵션

| 명령 또는 옵션 | 언제 썼는지 |
| --- | --- |
| `--mount`, `readonly` | 데이터 저장 대상과 컨테이너 경로를 구분하고 원본 CSV를 읽기 전용으로 연결했습니다. |
| `docker compose ps -q 서비스` | 재생성 전후 같은 서비스의 컨테이너 ID를 비교했습니다. |
| `docker compose exec -T` | 실행 중인 서비스 안에서 명령을 실행했습니다. `-T`는 의사 터미널 할당을 끄므로 여러 줄의 Python을 표준 입력으로 전달할 때도 쓸 수 있습니다. |
| `up -d`, `up -d --build` | 실행 설정만 바꿀 때와 이미지 속 소스까지 다시 빌드할 때를 구분했습니다. |
| `up -d --wait` | 실행 중 또는 검사 통과 상태가 될 때까지 기다린 뒤 테스트했습니다. HTTP 요청이 실제로 어느 구간을 검사하는지는 별도로 확인했습니다. |
| `down`, `down -v` | 컨테이너 재생성 실습과 실험용 Volume까지 삭제하는 실습을 구분했습니다. |
| `logs --tail 40`, `stats --no-stream` | 최근 오류 문구와 관찰 시점의 메모리 사용량을 확인했습니다. |
| `run --rm --pull=never` | 방금 받은 로컬 이미지로 검증 컨테이너를 만들고, 종료 후 그 컨테이너를 정리했습니다. |

# 참조

- [Docker의 볼륨](https://docs.docker.com/engine/storage/volumes/) · [Bind Mount](https://docs.docker.com/engine/storage/bind-mounts/) · [브리지 네트워크](https://docs.docker.com/engine/network/drivers/bridge/)
- [Compose 서비스 설정](https://docs.docker.com/reference/compose-file/services/) · [환경변수 설정](https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/) · [Compose 네트워킹](https://docs.docker.com/compose/how-tos/networking/)
- [Compose 시작 순서](https://docs.docker.com/compose/how-tos/startup-order/) · [HEALTHCHECK](https://docs.docker.com/reference/dockerfile/#healthcheck) · [서비스별 Secret](https://docs.docker.com/compose/how-tos/use-secrets/)
- [Elasticsearch Docker 실행](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-docker-basic) · [클러스터 상태](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-cluster-health) · [JVM 설정](https://www.elastic.co/docs/reference/elasticsearch/jvm-settings)
- [Docker 재시작 정책](https://docs.docker.com/engine/containers/start-containers-automatically/) · [멀티 스테이지 빌드](https://docs.docker.com/build/building/multi-stage/) · [로컬 레지스트리에서 push와 pull 검증](https://distribution.github.io/distribution/about/deploying/)

문서 확인일은 2026년 11월 18일입니다.