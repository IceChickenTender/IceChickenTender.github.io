---
title: "[Docker] Docker 필수 명령어 정리 — 자주 쓰는 옵션과 실습 예제"
categories:
  - Docker
tags:
  - Docker
toc: true
toc_sticky: true
toc_label: "Docker 필수 명령어 정리 — 자주 쓰는 옵션과 실습 예제"
---

# 개요

본 포스트는 Docker에서 주로 사용하는 명령어들과 그 명령어에 있는 옵션들을 추후에 제가 참고하고자 정리하는 포스트입니다. 추가로 추후에 해당 포스트를 참고하였을 때 각 명령어와 옵션들을 어떻게 사용하는지도 대략적으로 확인할 수 있게 명령어와 그 명령어에서 자주 사용하는 옵션들의 실제 예제도 함께 추가하였습니다.

# 1. docker run

이미지로 **새 컨테이너를 만들고 주 프로세스를 시작**합니다. Docker 옵션은 이미지 이름 앞에 둡니다.

```bash
docker run -d --name rag-api-demo \
  -p 127.0.0.1:8080:8000 \
  -e APP_ENV=demo \
  rag-api:lab
```

| 옵션 사용 예 | 역할 |
|---|---|
| `-d` | 컨테이너를 시작한 뒤 VM의 셸로 돌아옵니다. 주 프로세스가 끝나면 컨테이너도 종료됩니다. |
| `--name rag-api-demo` | 컨테이너에 이름을 붙입니다. 이후 `docker logs rag-api-demo`처럼 ID 대신 이름을 쓸 수 있습니다. |
| `-p 127.0.0.1:8080:8000` | `호스트 IP:호스트 포트:컨테이너 포트` 순서입니다. VM에서 `http://127.0.0.1:8080/info`로 요청하면 컨테이너의 8000번 포트로 전달됩니다. |
| `-e APP_ENV=demo` | 생성할 때 환경변수를 전달합니다. `APP_ENV`의 이미지 기본값이 `staging`이었던 실습에서 `/info`가 `demo`로 바뀌었습니다. |
| `-v rag-data-demo:/data` | 볼륨을 컨테이너 경로에 연결합니다. `--mount`를 쓰면 마운트 종류와 경로를 명시할 수 있습니다. [마운트 실행 예제](#docker-volume) |
| `--network rag-lab-net` | 컨테이너를 만들면서 지정한 네트워크에 연결합니다. [같은 네트워크에서 요청하는 예제](#docker-network) |

자주 쓰는 조합이 두 가지 더 있습니다.

- `docker run --rm --env-file ./dev.env python:3.12-slim printenv LOG_LEVEL`은 VM의 `dev.env`에서 환경변수를 읽어 `LOG_LEVEL`을 출력합니다. `--rm`은 실행이 끝난 컨테이너를 자동으로 삭제합니다.
- `docker run --rm -it ubuntu:24.04 bash`는 Ubuntu 셸을 엽니다. `-i`는 표준 입력을 열어 두고 `-t`는 가상 터미널을 할당합니다. 여기서 `bash`는 **주 프로세스**이므로 `exit`하면 컨테이너도 종료됩니다.

**포트 실습에서는 두 주소의 역할을 확인했습니다.** `-p 127.0.0.1:8080:8000`에서 왼쪽의 `127.0.0.1`은 VM을 가리킵니다. 앱이 컨테이너의 `0.0.0.0:8000`에서 수신하면 VM에서도 HTTP 200을 받았습니다. 앱의 수신 주소만 `127.0.0.1:8000`으로 바꾸자 컨테이너 안에서만 HTTP 200을 받았습니다.

# 2. docker compose

`compose.yaml`에 정의한 서비스를 함께 관리합니다. `docker compose logs api`에서 `api`는 **Compose 서비스 이름**입니다.

| 하위 명령과 옵션 사용 예 | 목적과 동작 |
|---|---|
| `docker compose up -d` | 프로젝트를 백그라운드(`-d`)에서 시작합니다. 기존 컨테이너의 이미지나 생성 설정이 바뀌었으면 해당 컨테이너를 재생성합니다. |
| `docker compose up -d --build api` | 이미지에 `COPY`한 `main.py`나 의존성을 바꿨을 때 씁니다. `--build`는 `build:`가 설정된 이미지를 먼저 빌드합니다. |
| `docker compose up -d api` | `environment`에서 `APP_ENV`만 수정했다면 이 명령으로 새 값을 적용합니다. 이미지 재빌드는 필요하지 않습니다. |
| `docker compose pull api` | `image:`로 지정한 배포 이미지를 받습니다. 실행 중인 서비스에 적용하려면 이어서 `docker compose up -d api`를 사용합니다. |
| `docker compose ps -a` | 각 서비스의 상태를 확인합니다. `-a`는 종료된 컨테이너까지 표시합니다. |
| `docker compose logs --tail 30 -f api` | `api`의 마지막 30줄(`--tail 30`)을 보고 새 로그를 따라갑니다(`-f`). |
| `docker compose exec api sh` | 실행 중인 `api`에 대화형 셸을 엽니다. Compose의 `exec`는 기본적으로 터미널을 할당합니다. |
| `docker compose port server 22` | SSH 실습에서 `server`의 22번에 연결된 호스트 주소와 포트를 확인했습니다. `127.0.0.1:2222`는 VM 내부에서 접속할 주소였습니다. |
| `docker compose stop api` / `docker compose start api` | 기존 `api` 컨테이너를 멈추거나 같은 생성 설정으로 다시 시작합니다. |
| `docker compose down` | 프로젝트의 서비스 컨테이너와 Compose가 관리하는 네트워크를 제거하고 Named Volume은 보존합니다. |

Compose 자체의 옵션은 **하위 명령 앞에** 둡니다. `docker compose -f compose.lab.yaml ps`는 사용할 파일을, `docker compose -p compose-api-lab ps`는 조회할 프로젝트 이름을 지정합니다.

**`docker compose down -v`는 볼륨 데이터까지 정리할 때 사용합니다.** `-v`는 `compose.yaml`에 선언한 Named Volume과 컨테이너에 붙은 익명 볼륨도 제거합니다. 실습에서 `down → up` 후에는 `/data/result.txt`가 남았지만 `down -v → up` 후에는 새 볼륨이 비어 있었습니다. `external: true`인 볼륨과 Bind Mount의 호스트 디렉터리는 삭제 대상에서 제외됩니다.

# 3. docker build

Dockerfile로 이미지를 빌드합니다. 아래 명령의 **마지막 `.`은 빌드 컨텍스트로 사용할 현재 디렉터리**입니다. `COPY main.py .`의 원본도 이 디렉터리에서 찾습니다.

| 옵션 | 역할 | 사용 예 |
|---|---|---|
| `-t` | 결과 이미지에 이름과 태그를 붙입니다. | `docker build -t rag-api:lab .` |
| `-f` | 사용할 Dockerfile의 경로를 지정합니다. | `docker build -f docker/Dockerfile -t rag-api:lab .` |
| `--progress=plain` | 단계별 빌드 로그를 텍스트로 출력합니다. | `docker build --progress=plain -t rag-api:lab .` |
| `--build-arg` | Dockerfile에 선언한 `ARG`에 값을 전달합니다. | `docker build --build-arg APP_ENV=staging -t rag-api:staging .` |
| `--no-cache` | 이전 빌드 단계의 캐시를 재사용하지 않고 빌드합니다. | `docker build --no-cache -t rag-api:lab .` |

# 4. docker ps

컨테이너의 상태를 봅니다. **기본 출력은 실행 중인 컨테이너**입니다.

| 옵션 | 역할 | 사용 예 |
|---|---|---|
| `-a` | 종료된 컨테이너까지 표시합니다. | `docker ps -a` |
| `--filter` | 이름이나 상태 등으로 목록을 좁힙니다. | `docker ps --filter name=lifecycle-demo` |
| `-q` | 컨테이너 ID만 출력합니다. | `docker ps -a -q --filter name=hello-b` |

# 5. docker logs

컨테이너가 표준 출력과 표준 에러로 남긴 로그를 봅니다. 컨테이너가 종료된 뒤에도 삭제 전이라면 기본 로그 설정에서 그 기록을 확인할 수 있습니다.

```bash
docker logs --tail 10 lifecycle-demo
docker logs --tail 10 -f lifecycle-demo
```

`--tail 10`은 마지막 10줄을 표시합니다. 두 번째 명령의 `-f`는 기존 로그를 표시한 다음 새로 들어오는 줄을 계속 출력합니다. 실습에서 `Ctrl+C`로 로그 보기를 끝낸 뒤에도 `lifecycle-demo`의 상태는 `Up`이었습니다.

# 6. docker exec

**실행 중인 컨테이너 안에서 추가 프로세스**를 시작합니다. 셸을 열 때와 명령 하나만 실행할 때를 구분하면 편리합니다.

| 사용 예 | 실행 결과 |
|---|---|
| `docker exec -it lifecycle-demo sh` | `-i`로 키보드 입력을 받으며 `-t`로 터미널을 할당해 셸을 엽니다. 실습에서 `exit`하자 이 셸만 종료되고 원래 주 프로세스는 계속 실행됐습니다. |
| `docker exec rag-api-demo pwd` | 별도 터미널을 열지 않고 작업 디렉터리를 출력합니다. Dockerfile에 `WORKDIR /srv`를 지정한 실습에서는 `/srv`가 출력됐습니다. |

# 7. docker inspect

이미지나 컨테이너의 세부 정보를 조회합니다. `--format`은 필요한 필드만 출력합니다.

{% raw %}
```bash
docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' lifecycle-demo
docker inspect --format '{{json .Config.ExposedPorts}}' rag-api:lab
```
{% endraw %}

첫 줄은 컨테이너 상태와 종료 코드를 보여줍니다. 실습처럼 정상 종료했다면 `exited 0`이 나옵니다. 두 번째 줄은 이미지에 선언한 포트를 보여줍니다. `EXPOSE 8000` 실습의 출력은 `{"8000/tcp":{}}`였습니다. **실제 호스트 포트 매핑**은 `docker ps`의 `PORTS` 열에서 확인합니다.

# 8. docker stats

**`docker stats --no-stream`**은 컨테이너의 CPU·메모리 사용량을 한 번만 출력합니다. 옵션을 생략하면 계속 갱신합니다.

Elasticsearch 실습에서 `MEM USAGE / LIMIT`은 `1.427GiB / 2GiB`였습니다. 왼쪽은 당시 컨테이너가 사용한 메모리, 오른쪽은 컨테이너에 설정한 한도입니다. JVM 힙 사용량은 별도로 측정합니다.

# 9. docker stop

**`docker stop --timeout 10 lifecycle-demo`**는 주 프로세스에 종료 신호(기본 `SIGTERM`)를 보냅니다. `--timeout 10`은 강제 종료 전에 기다릴 최대 시간(초)입니다. 실습 프로그램은 신호를 받고 `shutdown requested`를 남겼고 컨테이너는 `Exited (0)`이 됐습니다.

# 10. docker start

**`docker start lifecycle-demo`**는 멈춘 컨테이너의 주 프로세스를 다시 시작합니다. 실습에서는 같은 컨테이너 ID에서 `application started`와 `tick=1`이 다시 출력됐습니다. 출력을 터미널에서 바로 보려면 `docker start -a hello-b`처럼 `-a`(attach)를 사용합니다.

`--rm` 없이 보존한 컨테이너는 생성 시점의 환경변수를 유지합니다. 환경변수 실습에서 `dev.env`를 고친 뒤 `stop → start`했을 때는 `LOG_LEVEL=INFO`였고, 새 컨테이너를 만들었을 때 `DEBUG`가 적용됐습니다.

# 10. docker rm

**`docker rm hello-a`**는 중지된 컨테이너와 그 쓰기 가능 계층을 삭제합니다. 실습에서 `hello-a`를 지운 뒤에도 같은 이미지로 만든 `hello-b`는 `docker ps -a`에 남았습니다. 별도로 연결한 Named Volume도 보존됩니다.

`docker rm -f disposable-demo`의 `-f`는 실행 중인 컨테이너를 강제 종료하고 삭제합니다. 애플리케이션이 종료 처리를 마쳐야 한다면 `docker stop` 후 `docker rm` 순서로 실행합니다.

# 11. docker volume

컨테이너 교체 후에도 남겨 둘 데이터를 위해 Docker가 관리하는 볼륨을 만들고 조회합니다.

| 사용 예 | 용도 |
|---|---|
| `docker volume ls` | 실제 볼륨 이름을 찾습니다. Compose 실습에서 확인한 이름은 `compose-api-lab_api-data`였습니다. |
| `docker volume create rag-data-demo` | `rag-data-demo`라는 Named Volume을 만듭니다. |
| `docker volume inspect rag-data-demo` | 해당 볼륨의 드라이버와 마운트 위치를 조회합니다. |

다음은 Named Volume을 `/data`에 연결하는 예입니다. `docker run`의 `-v`에 `볼륨 이름:컨테이너 경로`를 줍니다.

```bash
docker run --rm -v rag-data-demo:/data python:3.12-slim ls /data
```

VM에 이미 있는 CSV 디렉터리를 연결할 때는 다음처럼 Bind Mount를 지정합니다. `src`는 VM의 원본 경로, `dst`는 컨테이너 경로, `readonly`는 읽기 전용입니다.

```bash
docker run --rm --mount type=bind,src=/srv/financial-data,dst=/data,readonly \
  python:3.12-slim ls /data
```

Elasticsearch 실습에서는 새 컨테이너에 기존 데이터 볼륨을 연결했습니다. 컨테이너 ID가 바뀌었는데도 문서를 다시 저장하지 않고 `found: true`와 기존 `message`를 확인했습니다.

# 12. docker network

컨테이너가 참여할 네트워크를 관리합니다. 사용자 정의 브리지 네트워크에 함께 연결된 컨테이너들은 서로를 이름으로 찾을 수 있습니다.

| 사용 예 | 용도 |
|---|---|
| `docker network ls` | 호스트의 네트워크 목록을 봅니다. |
| `docker network create rag-lab-net` | 단독 컨테이너들이 쓸 브리지 네트워크를 만듭니다. |
| `docker network connect rag-lab-net rag-api-demo` | 이미 실행 중인 FastAPI 컨테이너를 이 네트워크에 연결합니다. |
| `docker network inspect rag-lab-net` | 어떤 컨테이너가 연결됐는지 확인합니다. |

`--network`는 `docker run` 시점에 참여할 네트워크를 선택합니다. 위 네트워크에 연결한 FastAPI로 요청할 때는 **컨테이너 이름과 컨테이너 포트**인 `rag-api-demo:8000`을 사용합니다.

```bash
docker run --rm --network rag-lab-net python:3.12-slim \
  python -c "from urllib.request import urlopen; print(urlopen('http://rag-api-demo:8000/info', timeout=5).status)"
```

Compose 실습에서는 같은 원리로 API가 `http://elasticsearch:9200`에 연결됐고, `/es-info`에서 `connected: true`와 HTTP 200을 확인했습니다.

# 13. docker pull

**`docker pull python:3.12-slim`**은 Docker Hub에서 `python` 이미지의 `3.12-slim` 태그를 받습니다. 태그를 생략하면 기본값은 `latest`입니다. 어느 이미지에 이 태그를 붙일지는 게시자가 정합니다.

실습에서 아래 명령을 실행했을 때는 VM에 `registry:3`이 없었으므로 Docker가 `docker.io/library/registry:3`을 먼저 받았습니다. 이 이미지는 다음 `tag`·`push` 예제에서 사용할 로컬 레지스트리 서버를 실행합니다.

```bash
docker run -d --rm --name registry-lab -p 127.0.0.1:15000:5000 registry:3
```

# 14. docker images

**`docker images`**는 이 호스트에 저장된 이미지를 보여줍니다. `docker images hello-world`는 저장소 이름으로 목록을 좁히며, `docker images -q hello-world`는 이미지 ID만 출력합니다. `docker image ls`와 같은 명령입니다.

`hello-world` 실습에서는 `docker ps`에 실행 중인 컨테이너가 하나도 없었을 때도 `docker images`에 `hello-world:latest`가 남아 있었습니다.

## docker tag

**`docker tag 원본이미지 새이름`**은 기존 이미지에 이름을 하나 더 붙입니다. 아래에서는 FastAPI 이미지에 `레지스트리 주소/저장소:태그`를 붙입니다. 두 이름은 같은 로컬 이미지 ID를 가리킵니다.

```bash
docker tag rag-api:lab 127.0.0.1:15000/rag-api:lab-v1
```

# 15. docker push

**`docker push 127.0.0.1:15000/rag-api:lab-v1`**은 위에서 이름을 붙인 FastAPI 이미지를 VM의 로컬 레지스트리에 업로드합니다.

레지스트리 실습에 사용한 저장소는 `registry-demo`였습니다. `push` 후 태그 목록에 `lab-v2`가 나타났고, `docker pull 127.0.0.1:15000/registry-demo:lab-v2`로 다시 받은 이미지를 실행하자 `registry-lab`이 출력됐습니다.

# 16. docker rmi

**`docker rmi rag-api:staging`**은 로컬에서 이미지 태그를 제거합니다. 마지막 태그이고 해당 이미지를 참조하는 컨테이너가 없으면 이미지도 삭제됩니다. 다른 태그가 같은 이미지 ID를 가리키면 그 이름으로 계속 사용할 수 있습니다. 레지스트리에 올린 이미지는 그대로 남습니다. `docker image rm`도 같은 명령입니다.

삭제할 때는 인수의 종류를 확인합니다. `docker rm hello-a`는 **컨테이너 이름**을 받고, `docker rmi rag-api:staging`은 **이미지 이름과 태그**를 받습니다.

# 참조

설치된 Docker에서 다른 옵션을 바로 확인하려면 해당 명령 뒤에 `--help`를 붙입니다. 예를 들어 `docker compose up --help`는 `up`에서 쓸 수 있는 옵션을 보여줍니다.

- [Docker CLI 명령어 색인](https://docs.docker.com/reference/cli/docker/) · [docker run](https://docs.docker.com/reference/cli/docker/container/run/) · [docker build](https://docs.docker.com/reference/cli/docker/buildx/build/)
- [docker compose](https://docs.docker.com/reference/cli/docker/compose/) · [docker compose up](https://docs.docker.com/reference/cli/docker/compose/up/) · [docker compose down](https://docs.docker.com/reference/cli/docker/compose/down/)
- [docker ps](https://docs.docker.com/reference/cli/docker/container/ls/) · [docker stop](https://docs.docker.com/reference/cli/docker/container/stop/) · [docker start](https://docs.docker.com/reference/cli/docker/container/start/) · [docker rm](https://docs.docker.com/reference/cli/docker/container/rm/)
- [docker logs](https://docs.docker.com/reference/cli/docker/container/logs/) · [docker exec](https://docs.docker.com/reference/cli/docker/container/exec/) · [docker inspect](https://docs.docker.com/reference/cli/docker/inspect/) · [docker stats](https://docs.docker.com/reference/cli/docker/container/stats/)
- [포트 게시](https://docs.docker.com/engine/network/port-publishing/) · [Compose 네트워크](https://docs.docker.com/compose/how-tos/networking/) · [볼륨](https://docs.docker.com/engine/storage/volumes/) · [바인드 마운트](https://docs.docker.com/engine/storage/bind-mounts/)
- [docker pull](https://docs.docker.com/reference/cli/docker/image/pull/) · [docker tag](https://docs.docker.com/reference/cli/docker/image/tag/) · [docker push](https://docs.docker.com/reference/cli/docker/image/push/)