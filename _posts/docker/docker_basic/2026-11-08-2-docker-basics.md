---
title: "[Docker] 2. Docker 기본 원리와 FastAPI 이미지 만들기 — 컨테이너부터 빌드 캐시까지"
categories:
  - Docker
tags:
  - Docker
toc: true
toc_sticky: true
toc_label: "Docker 기본 원리와 FastAPI 이미지 만들기 — 컨테이너부터 빌드 캐시까지"
---

# 1. 이 글의 실습을 다시 실행하는 방법

이 글은 개념 설명과 재현 절차를 함께 담습니다. 원래 실습에서 확인한 모든 주제를 포함하되, 재실행 시 기존 학습 자원과 충돌하지 않도록 **컨테이너 이름에 `blog-`, 이미지 이름에 `blog-`를 붙이고 작업 위치를 `~/docker-blog-labs`로 통일**했습니다. 프로그램은 같은 동작을 재현하도록 정리했습니다. 아래 코드 블록이 과거 터미널 기록을 그대로 복사한 것은 아닙니다.

- **실제 관찰**은 학습 당시 확인한 결과입니다.
- **예상 출력**은 아래 재현 절차를 실행할 때 확인할 핵심 내용입니다. 컨테이너 ID, 실행 시간, 패키지 버전, 빌드 단계 번호는 달라질 수 있습니다.
- 각 단계가 성공한 뒤 다음 블록을 실행합니다. 오류가 난 상태로 계속 진행하면 다른 원인이 섞입니다.
- HTTP 서버 시작 직후 첫 요청이 실패하면 로그를 보고 초기화가 끝난 뒤 같은 요청을 다시 실행합니다. 고정된 시간만 기다리는 것보다 서버 시작 여부를 확인하는 것이 목적에 맞습니다.
- 본문의 옵션 설명은 **이 글에서 사용하는 옵션과 학습 중 비교한 관련 옵션**을 대상으로 합니다. Docker 전체 옵션 목록을 암기하는 과정은 아닙니다.

준비된 Ubuntu VM의 셸에서 다음을 확인합니다.

```bash
docker version
docker compose version
docker ps -a --filter name=blog-
```

`docker version`에 Client와 Server가 모두 표시되어야 합니다. Compose는 설치 확인만 하며 이 글의 실습에서는 사용하지 않습니다. 마지막 명령은 이 글의 재현용 컨테이너가 이미 있는지 확인합니다. 중지된 컨테이너도 같은 이름을 차지하므로, 재실행할 때는 각 실습 끝의 정리 명령으로 해당 실습 자원만 정리합니다.

```bash
mkdir -p ~/docker-blog-labs
```

`mkdir -p`는 부모 디렉터리까지 생성하며 이미 있는 디렉터리 때문에 실패하지 않습니다. `~`는 현재 Ubuntu 계정의 홈입니다. 이후 `cat > 파일 <<'EOF'` 블록은 파일 전체를 작성하므로 같은 이름의 파일이 있으면 덮어씁니다. 끝의 `EOF`까지 한 블록으로 실행해야 하며, 인용한 `'EOF'`는 내용의 `$변수` 등이 호스트 셸에서 미리 치환되는 것을 막습니다.

---

# 2. Docker는 무엇을 해결해 주는지?

애플리케이션은 소스 코드만으로 실행되지 않습니다. Python 버전, 라이브러리, 시스템 파일과 설정이 함께 필요합니다. 서버마다 이를 수동으로 설치하면 개발 환경과 배포 환경의 차이를 추적하기 어려워집니다.

Docker는 애플리케이션과 실행에 필요한 사용자 공간 파일을 이미지로 패키징하고, 이를 컨테이너로 실행하는 도구와 플랫폼입니다. Dockerfile에 실행 환경의 구성 과정을 기록하면 다른 환경에서도 같은 이미지를 사용하거나 같은 절차로 빌드할 수 있습니다.

다만 이미지 하나가 모든 차이를 없애지는 않습니다. CPU 아키텍처, 호스트 커널, 실행 시 전달하는 설정, 외부 서비스 상태도 동작에 영향을 줍니다. 또한 Dockerfile이 같아도 버전이 고정되지 않은 의존성을 새로 내려받으면 빌드 결과가 달라질 수 있습니다.

## 주요 용어의 관계

| 용어 | 역할 |
| --- | --- |
| Dockerfile | 이미지를 어떻게 만들지 기록한 빌드 지침입니다. |
| Image | 파일시스템 레이어와 기본 실행 명령 등의 설정을 담은 실행 템플릿입니다. |
| Container | 이미지와 실행 설정을 바탕으로 생성한 격리된 실행 환경입니다. 중지된 상태로도 존재합니다. |
| Docker CLI | `docker build`, `docker run` 등 사용자가 입력하는 클라이언트 명령입니다. |
| Docker Engine | 데몬·API·CLI 등을 포함하는 컨테이너 실행 기반입니다. 데몬이 이미지와 컨테이너 등의 객체를 관리합니다. |
| Registry | 이미지를 저장하고 배포하는 서비스입니다. |
| Docker Hub | 이미지 레지스트리 서비스 중 하나입니다. |

소스 코드와 의존성 파일을 Dockerfile의 지침에 따라 **build**하면 이미지가 만들어집니다. 그 이미지를 지정해 **run**하면 새 컨테이너가 생성되고 실행됩니다. 하나의 이미지로 여러 컨테이너를 만들 수 있으며, 각 컨테이너에는 다른 환경 변수나 포트 설정을 전달할 수 있습니다.

`python:3.12-slim`에서 `python`은 이미지 저장소 이름이고 `3.12-slim`은 태그입니다. 태그는 사람이 구분하기 위한 이름이며, 시간이 지나면서 다른 이미지 내용을 가리킬 수 있습니다. 태그를 생략했을 때 쓰이는 `latest`도 “항상 최신 버전을 자동 확인한다”는 뜻은 아닙니다.

이번에는 Docker Hub에서 이미지를 가져오는 동작을 확인했습니다. 직접 만든 이미지의 push/pull 실습은 별도로 진행할 예정입니다. 배포 시 레지스트리는 빌드한 이미지를 서버가 내려받을 수 있도록 전달하는 역할을 합니다.

---

# 3. 컨테이너와 VM: 무엇을 공유하는지?

## 커널과 사용자 공간

커널은 CPU 실행 시간, 메모리, 파일과 네트워크 등의 자원을 관리하는 운영체제의 핵심입니다. Python이나 Uvicorn 같은 애플리케이션은 시스템 호출을 통해 커널의 기능을 사용합니다.

일반적인 Linux VM은 가상 하드웨어 위에서 별도의 게스트 커널을 실행합니다. 반면 Linux 컨테이너는 자신만의 게스트 커널을 부팅하지 않고, 컨테이너가 실행되는 Linux 호스트의 커널을 공유합니다.

| 비교 | 일반적인 Linux VM | Linux 컨테이너 |
| --- | --- | --- |
| 실행 기반 | 가상 하드웨어와 게스트 OS | 호스트 커널 위의 격리된 프로세스 |
| 커널 | VM별 게스트 커널 | Linux 호스트 커널 공유 |
| 파일 환경 | 게스트 OS의 파일 환경 | 이미지와 컨테이너별 파일 환경 |
| 시작 과정 | 일반적으로 OS 부팅 포함 | 일반적으로 애플리케이션 프로세스 시작 |

컨테이너가 일반적인 VM보다 가볍고 빠르게 시작할 수 있는 주요 이유는 별도 커널과 OS 부팅 과정이 필요하지 않기 때문입니다. 실제 시작 시간은 애플리케이션 초기화 시간에도 영향을 받습니다.

“컨테이너에는 OS가 없다”는 표현은 주의해야 합니다. Ubuntu·Debian 기반의 사용자 공간 라이브러리나 명령은 이미지에 들어갈 수 있습니다. 없는 것은 컨테이너마다 별도로 부팅하는 게스트 커널입니다.

이번 실습에서 컨테이너가 공유한 커널은 SSH 클라이언트를 실행한 Windows나 macOS의 커널이 아니라, **iwinv Ubuntu VM의 커널**입니다. 이 VM은 클라우드 관점에서는 게스트지만, 그 안의 Docker 관점에서는 호스트입니다.

Linux의 namespace는 프로세스가 보는 PID·네트워크 등의 범위를 분리하는 데, cgroups는 프로세스 집단의 자원 사용량을 관리·제한하는 데 관련됩니다. 컨테이너를 만들었다고 CPU와 메모리가 자동으로 일정량 예약되는 것은 아닙니다. 이번 학습에서는 이 역할 구분까지만 이해했습니다.

## 컨테이너는 프로세스 하나만 실행할 수 있는지?

그렇지는 않습니다. 하나의 컨테이너에 여러 프로세스가 존재할 수 있고, 서버 프로그램이 여러 worker를 만들 수도 있습니다. `docker exec`로 추가 셸을 실행하는 것도 가능합니다.

설계상 중요한 기준은 하나의 컨테이너가 하나의 서비스 책임을 맡도록 구성하는 것입니다. FastAPI와 Elasticsearch를 분리하면 각각의 빌드·재시작·로그·자원 설정을 독립적으로 관리하기 쉽습니다. 이 컨테이너들은 하나의 Ubuntu VM 안에서 함께 실행할 수 있습니다.

FastAPI 코드를 개발하고 배포하기 위해 컨테이너 안에 SSH 서버와 완전한 서버 관리 환경을 만들 필요는 없습니다. 소스를 수정한 뒤 새 이미지를 빌드하고, 새 이미지로 컨테이너를 교체하는 방식으로 배포할 수 있습니다.

---

# 4. 컨테이너 생명주기와 주 프로세스

`run`은 이미지로 새 컨테이너를 생성하고 실행합니다. `stop`은 실행을 중지하고, `start`는 기존 중지된 컨테이너를 다시 실행합니다. `rm`은 컨테이너 자체를 삭제합니다. 이미지의 존재와 컨테이너의 실행 상태는 서로 다릅니다.

## 실습 1. hellow-world의 이미지와 종료된 컨테이너

**목적:** 이미지가 있어도 실행 중인 컨테이너가 없을 수 있으며, 프로그램의 정상 종료도 컨테이너 종료로 이어진다는 것을 확인합니다.

```bash
docker run --name blog-hello hello-world
docker images hello-world
docker ps --filter name=blog-hello
docker ps -a --filter name=blog-hello
```

처음 이미지가 없다면 Docker Hub에서 가져온 뒤 실행합니다. 별도로 이미지를 준비하는 명령은 `docker pull hello-world`입니다. 이미 로컬에 있으면 위 run에서 다운로드 문구가 나오지 않을 수 있습니다.

| 명령·옵션 | 의미 |
| --- | --- |
| `run --name blog-hello` | 새 컨테이너에 직접 이름을 지정합니다. |
| `images hello-world` | 해당 이미지 저장소의 로컬 이미지 목록을 봅니다. |
| `ps` | 실행 중인 컨테이너 목록을 봅니다. |
| `ps -a` | 중지된 것을 포함해 봅니다. `-a`는 `--all`입니다. |
| `--filter name=blog-hello` | 이름 조건에 맞는 컨테이너로 목록을 좁힙니다. 이름 일부도 매칭될 수 있습니다. |

**예상 출력과 실제 관찰:** 안내 문구 `Hello from Docker!`가 출력되고, images에는 이미지가 남습니다. ps에는 해당 컨테이너가 없지만 ps -a에는 `Exited (0)`으로 나옵니다. `/hello` 프로그램이 출력 후 정상 종료했기 때문입니다. 종료 코드 0은 이 프로그램의 정상 종료를 의미하며, 종료 자체가 장애라는 뜻은 아닙니다.

확인 후 이 컨테이너만 삭제합니다.

```bash
docker rm blog-hello
```

이미지는 삭제하지 않습니다. 다음 실습에서 재사용합니다.

## 실습 2. 같은 이미지로 두 컨테이너를 만들고 하나만 삭제하기

**목적:** 이미지와 컨테이너가 일대일 관계가 아니며, 한 컨테이너 삭제가 다른 컨테이너를 삭제하지 않는다는 것을 확인합니다.

```bash
docker run --name blog-hello-a hello-world
docker run --name blog-hello-b hello-world
docker ps -a --filter name=blog-hello-
```

두 컨테이너는 같은 이미지를 사용하지만 ID가 다릅니다. 모두 프로그램이 끝나 `Exited (0)` 상태가 됩니다.

```bash
docker rm blog-hello-a
docker ps -a --filter name=blog-hello-
docker images hello-world
```

**실제 관찰:** 원래 실습의 `hello-a`만 삭제했을 때 `hello-b`와 이미지는 남았습니다. 재현 절차에서도 같은 결과를 확인합니다.

```bash
docker rm blog-hello-b
```

## 실습 3. 주 프로세스, 로그 관찰, 추가 셸, stop/start

**목적:** 터미널이 돌아오는 것, 로그 관찰이 끝나는 것, 추가 셸이 종료되는 것, 주 프로그램이 종료되는 것을 구분합니다. 같은 컨테이너를 다시 시작할 때 ID와 프로그램 메모리 상태가 어떻게 달라지는지도 확인합니다.

다음은 주기적으로 tick을 출력하고 SIGTERM을 처리하는 Python 프로그램 전체입니다. 별도 파일 없이 Python의 `-c` 인수로 전달합니다.

```bash
docker run -d --name blog-lifecycle python:3.12-slim \
  python -u -c '
import signal
import sys
import time

def shutdown(signum, frame):
    print("shutdown requested", flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, shutdown)
print("application started", flush=True)
tick = 0
while True:
    tick += 1
    print(f"tick={tick}", flush=True)
    time.sleep(2)
'
```

| 옵션·코드 | 역할 |
| --- | --- |
| Docker의 `-d` | CLI가 출력에 계속 붙어 기다리지 않는 detached 모드입니다. 주 프로그램의 수명을 늘리는 옵션이 아닙니다. |
| Python의 `-u` | 출력 버퍼링 때문에 로그 표시가 늦어지는 것을 줄입니다. |
| Python의 `-c` | 뒤의 문자열을 Python 코드로 실행합니다. |
| `signal.signal(...)` | SIGTERM을 받으면 종료 문구를 출력하고 코드 0으로 끝나도록 합니다. |
| `time.sleep(2)` | tick 사이를 2초 간격으로 만듭니다. |

```bash
docker ps --filter name=blog-lifecycle
docker logs -f blog-lifecycle
```

tick이 몇 번 출력되면 **Ctrl+C**를 누릅니다. 이어서 다음을 실행합니다.

```bash
docker ps --filter name=blog-lifecycle
docker exec -it blog-lifecycle sh
```

이제 추가로 실행한 컨테이너 안의 셸입니다. 아래 두 명령만 입력합니다.

```sh
pwd
exit
```

`exit` 후 Ubuntu VM의 원래 셸로 돌아와 확인합니다.

```bash
docker ps --filter name=blog-lifecycle
docker inspect --format '{{.Id}}' blog-lifecycle
```

`-i`는 표준 입력을 열어 두고 `-t`는 가상 터미널을 할당합니다. `-it`는 두 옵션을 합친 표현으로 대화형 셸에 사용합니다. `exec`는 실행 중인 컨테이너에 추가 프로세스를 만들며, 그 셸의 exit가 주 Python 프로그램을 종료하지는 않습니다. inspect의 `--format`은 상세 JSON 중 필요한 값을 템플릿으로 출력하며, 여기서는 전체 컨테이너 ID를 기록합니다.

다음으로 컨테이너를 중지합니다.

```bash
docker stop blog-lifecycle
docker ps --filter name=blog-lifecycle
docker ps -a --filter name=blog-lifecycle
docker logs --tail 10 blog-lifecycle
```

`stop`은 기본적으로 주 프로세스에 SIGTERM을 보낸 후 종료를 기다립니다. 제한 시간 안에 끝나지 않으면 SIGKILL을 보냅니다. 최초 신호와 대기 시간은 설정으로 바꿀 수 있습니다. 이 프로그램은 SIGTERM을 처리하므로 마지막에 `shutdown requested`를 남깁니다.

```bash
docker start blog-lifecycle
docker inspect --format '{{.Id}}' blog-lifecycle
docker logs --tail 10 blog-lifecycle
```

실행 직후 로그가 아직 추가되지 않았다면 로그 확인을 다시 실행합니다. start는 저장된 메모리 상태를 이어 가는 기능이 아니므로 새 실행에 `application started`, `tick=1`이 나타납니다. 기존 실행 로그도 남아 있으므로 새로운 시작 문구 이후를 봅니다.

| 관찰 지점 | 실제 학습에서 확인한 결과 |
| --- | --- |
| logs의 Ctrl+C 및 exec 셸의 exit 뒤 | 컨테이너는 계속 Up |
| stop 뒤 | Exited (0), 마지막 로그 shutdown requested |
| start 뒤 | 컨테이너 ID 유지, 프로그램 tick은 1부터 재시작 |

`docker logs -f`에서 Ctrl+C는 로그 관찰 명령을 끝내며 셸 자체를 종료하는 것이 아닙니다. `docker exec ... sh`의 exit는 추가 셸만 끝냅니다. 컨테이너 주 프로세스가 셸인 경우에 그 주 셸을 종료하는 상황과 구분해야 합니다.

조사를 마친 뒤 다음처럼 정리합니다.

```bash
docker stop blog-lifecycle
docker rm blog-lifecycle
```

종료된 컨테이너를 조사할 때는 삭제하기 전에 상태와 logs를 확인합니다. exec는 주 프로세스가 실행 중이어야 합니다. logs는 수집된 표준 출력·표준 오류 등을 보여 주며, 컨테이너 내부의 임의 로그 파일을 모두 찾아 주지는 않습니다.

---

# 5. localhost, 수신 주소, 포트 매핑

## localhost는 어디에서 요청하느냐에 따라 달라집니다

이번처럼 기본적인 분리된 컨테이너 네트워크를 사용하는 경우, 다음 세 곳의 `127.0.0.1`은 서로 다릅니다.

| 요청을 보내는 곳 | `127.0.0.1`이 가리키는 곳 |
| --- | --- |
| 로컬 PC의 브라우저 | 로컬 PC |
| SSH 접속 후 Ubuntu 셸에서 실행한 `curl` | Ubuntu VM |
| 컨테이너 안에서 실행한 프로그램 | 해당 컨테이너의 네트워크 환경 |

일반 SSH 접속만 했다고 로컬 브라우저의 localhost가 원격 VM으로 바뀌지는 않습니다. 서비스 간 연결은 후속 Network 단원에서 다룹니다.

## 포트 매핑의 세 값

```bash
-p 127.0.0.1:8080:8000
```

| 값 | 의미 |
| --- | --- |
| `127.0.0.1` | Docker 호스트에서 포트를 공개할 주소 |
| `8080` | 호스트 포트 |
| `8000` | 연결할 컨테이너 포트 |

Ubuntu 셸에서 `http://127.0.0.1:8080`으로 요청하면 컨테이너의 8000번 포트로 연결됩니다. 컨테이너 안의 Uvicorn은 일반적으로 `0.0.0.0:8000`에서 수신하도록 설정합니다. 여기서 `0.0.0.0`은 컨테이너의 모든 IPv4 인터페이스에서 수신한다는 뜻이며, 요청을 보낼 특정 서버 주소를 뜻하지 않습니다.

호스트 IP를 생략한 `-p 8080:8000`은 기본적으로 호스트의 모든 주소에 포트를 공개할 수 있습니다. 이번 실습에서는 VM 내부에서 확인할 수 있도록 호스트의 loopback 주소를 명시했습니다.

## 컨테이너 안에서는 되는데 호스트에서 실패한 이유

Python HTTP 서버의 수신 주소만 바꾸어 비교했습니다.

| 컨테이너의 서버 수신 주소 | 컨테이너 내부 `127.0.0.1:8000` | VM의 매핑 주소 `127.0.0.1:8080` |
| --- | --- | --- |
| `0.0.0.0:8000` | HTTP 200 | HTTP 200 |
| `127.0.0.1:8000` | HTTP 200 | 연결 실패, curl 출력 HTTP 000 |

두 번째 컨테이너도 `Up`이었고 포트 매핑은 표시되었습니다. 하지만 서버가 컨테이너의 loopback에만 바인딩되어 있어, 포트 매핑을 거쳐 컨테이너의 네트워크 인터페이스로 들어오는 연결을 받지 못했습니다.

이는 “localhost가 아닌 클라이언트를 애플리케이션이 거부한다”는 접근 제어와 다릅니다. 서버가 어느 로컬 인터페이스에서 연결을 받도록 소켓을 열었는지의 문제입니다. 또한 curl의 `000`은 서버가 반환한 HTTP 상태 코드가 아니라 HTTP 응답을 받지 못했다는 표시입니다.

## 여러 컨테이너가 같은 포트를 사용해도 되는지?

각자 분리된 네트워크 환경이라면 모두 컨테이너 포트 8000을 사용할 수 있습니다. 호스트에는 서로 다른 포트를 연결하면 됩니다.

| 호스트 주소 | 연결 대상 |
| --- | --- |
| `127.0.0.1:9001` | 컨테이너 A의 8000번 포트 |
| `127.0.0.1:9002` | 컨테이너 B의 8000번 포트 |

이 경우 서버 주소는 같고 호스트 포트가 다릅니다. 충돌은 일반적으로 호스트의 IP·포트·프로토콜 조합을 중복해서 바인딩할 때 발생합니다. 여러 웹 서비스를 80/443으로 제공하는 리버스 프록시 구성은 실제 공개 배포 단계에서 별도로 다루겠습니다.

## 실습 4. 수신 주소만 바꾸어 포트 매핑 비교하기

**목적:** 프로세스가 실행 중이고 포트 매핑이 있어도, 서버가 올바른 인터페이스에서 수신하지 않으면 요청을 받을 수 없음을 확인합니다. FastAPI보다 단순한 Python HTTP 서버로 네트워크 조건만 비교합니다.

기존 실습과 충돌하지 않도록 호스트 포트는 18080을 사용합니다. 먼저 모든 IPv4 인터페이스에서 수신합니다.

```bash
docker run -d --name blog-port-all \
  -p 127.0.0.1:18080:8000 \
  python:3.12-slim \
  python -u -m http.server 8000 --bind 0.0.0.0
docker logs blog-port-all
```

Python의 `-m`은 모듈을 실행하고, `http.server`의 `--bind`는 서버 수신 주소를 지정합니다. `--bind`는 Docker 옵션이 아닙니다. `Serving HTTP` 로그를 확인한 뒤 두 위치에서 요청합니다.

```bash
docker exec blog-port-all python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8000', timeout=3).status)"
curl -sS --max-time 3 -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:18080/
```

첫 요청은 컨테이너 내부의 loopback을 사용하며 예상 출력은 `200`입니다. 두 번째는 VM의 공개 포트를 통해 들어가며 예상 출력은 `HTTP 200`입니다.

| curl 옵션 | 의미 |
| --- | --- |
| `-sS` | 진행 표시를 숨기는 `-s`와 오류 메시지는 표시하는 `-S`의 조합 |
| `--max-time 3` | 전체 요청 시간을 최대 3초로 제한 |
| `-o /dev/null` | 응답 본문은 버림 |
| `-w 'HTTP %{http_code}\n'` | 요청 후 HTTP 상태 코드를 지정 형식으로 출력 |

동일 호스트 포트를 두 번째 컨테이너에 사용할 수 있도록 첫 컨테이너를 정리합니다.

```bash
docker stop blog-port-all
docker rm blog-port-all
```

이제 컨테이너의 loopback에서만 수신합니다.

```bash
docker run -d --name blog-port-loopback \
  -p 127.0.0.1:18080:8000 \
  python:3.12-slim \
  python -u -m http.server 8000 --bind 127.0.0.1
docker logs blog-port-loopback
```

```bash
docker exec blog-port-loopback python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8000', timeout=3).status)"
curl -sS --max-time 3 -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:18080/
docker ps --filter name=blog-port-loopback
```

**예상 결과:** 내부 요청은 200, VM 요청은 실패하고 HTTP 000이 출력됩니다. 실패 시 curl 오류 문구는 환경에 따라 다릅니다. ps에는 Up과 `127.0.0.1:18080->8000/tcp`가 나타납니다. 원래 실습에서는 호스트 8080으로 같은 차이를 확인했습니다. 000은 실제 서버의 응답 코드가 아닙니다.

```bash
docker stop blog-port-loopback
docker rm blog-port-loopback
```

두 경우 모두 실패한다면 먼저 logs로 서버 시작 여부를 확인합니다. 컨테이너 내부는 성공하고 매핑만 실패하면 수신 주소와 포트 매핑을 비교합니다. 이 단계에서는 클라우드 방화벽의 웹 포트를 열 필요가 없습니다. 요청을 VM 안에서 보내기 때문입니다.

---

# 6. FastAPI 이미지를 직접 만들기

Dockerfile은 이미지 빌드 지침입니다. `RUN`은 빌드 중 명령을 실행하고, `CMD`는 나중에 컨테이너를 시작할 때 사용할 기본 명령을 지정합니다. 빌드 성공만으로 API 서버가 계속 실행 중이 되는 것은 아닙니다.

## 실습 5. 전체 파일 작성부터 /info 요청까지

**목적:** 소스·의존성·Dockerfile이 어떻게 연결되어 실행 가능한 이미지를 만드는지 확인합니다. 이 이미지는 뒤의 ENTRYPOINT와 ARG·ENV 실습에서도 사용합니다.

```bash
mkdir -p ~/docker-blog-labs/fastapi-basic
cd ~/docker-blog-labs/fastapi-basic
```

```bash
cat > main.py <<'EOF'
import os
from fastapi import FastAPI

app = FastAPI()

@app.get("/info")
def info():
    return {
        "service": "rag-api",
        "environment": os.getenv("APP_ENV", "local"),
    }
EOF
```

```bash
cat > requirements.txt <<'EOF'
fastapi
uvicorn
EOF
```

```bash
cat > Dockerfile <<'EOF'
FROM python:3.12-slim
WORKDIR /srv

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY main.py .

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
EOF
```

| 명령 | 이 예제에서의 역할 |
| --- | --- |
| `FROM` | Python 실행 환경을 포함하는 베이스 이미지 선택 |
| `WORKDIR` | 이미지 안에서 이후 작업의 기준 디렉터리를 `/srv`로 설정. 없으면 생성 |
| `COPY` | 빌드 컨텍스트의 파일을 이미지 안으로 복사 |
| `RUN` | 빌드 과정에서 패키지 설치 실행 |
| `CMD` | 컨테이너 시작 시 기본 명령 지정 |

`COPY main.py .`의 원본은 빌드 컨텍스트 루트 기준이고, 상대 목적지 `.`은 WORKDIR 기준입니다. 이 예제의 목적지는 `/srv/main.py`입니다. WORKDIR이 VM의 현재 셸 위치를 바꾸는 것은 아닙니다.

requirements는 학습 당시처럼 버전 미고정으로 작성했습니다. 재설치 시 라이브러리 버전이 달라질 수 있으며, 실제 프로젝트에서는 검증된 버전 고정 정책을 적용해야 합니다.

```bash
docker build -t blog-rag-api:dev .
docker run -d --name blog-rag-api \
  -p 127.0.0.1:18081:8000 \
  -e APP_ENV=demo \
  blog-rag-api:dev
docker logs blog-rag-api
```

`build -t`는 이미지 이름과 태그를 정합니다. 마지막 `.`은 빌드 컨텍스트입니다. `run -e`는 생성할 컨테이너의 환경 변수를 지정합니다. `main:app`은 main 모듈의 app 객체를 뜻하고, Uvicorn의 `--host`와 `--port`는 실제 서버 수신 주소와 포트입니다.

Uvicorn 시작 로그를 확인한 뒤 다음을 실행합니다.

```bash
docker exec blog-rag-api pwd
docker exec blog-rag-api ls -l /srv/main.py
curl -sS http://127.0.0.1:18081/info
```

**예상 출력:** pwd는 `/srv`, ls에는 `/srv/main.py`가 나타나며, 응답은 다음과 같습니다. curl의 응답에 줄바꿈이 없어 셸 프롬프트가 바로 붙을 수 있습니다.

```json
{"service":"rag-api","environment":"demo"}
```

학습 당시에도 같은 작업 디렉터리·파일 존재·응답을 확인했습니다. 실패한다면 `docker ps -a --filter name=blog-rag-api`와 `docker logs blog-rag-api`를 먼저 봅니다. ModuleNotFoundError는 의존성·파일 위치를, Connection refused는 시작 여부·수신 주소·포트를 확인할 단서입니다.

```bash
docker stop blog-rag-api
docker rm blog-rag-api
```

**이미지 `blog-rag-api:dev`와 작업 파일은 유지합니다.** 다음 두 이미지 실습의 기반입니다.

VM의 main.py를 바꿔도 기존 컨테이너 stop/start만으로 반영되지는 않습니다. COPY는 빌드 시 수행되었기 때문입니다. 새 이미지를 빌드하고 그 이미지로 새 컨테이너를 만들어야 합니다. 같은 태그를 다시 빌드해도 기존 컨테이너가 자동으로 새 이미지를 사용하지 않습니다. 소스를 bind mount하는 개발 방식은 별도로 다룹니다.

# 7. CMD, ENTRYPOINT, EXPOSE

## CMD와 ENTRYPOINT 조합

앞의 이미지에 ENTRYPOINT가 없다면, 이미지 이름 뒤에 실행 명령을 지정하여 기본 CMD를 대체할 수 있습니다.

```bash
docker run --rm blog-rag-api:dev python --version
```

실습에서는 Python 버전이 출력된 후 종료되었습니다. Uvicorn은 실행되지 않았습니다.

다음처럼 exec 형식의 ENTRYPOINT와 CMD를 조합할 수도 있습니다.

```dockerfile
ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["main:app", "--host", "0.0.0.0", "--port", "8000"]
```

| 실행 방법 | 실제 실행 명령 |
| --- | --- |
| `docker run IMAGE` | `python -m uvicorn main:app --host 0.0.0.0 --port 8000` |
| `docker run IMAGE --version` | `python -m uvicorn --version` |

이미지 이름 뒤의 인수는 기존 CMD 뒤에 더해지는 것이 아니라 CMD를 대체합니다. 그 인수가 ENTRYPOINT에 전달됩니다. ENTRYPOINT 자체를 바꾸려면 `--entrypoint`를 사용할 수 있습니다. 이 설명은 위와 같은 JSON 배열의 exec 형식을 기준으로 합니다. 셸 형식까지 같은 규칙으로 단순화하면 안 됩니다.

실제로 ENTRYPOINT를 추가한 이미지에서 `--version`을 전달하자 Uvicorn 버전이 출력되었습니다. 서비스 시작 전 초기화 작업이 필요한 이미지에서는 ENTRYPOINT 스크립트를 활용하기도 합니다.

## EXPOSE는 포트를 공개하지 않습니다.

```dockerfile
EXPOSE 8000
```

이 명령은 이미지가 사용할 포트를 메타데이터로 기록합니다. Uvicorn을 시작하거나 수신 포트를 바꾸거나 호스트 포트를 연결하지 않습니다.

실습에서는 이미지 inspect 결과로 다음 메타데이터를 확인했습니다.

```json
{"8000/tcp":{}}
```

실제 연결에는 애플리케이션의 수신 설정과 `-p` 설정이 맞아야 합니다. Uvicorn이 8000에서 수신하는데 `-p 8080:9000`으로 연결하면 대상 포트가 달라 요청에 실패합니다.

EXPOSE 없이도 `-p`를 사용할 수 있습니다. EXPOSE는 이미지 사용자가 포트 정보를 파악하는 데 도움이 되고, `docker run -P`가 선언된 포트를 호스트의 자동 할당 포트에 공개할 때도 활용됩니다. 이번 실습에서는 명시적인 `-p`를 사용했습니다.

## 실습 6. CMD 대체, ENTRYPOINT 인수 전달, EXPOSE 메타데이터

**목적:** 이미지 뒤에 쓴 인수가 실제로 어떤 명령이 되는지 확인합니다. EXPOSE가 이미지 설정에 기록되는 것과 호스트 포트 공개가 별개임도 구분합니다. 앞 실습의 `blog-rag-api:dev`가 필요합니다.

먼저 기본 CMD를 Python 버전 출력으로 대체합니다.

```bash
docker run --rm blog-rag-api:dev python --version
```

`--rm`은 명령이 종료되면 컨테이너를 자동 삭제합니다. 이미지는 유지합니다. 실제 학습 때는 `Python 3.12.16`이 출력되었지만 다시 빌드한 환경에서는 patch 버전이 달라질 수 있습니다. 중요한 것은 Uvicorn 대신 Python 버전 출력이 실행된다는 점입니다.

다음 파일을 작성합니다. 기본 Dockerfile은 덮어쓰지 않습니다.

```bash
cd ~/docker-blog-labs/fastapi-basic
cat > Dockerfile.entry <<'EOF'
FROM blog-rag-api:dev
ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["main:app", "--host", "0.0.0.0", "--port", "8000"]
EXPOSE 8000
EOF
docker build -f Dockerfile.entry -t blog-rag-api:entry .
docker run --rm blog-rag-api:entry --version
docker image inspect --format '{{json .Config.ExposedPorts}}' blog-rag-api:entry
```

`build -f`는 사용할 Dockerfile 경로를 지정합니다. `run`의 이미지 이름 뒤 `--version`은 Docker 옵션이 아니라 Uvicorn에 전달할 인수입니다. 이미지의 CMD를 대체하여 실제 명령은 `python -m uvicorn --version`이 됩니다. inspect의 `json`은 지정한 필드를 JSON으로 출력하는 템플릿 함수입니다.

**실제 관찰:** 당시 출력은 `Running uvicorn 0.54.0 with CPython 3.12.16 on Linux`였으며, 포트 메타데이터는 `{"8000/tcp":{}}`였습니다. 현재 재현 시 버전 숫자는 달라져도 Uvicorn 버전 출력과 포트 필드를 확인하면 됩니다.

두 run은 모두 종료 후 자동 삭제됩니다. 이미지는 글 마지막에 정리합니다. 이 실습은 EXPOSE가 방화벽을 열었다는 증명이 아닙니다. 실제 호스트 연결은 앞의 포트 매핑 실습으로 구분했습니다.

---

# 8. 환경 변수, ARG, ENV와 Secret

## 같은 이미지를 다른 설정으로 실행하기

테스트와 시연 환경의 서버 주소가 다르다면 코드를 바꾸지 않고 실행 시 환경 변수로 전달할 수 있습니다. 단, 코드가 해당 변수를 읽도록 작성되어 있어야 합니다. `docker run`이 디렉터리의 .env를 자동으로 읽는 것은 
아니며, 파일을 전달하려면 `--env-file`을 명시합니다. Compose의 .env 처리와도 구분해야 합니다.

## 실습 7. env 파일 수정과 기존 컨테이너 재시작 비교

**목적:** 환경 변수 파일을 읽는 시점이 컨테이너 생성 시점임을 확인합니다. 프로그램은 환경 변수를 읽을 수 있는 상태로 유지하는 최소 Python 프로세스를 사용합니다. 호스트 포트나 FastAPI 이미지는 필요하지 않습니다.

```bash
lab_dir=$(mktemp -d)
printf 'LOG_LEVEL=INFO\n' > "$lab_dir/dev.env"
cat "$lab_dir/dev.env"
```

`mktemp -d`는 고유한 임시 디렉터리를 만들고 경로를 출력합니다. `$(...)`가 그 출력을 받아 `lab_dir` 변수에 저장합니다. printf의 `\n`은 줄바꿈, `>`는 파일 생성 또는 덮어쓰기입니다. 따옴표는 경로를 하나의 인수로 전달합니다. 아래 작업은 같은 SSH 셸에서 이어서 실행합니다.

```bash
docker run -d --name blog-env-a \
  --env-file "$lab_dir/dev.env" \
  python:3.12-slim \
  python -c 'import time; time.sleep(86400)'
docker exec blog-env-a python -c 'import os; print(os.getenv("LOG_LEVEL"))'
```

예상 출력은 `INFO`입니다. Python sleep은 확인하는 동안 프로세스가 종료되지 않게 하는 용도이며, 서비스 운영 방식의 예시는 아닙니다.

```bash
printf 'LOG_LEVEL=DEBUG\n' > "$lab_dir/dev.env"
cat "$lab_dir/dev.env"
docker stop blog-env-a
docker start blog-env-a
docker exec blog-env-a python -c 'import os; print(os.getenv("LOG_LEVEL"))'
```

파일 내용은 DEBUG지만 기존 컨테이너의 출력은 여전히 INFO여야 합니다. 이 단순 sleep 프로세스는 종료 신호 처리기를 별도로 구현하지 않았으므로 stop이 대기 후 강제 종료될 수 있습니다. 정상 종료 처리는 생명주기 실습의 별도 프로그램으로 확인했습니다.

```bash
docker run -d --name blog-env-b \
  --env-file "$lab_dir/dev.env" \
  python:3.12-slim \
  python -c 'import time; time.sleep(86400)'
docker exec blog-env-b python -c 'import os; print(os.getenv("LOG_LEVEL"))'
```

새 컨테이너는 DEBUG를 출력합니다. 학습 당시에도 **첫 생성 INFO → 파일 수정 후 재시작 INFO → 새 생성 DEBUG**를 확인했습니다. stop/start가 원본 env 파일을 다시 읽어 생성 설정을 갱신하지 않기 때문입니다.

```bash
docker stop blog-env-a blog-env-b
docker rm blog-env-a blog-env-b
rm "$lab_dir/dev.env"
rmdir "$lab_dir"
unset lab_dir
```

`rm`은 지정한 파일, `rmdir`는 비어 있는 디렉터리를 삭제합니다. `unset`은 현재 셸의 변수만 제거합니다. 변수를 지운다고 디렉터리가 삭제되지는 않으며, SSH 연결을 끊으면 변수가 사라질 수 있으므로 파일 정리 후 unset합니다.

## ARG와 ENV의 적용 시점

| 구분 | `ARG` | `ENV` |
| --- | --- | --- |
| 주요 목적 | 빌드 단계에 값 전달 | 환경 변수 기본값 설정 |
| 값 지정 예 | `docker build --build-arg ...` | Dockerfile의 `ENV`, 실행 시 `-e`로 덮어쓰기 |
| 컨테이너의 환경 변수로 자동 유지 | 아니요 | 예 |

```dockerfile
ARG PYTHON_TAG=3.12-slim
FROM python:${PYTHON_TAG}
```

이 이미지로 컨테이너를 만들면서 `-e PYTHON_TAG=3.13-slim`을 전달해도 설치된 Python 버전은 바뀌지 않습니다. FROM은 빌드 시 처리되었고, 실행 시 환경 변수 변경은 이미지의 Python 파일을 교체하지 않기 때문입니다.

ARG를 ENV의 기본값으로 연결하는 것도 가능합니다. 아래 내용은 FROM 이후에 둡니다.

```dockerfile
ARG APP_ENV=development
ENV APP_ENV=${APP_ENV}
```

이를 `--build-arg APP_ENV=staging`으로 빌드한 뒤 두 컨테이너를 비교했습니다.

| 컨테이너 생성 설정 | 직접 확인한 `/info` 응답의 environment |
| --- | --- |
| `-e` 생략 | `staging` |
| `-e APP_ENV=demo` 지정 | `demo` |

ARG만 선언하고 ENV로 연결하지 않았다면 ARG 값이 런타임 환경 변수로 자동 전달되지는 않습니다. 앞의 Python 코드에서 별도 APP_ENV가 없다면 기본값 `local`을 사용합니다.

## 실습 8. ARG를 ENV 기본값으로 연결하고 실행 시 덮어쓰기

**목적:** 빌드 시 설정한 기본 환경 변수와 컨테이너 생성 시 값을 구분합니다. 앞서 만든 `blog-rag-api:dev`와 그 안의 `/info` 앱을 사용합니다.

```bash
cd ~/docker-blog-labs/fastapi-basic
cat > Dockerfile.env <<'EOF'
FROM blog-rag-api:dev
ARG APP_ENV=development
ENV APP_ENV=${APP_ENV}
EOF
docker build -f Dockerfile.env \
  --build-arg APP_ENV=staging \
  -t blog-rag-api:env-lab .
```

`--build-arg`는 ARG의 값을 전달합니다. ENV가 그 값을 이미지의 환경 변수 기본값으로 기록합니다. 베이스 이미지의 CMD는 그대로 상속합니다.

```bash
docker run -d --name blog-env-api-a \
  -p 127.0.0.1:18101:8000 \
  blog-rag-api:env-lab
docker run -d --name blog-env-api-b \
  -p 127.0.0.1:18102:8000 \
  -e APP_ENV=demo \
  blog-rag-api:env-lab
docker logs blog-env-api-a
docker logs blog-env-api-b
```

Uvicorn 시작 후 각각 요청합니다.

```bash
curl -sS http://127.0.0.1:18101/info
curl -sS http://127.0.0.1:18102/info
```

예상 응답 A:

```json
{"service":"rag-api","environment":"staging"}
```

예상 응답 B:

```json
{"service":"rag-api","environment":"demo"}
```

학습 당시 확인한 결과도 같습니다. ARG만 선언했다면 자동으로 런타임 변수로 유지되지 않습니다. ENV로 연결했기 때문에 A가 staging이고, B는 run의 `-e`가 이미지 기본값을 덮어썼기 때문에 demo입니다.

```bash
docker stop blog-env-api-a blog-env-api-b
docker rm blog-env-api-a blog-env-api-b
```

작업 파일과 세 이미지 태그는 글 마지막까지 유지합니다. API 키를 build-arg에 넣는 실습은 하지 않습니다.

## Config와 Secret은 구분해야 합니다

로그 수준이나 서비스 주소는 일반적인 설정값이고, LLM API 키와 비밀번호는 접근을 제한해야 하는 Secret입니다. 환경 변수나 `.env` 파일을 쓴다고 값이 암호화되는 것은 아닙니다.

특히 API 키를 Dockerfile의 ARG·ENV 또는 COPY로 이미지에 포함하지 않아야 합니다. 실행 시에도 필요한 서비스에만 전달해야 합니다. 향후 구조에서는 LLM을 호출하는 FastAPI 서비스에 키가 필요하고, 문서 저장·검색만 수행하는 Elasticsearch에는 해당 키가 필요하지 않습니다.

Compose secrets는 후속 단원에서 다룰 예정입니다. 일반적인 파일 기반 Compose secrets는 필요한 서비스에 파일로 제공하는 방법이며, 원본 비밀 파일의 보호까지 자동으로 해결하는 암호화 저장소는 아닙니다. 이번 글에서는 Secret 전달 실습을 완료한 것으로 다루지 않습니다.

---

# 9. 이미지 레이어와 컨테이너의 쓰기 영역

이미지는 파일 변경 사항을 담은 여러 레이어로 구성됩니다. 레이어에는 이전 상태에 비해 추가·변경·삭제된 파일 정보가 들어갑니다. 컨테이너에서는 이 레이어들이 합쳐진 파일시스템을 사용합니다.

FastAPI 예제에서는 베이스 이미지 위에 requirements 파일, 패키지 설치 결과, 소스 파일이 차례로 추가됩니다. 하지만 Dockerfile의 모든 줄이 새로운 파일시스템 레이어를 만든다고 이해하면 부정확합니다. CMD·EXPOSE 등은 주로 이미지 설정을 기록합니다.

이미지 레이어는 불변입니다. 컨테이너가 실행 중 파일을 수정하면 원본 이미지가 바뀌는 것이 아니라 컨테이너별 쓰기 영역에 변경이 기록됩니다. 이 영역의 데이터는 일반적인 stop/start 동안 남지만, 컨테이너 삭제 시 함께 사라집니다. 장기적으로 보관할 데이터에는 별도의 영속화 방법이 필요하며, Volume 단원에서 다룰 예정입니다..

레이어와 빌드 캐시도 완전히 같은 개념은 아닙니다. 레이어는 이미지 파일시스템을 구성하는 데이터이고, 빌드 캐시는 이전 빌드 단계의 결과를 재사용하도록 관리하는 기능입니다.

---

# 10. 빌드 캐시: 무엇을 언제 재사용하나요?

빌드 캐시는 이전 빌드 결과와 그 결과를 만든 조건을 보관해 두고, 같은 조건의 작업이 나타나면 결과를 재사용하는 기능입니다. 일반적인 `docker build`에서는 자동으로 활용합니다.

패키지 설치 단계가 `CACHED`라면 패키지를 빠르게 다시 설치한 것이 아닙니다. **설치 명령 자체를 건너뛰고 이미 설치된 파일 환경을 재사용한 것**입니다. 실행 중인 Python 프로세스나 메모리를 저장했다가 복원하는 기능도 아닙니다.

## 명령만 같으면 재사용하나요?

앞 단계의 결과, 해당 명령과 관련 설정, COPY 등이 사용하는 입력 파일도 영향을 줍니다. `COPY requirements.txt .`는 파일 변경을 확인하지만, 일반적인 RUN의 캐시 조회가 매번 외부 패키지 저장소에 접속해 새 버전을 확인하는 것은 아닙니다. 파일 수정 시각만 바뀐 것도 COPY 캐시 무효화의 충분한 조건은 아닙니다.

## 명령 순서를 비교하기

방법 A:

```dockerfile
COPY . .
RUN python -m pip install --no-cache-dir -r requirements.txt
```

방법 B:

```dockerfile
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY main.py .
```

방법 A에서는 복사 대상인 `main.py`가 바뀌면 COPY와 뒤의 설치 단계가 영향을 받습니다. 방법 B에서는 소스 복사가 뒤에 있으므로, 소스만 바뀌었다면 설치 결과를 재사용할 수 있습니다. 이번처럼 순차적인 Dockerfile에서는 변경된 단계와 그 결과에 의존하는 이후 단계가 다시 처리됩니다.

## 실습 9. 입력 변경에 따라 캐시가 어디까지 재사용되는지 확인

**목적:** 변경 없음, 소스 변경, 의존성 파일 변경의 세 경우를 비교합니다. 첫 빌드로 비교 기준을 만들고 이후 세 번 빌드합니다. 이전 FastAPI 파일과 분리합니다.

```bash
mkdir -p ~/docker-blog-labs/build-cache
cd ~/docker-blog-labs/build-cache
cat > main.py <<'EOF'
from fastapi import FastAPI

app = FastAPI()

@app.get("/info")
def info():
    return {"service": "cache-demo", "revision": 1}
EOF
cat > requirements.txt <<'EOF'
fastapi
uvicorn
EOF
cat > Dockerfile <<'EOF'
FROM python:3.12-slim
WORKDIR /cache-lab
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY main.py .
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
EOF
```

먼저 기준 이미지를 빌드합니다. 기존 학습 캐시와 일치하는 단계는 첫 빌드에서도 CACHED일 수 있습니다. 중요한 것은 이후 비교입니다.

```bash
docker build --progress=plain -t blog-rag-api:cache-lab .
```

① 아무것도 수정하지 않고 같은 명령을 다시 실행합니다.

```bash
docker build --progress=plain -t blog-rag-api:cache-lab .
```

`--progress=plain`은 빌드 단계별 출력을 텍스트로 보여 줍니다. COPY requirements, RUN pip install, COPY main.py에 CACHED가 표시되는지 봅니다.

② 소스의 revision만 수정합니다.

```bash
sed -i 's/"revision": 1/"revision": 2/' main.py
cat main.py
docker build --progress=plain -t blog-rag-api:cache-lab .
docker run --rm blog-rag-api:cache-lab cat /cache-lab/main.py
```

Ubuntu의 `sed -i`는 지정한 치환을 파일에 직접 반영합니다. 여기서는 macOS의 sed를 실행하는 것이 아닙니다. 설치 단계는 CACHED지만 이미지 안 main.py는 revision 2여야 합니다. run 뒤의 cat이 CMD를 대체하므로 API 서버를 띄우지 않고 파일만 확인합니다.

③ 의존성 파일에 주석을 추가합니다.

```bash
printf '\n# cache experiment\n' >> requirements.txt
cat requirements.txt
docker build --progress=plain -t blog-rag-api:cache-lab .
```

`>>`는 파일 끝에 추가합니다. 주석은 pip가 설치할 목록을 의미상 바꾸지 않지만 파일 내용은 바꿉니다. 따라서 COPY requirements와 RUN 설치, 그 뒤 COPY main.py도 다시 수행됩니다.

| 변경 사항 | requirements 복사 | pip 설치 | main.py 복사 |
| --- | --- | --- | --- |
| 변경 없음 | CACHED | CACHED | CACHED |
| main.py만 변경 | CACHED | CACHED | 다시 수행 |
| requirements에 주석 추가 | 다시 수행 | 다시 수행 | 다시 수행 |

학습 당시 다섯 가지 확인 항목, 즉 위 캐시 결과와 이미지 내부 revision 2를 모두 확인했습니다. Docker는 주석의 Python 의존성 의미를 분석하지 않습니다. 또한 캐시를 사용해도 변경된 소스까지 옛 내용으로 남는 것이 아닙니다.

예상과 다르면 베이스 이미지·Dockerfile·파일 내용이 다른지도 확인합니다. 캐시가 삭제되었거나 다른 빌더를 사용했다면 동일 입력이어도 재사용할 결과가 없을 수 있습니다. 이 비교 도중에는 캐시 삭제나 `--no-cache`를 사용하지 않습니다.

확인용 run에는 --rm을 사용했으므로 남은 컨테이너는 없습니다. 파일과 이미지는 마지막에 정리합니다.

## pip 캐시와 Docker 캐시는 다릅니다

`pip install --no-cache-dir`는 pip 자체의 패키지 캐시를 제어합니다. Docker 빌드 캐시를 비활성화하지 않습니다. 따라서 이 옵션이 있어도 설치 단계에 `CACHED`가 표시될 수 있습니다.

Docker의 빌드 캐시를 사용하지 않고 단계를 재실행하려면 다음 형태를 사용할 수 있습니다. 아래는 형식 설명이며, 이 비교 실습 중에는 실행하지 않습니다. IMAGE는 지정할 이미지 이름으로 바꿉니다.

```text
docker build --no-cache -t IMAGE .
```

이는 베이스 이미지의 새 버전을 자동으로 확인한다는 뜻은 아닙니다. 베이스 이미지 갱신 확인은 `--pull`로 구분합니다. 두 옵션은 이번 실습에서 관찰한 결과와 별개로 알아둘 사용법입니다.

## 캐시 재사용은 앱 정상 실행의 보장이 아닙니다

main.py에 `import httpx`를 추가했는데 기존 이미지에 httpx가 없다면, Docker는 설치 캐시를 재사용하고 이미지를 빌드할 수 있어도 앱 실행은 실패할 수 있습니다. Docker가 Python 코드를 분석해 필요한 의존성을 자동으로 추론하지는 않기 때문입니다.

이 경우에는 requirements.txt에도 의존성을 추가하고 다시 빌드해야 합니다. 캐시를 무조건 끄거나 실행 중인 컨테이너에 패키지를 수동 설치하는 방식으로 해결하면 재현 가능한 배포 구성이 남지 않습니다.

---

# 11. .dockerignore: 빌드에 전달할 파일을 제한하기

빌드 컨텍스트는 빌더가 접근할 수 있는 파일 범위입니다. 컨텍스트에 포함되었다고 전부 이미지에 들어가는 것은 아니며, 실제 COPY 등의 지침에 따라 포함됩니다.

`.dockerignore`는 이 범위에서 제외할 파일을 지정합니다. 예를 들어 다음처럼 작성할 수 있습니다.

```dockerignore
.git
.venv
__pycache__
*.pyc
.env
*.env
secrets/
```

Git 이력, 로컬 가상환경, 불필요한 파일과 비밀값 파일을 제외하면 빌드 컨텍스트를 줄이고 의도하지 않은 복사를 방지할 수 있습니다. `.gitignore`와 목적이 다르므로, Git에서 제외한 파일이 Docker 빌드에서도 자동 제외된다고 가정하면 안 됩니다.

## 실습 10. 가짜 .env 파일로 제외 전후 비교하기

**목적:** 제외 규칙이 새 빌드에 영향을 주되, VM 원본 파일이나 이전 이미지를 수정하지 않는다는 점을 확인합니다. 실제 키를 쓰지 않습니다.

```bash
mkdir -p ~/docker-blog-labs/dockerignore-demo
cd ~/docker-blog-labs/dockerignore-demo
cat > main.py <<'EOF'
print("dockerignore demo")
EOF
cat > .env <<'EOF'
LLM_API_KEY=fake-key-for-learning
EOF
cat > Dockerfile <<'EOF'
FROM python:3.12-slim
WORKDIR /ignore-lab
COPY . .
CMD ["python", "main.py"]
EOF
```

이 디렉터리에서 처음 실행한다면 아직 .dockerignore가 없습니다. 재실행하며 기존 .dockerignore가 있다면 그 내용이 이 실습의 것인지 확인한 뒤 `rm .dockerignore`로 해당 파일만 제거하고 제외 전 빌드를 합니다.

```bash
docker build -t blog-ignore-demo:before .
docker run --rm blog-ignore-demo:before ls -la /ignore-lab
```

`ls -l`은 자세한 목록, `-a`는 점으로 시작하는 숨김 파일도 표시합니다. before에는 .env, Dockerfile, main.py가 들어 있어야 합니다.

```bash
cat > .dockerignore <<'EOF'
.env
Dockerfile
.dockerignore
EOF
docker build -t blog-ignore-demo:after .
docker run --rm blog-ignore-demo:after ls -la /ignore-lab
docker run --rm blog-ignore-demo:after
```

after에는 main.py만 복사되어야 합니다. 목록의 `.`과 `..`은 디렉터리 항목입니다. 기본 CMD 실행 결과는 `dockerignore demo`입니다. Dockerfile과 .dockerignore는 빌드에 필요한 지침으로는 읽히지만 이 설정에서는 COPY의 복사 대상에 포함되지 않습니다.

VM 원본과 이전 이미지를 다시 확인합니다.

```bash
ls -la
cat .env
docker run --rm blog-ignore-demo:before ls -la /ignore-lab
```

| 확인 대상 | 실제 학습에서 확인한 결과 |
| --- | --- |
| before 이미지 | .env 있음 |
| after 이미지 | .env 없음, main.py 있음 |
| after 기본 명령 실행 | dockerignore demo |
| VM 원본 | .env 유지, 가짜 키 문자열 유지 |
| before 재확인 | .env 유지 |

제외할 파일이 여전히 새 이미지에 있으면 올바른 디렉터리를 컨텍스트로 지정했는지와 `.dockerignore` 파일명을 확인합니다. 이 규칙이 베이스 이미지에 이미 있는 파일까지 지우지는 않습니다.

모든 확인용 컨테이너는 --rm으로 자동 삭제됩니다. 두 이미지와 파일은 최종 정리까지 유지합니다. 이미지에서 .env를 제외하는 것과 실행 시 --env-file로 설정을 전달하는 것은 별개의 작업입니다.

---

# 12. COPY와 ADD: 파일 자체와 아카이브 내용의 차이

COPY와 ADD 모두 일반 파일을 이미지 안에 넣을 수 있습니다. ADD는 추가로 원격 URL·Git 소스와 로컬 tar 아카이브 자동 해제 기능을 지원합니다. 기능이 다르므로 ADD를 무조건 피해야 하는 것은 아닙니다.

우리 FastAPI 이미지에서는 소스와 requirements 파일을 그대로 복사하려는 것이므로 COPY가 적절합니다.

| 목적 | 선택 |
| --- | --- |
| 일반 소스 파일 복사 | COPY |
| tar.gz 파일을 압축된 상태 그대로 포함 | COPY |
| 인식 가능한 로컬 tar 아카이브를 풀어서 포함 | ADD 활용 가능 |
| 빌드 중 원격 파일 가져오기 | 필요 시 ADD와 검증 옵션 검토 |

## 실습 11. 같은 아카이브를 COPY와 ADD로 넣기

**목적:** 동일한 원본 파일이라도 COPY와 ADD의 기본 동작에 따라 이미지 안에 남는 파일이 다름을 확인합니다.

```bash
mkdir -p ~/docker-blog-labs/copy-add
cd ~/docker-blog-labs/copy-add
printf 'Hello from the archive\n' > message.txt
tar -czf bundle.tar.gz message.txt
tar -tzf bundle.tar.gz
```

| tar 옵션 | 의미 |
| --- | --- |
| `-c` | 아카이브 생성 |
| `-z` | gzip 압축 처리 |
| `-f` | 바로 뒤의 이름을 아카이브 파일로 사용 |
| `-t` | 압축을 풀지 않고 내부 목록 표시 |

목록에는 `message.txt`가 나타나야 합니다. 다음 Dockerfile에서 서로 다른 디렉터리에 넣어 비교합니다.

```bash
cat > Dockerfile <<'EOF'
FROM python:3.12-slim
COPY bundle.tar.gz /copy-result/
ADD bundle.tar.gz /add-result/
CMD ["sh", "-c", "ls -l /copy-result/ /add-result/"]
EOF
docker build -t blog-copy-add:lab .
docker run --rm blog-copy-add:lab
docker run --rm blog-copy-add:lab cat /add-result/message.txt
```

CMD의 `sh -c`는 뒤의 문자열을 셸 명령으로 실행합니다. Docker 옵션이나 Python의 -c와는 각각 실행 주체가 다릅니다.

| 위치 | 예상 파일과 실제 확인 결과 |
| --- | --- |
| `/copy-result/` | bundle.tar.gz |
| `/add-result/` | message.txt |
| 풀린 파일 내용 | Hello from the archive |

ADD는 확장자만 보지 않고 실제 내용이 인식 가능한 로컬 tar 아카이브인지 확인합니다. 텍스트 파일의 이름을 .tar.gz로 바꿔도 자동 해제 대상이 되지는 않습니다. ZIP 등 모든 압축 형식에 적용되는 것도 아니고, 원격 URL의 tar 파일은 기본적으로 자동 해제하지 않습니다.

임시 컨테이너는 모두 자동 삭제되었습니다. 최종 정리에서 이미지를 제거할 수 있습니다. 우리 FastAPI 소스 복사에는 지금처럼 COPY를 사용하면 됩니다.

---

# 13. 명령어와 옵션 빠른 참조

이 절은 본문에서 사용한 명령을 다시 찾기 위한 참조입니다. 아래의 `IMAGE`, `NAME`, `PATH`, `KEY`, `VALUE`는 실제 이름이나 값으로 바꾸는 자리표시자입니다. 옵션 설명은 해당 명령 기준으로 읽어야 합니다. 같은 `-t`도 build에서는 태그, exec에서는 가상 터미널을 뜻합니다.

## 13.1 이미지 준비와 빌드

| 명령 | 용도 | 예시와 구분 |
| --- | --- | --- |
| `docker version` | CLI와 서버의 버전·연결 확인 | Client만 보이고 서버 연결 오류가 나면 데몬 접속을 확인합니다. |
| `docker compose version` | Compose 플러그인 버전 확인 | 이번 글에서는 설치 확인까지만 사용했습니다. |
| `docker pull IMAGE` | 레지스트리에서 이미지 가져오기 | `docker pull python:3.12-slim`. 컨테이너를 생성하지 않습니다. |
| `docker images [IMAGE]` | 로컬 이미지 목록 확인 | `docker images hello-world`. 실행 중 컨테이너 목록이 아닙니다. |
| `docker build [옵션] PATH` | Dockerfile과 컨텍스트로 이미지 빌드 | `docker build -t blog-rag-api:dev .`. 기본 Docker 빌더를 사용하는 실습 기준입니다. |
| `docker rmi IMAGE` | 이미지 참조/태그 제거 | 사용 중이거나 참조 관계가 있으면 거부될 수 있습니다. 무조건 강제 삭제하기보다 사용 컨테이너를 먼저 확인합니다. |

| build 옵션 | 개념·용도 | 예시 |
| --- | --- | --- |
| `-t`, `--tag` | 결과 이미지의 저장소 이름과 태그 지정. 프로그램 실행 시간과 무관합니다. | `-t blog-rag-api:dev` |
| `-f`, `--file` | 기본 이름 Dockerfile 대신 사용할 지침 파일 지정. 빌드 컨텍스트를 바꾸는 옵션은 아닙니다. | `-f Dockerfile.entry` |
| `--build-arg` | 빌드 중 ARG에 전달할 값 지정. 선언했다고 런타임 환경 변수로 자동 유지되지는 않습니다. | `--build-arg APP_ENV=staging` |
| `--progress=plain` | 단계별 진행을 일반 텍스트로 표시. 캐시 사용 여부를 관찰할 때 사용합니다. | `docker build --progress=plain -t blog-rag-api:cache-lab .` |
| `--no-cache` | 빌드 단계의 캐시 결과를 재사용하지 않고 다시 처리. 패키지 버전 고정이나 최신 베이스 확보를 보장하지 않습니다. | `docker build --no-cache -t IMAGE .` |
| `--pull` | 빌드에 참조하는 베이스 이미지 등을 레지스트리에서 확인하여 가져오도록 요청. RUN 캐시 비활성화와는 별개입니다. | `docker build --pull -t IMAGE .` |

`--no-cache`와 `--pull`은 비교를 위해 설명한 옵션이며 이번 캐시 실습의 재현 절차에는 넣지 않았습니다. 캐시를 관찰하는 중에는 --no-cache를 사용하지 않습니다. 학습 중 사용한 `-f-`/`-f -` 형태는 Dockerfile을 표준 입력으로 읽으라는 의미입니다. 이번 글은 재학습할 때 파일을 다시 볼 수 있도록 Dockerfile.entry와 Dockerfile.env로 저장하는 형태로 정리했습니다.

## 13.2 컨테이너 생성과 생명주기

기본 형태는 다음과 같습니다.

```text
docker run [Docker 옵션] IMAGE [실행 명령 또는 ENTRYPOINT에 전달할 인수]
```

예를 들어 `docker run --rm IMAGE python --version`에서 --rm은 Docker 옵션이고, 이미지 뒤의 python --version은 컨테이너에서 실행할 명령입니다. ENTRYPOINT가 있으면 뒤의 인수와의 조합을 별도로 판단해야 합니다.

| 명령 | 용도 | 주의할 점 |
| --- | --- | --- |
| `docker run IMAGE` | 새 컨테이너 생성 후 실행 | 실행할 때마다 새 컨테이너를 만듭니다. 기존 이름이 있으면 같은 --name을 쓸 수 없습니다. |
| `docker stop NAME` | 종료 신호를 보내고 중지 대기 | 컨테이너 삭제가 아닙니다. 정상 종료되지 않으면 제한 시간 뒤 강제 종료됩니다. |
| `docker start NAME` | 기존 중지된 컨테이너 시작 | 새 이미지 선택, env 파일 재읽기, 메모리 상태 복원을 하지 않습니다. |
| `docker rm NAME` | 컨테이너 삭제 | 먼저 중지합니다. 이미지 삭제와 다르며, 컨테이너 쓰기 영역은 사라집니다. |

| run 옵션 | 개념·용도 | 이번 글의 예시·주의점 |
| --- | --- | --- |
| `-d`, `--detach` | CLI를 컨테이너 입출력에 계속 연결하지 않고 실행 후 반환 | 웹 서버·주기적 출력 프로그램에 사용. 프로그램 종료를 막지 않습니다. |
| `--name` | 관리하기 쉬운 컨테이너 이름 지정 | `--name blog-rag-api`. 중지된 컨테이너도 이름을 차지합니다. |
| `-p`, `--publish` | 호스트 IP·포트에서 컨테이너 포트로 연결 | `-p 127.0.0.1:18081:8000`. 기본 프로토콜은 TCP입니다. |
| `-e`, `--env` | 컨테이너 생성 시 환경 변수 전달 | `-e APP_ENV=demo`. 이미지의 같은 ENV 기본값을 덮어씁니다. |
| `--env-file` | 호스트의 파일을 읽어 환경 변수 설정 | `--env-file "$lab_dir/dev.env"`. 파일을 컨테이너에 마운트하거나 계속 감시하지 않습니다. |
| `--rm` | 종료한 컨테이너를 자동 삭제 | 버전 출력·파일 확인에 사용. 종료 후 logs/inspect로 그 컨테이너를 다시 조사할 수 없으므로 생명주기 실습에서는 사용하지 않습니다. |

관련 개념으로 설명한 `-P`/`--publish-all`은 이미지에 선언된 포트를 호스트의 자동 할당 포트로 공개합니다. 명시적 매핑인 -p와 다릅니다. `--entrypoint`는 이미지의 ENTRYPOINT를 덮어쓰는 옵션입니다. 두 옵션은 역할을 이해하는 범위로만 설명했으며 실제 사용 절차는 이번 글에 추가하지 않았습니다.

## 13.3 상태 확인과 장애 조사

| 명령·옵션 | 개념·용도 | 예시 |
| --- | --- | --- |
| `docker ps` | 실행 중 컨테이너 목록 | `docker ps` |
| `ps -a`, `ps --all` | 중지 상태를 포함한 목록 | `docker ps -a` |
| `ps --filter`, `ps -f` | 목록을 조건으로 제한 | `docker ps -a --filter name=blog-` |
| `docker logs NAME` | 수집된 로그 확인 | `docker logs blog-rag-api` |
| `logs -f`, `logs --follow` | 새 로그를 계속 관찰 | `docker logs -f blog-lifecycle`. Ctrl+C는 이 관찰을 종료합니다. |
| `logs --tail N` | 끝부분 N줄만 확인 | `docker logs --tail 10 blog-lifecycle` |
| `docker exec NAME COMMAND` | 실행 중 컨테이너에 추가 프로세스 실행 | `docker exec blog-rag-api pwd` |
| `exec -i`, `exec --interactive` | 표준 입력을 열어 둠 | 대화형 셸에 입력을 전달할 때 사용합니다. |
| `exec -t`, `exec --tty` | 가상 터미널 할당 | `docker exec -it blog-lifecycle sh`처럼 -i와 결합합니다. |
| `docker inspect NAME` | 상세 설정·상태 확인 | 컨테이너 ID, 생성 설정 등을 볼 수 있습니다. |
| `docker image inspect IMAGE` | 대상을 이미지로 명확히 지정하여 상세 확인 | `docker image inspect blog-rag-api:entry` |
| `inspect --format`, `inspect -f` | 필요한 필드를 템플릿으로 선택 | `--format '{{.Id}}'` 또는 `--format '{{json .Config.ExposedPorts}}'` |

`-f`는 ps에서는 filter, logs에서는 follow, build에서는 file, inspect에서는 format의 약어입니다. 문자만 외우기보다 명령과 함께 읽어야 합니다. run에서도 -i/-t를 사용할 수 있지만, 이 글에서 대화형 셸을 연 위치는 exec입니다. run과 exec가 각각 새 컨테이너와 기존 컨테이너의 추가 프로세스를 대상으로 한다는 차이를 유지해야 합니다.

## 13.4 Docker 옵션이 아닌 보조 명령과 인수

실습에서 혼동하기 쉬운 항목을 함께 정리합니다.

| 명령·표현 | 용도 |
| --- | --- |
| `cd PATH`, `pwd` | 호스트 또는 현재 셸의 작업 디렉터리 이동·확인 |
| `mkdir -p PATH` | 부모 경로까지 생성, 기존 디렉터리는 유지 |
| `cat FILE` | 파일 내용 출력 |
| `cat > FILE <<'EOF'` | EOF까지의 내용을 셸 변수 확장 없이 파일에 작성. 기존 파일은 덮어씀 |
| `printf '...\n' > FILE` | 문자열과 줄바꿈을 파일에 기록 |
| `>> FILE` | 덮어쓰지 않고 파일 끝에 추가 |
| `mktemp -d` | 임시 디렉터리 생성 및 그 경로 출력 |
| `var=$(...)` | 명령 출력을 현재 셸 변수에 저장 |
| `unset var` | 셸 변수 삭제. 실제 파일 삭제가 아님 |
| `rm FILE`, `rmdir DIR` | 지정 파일 삭제, 빈 디렉터리 삭제 |
| `ls -l`, `ls -a` | 상세 목록, 숨김 파일 포함. `ls -la`는 조합 |
| `sed -i 's/A/B/' FILE` | Ubuntu에서 파일의 A를 B로 직접 치환 |
| Python `-u` | 표준 출력·오류의 버퍼링을 줄여 로그를 즉시 관찰 |
| Python `-c 'CODE'` | 문자열을 Python 코드로 실행 |
| Python `-m MODULE` | 지정 모듈 실행. pip·uvicorn·http.server에 사용 |
| pip `--no-cache-dir` | pip 자체의 캐시 사용 제어. Docker 빌드 캐시와 별개 |
| Uvicorn `--host`, `--port` | 서버 수신 인터페이스와 포트 지정 |
| http.server `--bind` | HTTP 서버 수신 주소 지정 |
| Python/Uvicorn `--version` | 프로그램 버전 출력 후 종료 |
| `sh -c 'COMMAND'` | 문자열을 셸 명령으로 실행 |
| curl `-s`, `-S` | 진행 표시 생략, 오류 표시. 조합은 -sS |
| curl `--max-time`, `-o`, `-w` | 전체 시간 제한, 본문 출력 위치, 별도 출력 형식 지정 |
| tar `-c`, `-z`, `-f`, `-t` | 생성, gzip 처리, 아카이브 파일 지정, 내부 목록 보기 |
| 명령 줄 끝의 `\` | 긴 명령을 다음 줄로 이어 씀. 백슬래시 뒤에 공백을 넣지 않습니다. |

예를 들어 `docker run -d IMAGE python -u -m http.server 8000 --bind 0.0.0.0`에서 -d만 Docker 옵션이며 나머지는 Python과 HTTP 서버에 전달되는 값입니다.

---

# 14. 면접에서 설명할 핵심 질문

**Docker를 왜 사용하나요?**

애플리케이션과 필요한 실행 환경을 이미지로 묶어 전달하고, 서버마다 수동으로 구성할 때 생기는 차이를 줄이기 위해 사용합니다. 다만 실행 설정과 호스트 조건까지 자동으로 같아지는 것은 아닙니다.

**이미지와 컨테이너는 무엇이 다른가요?**

이미지는 파일과 기본 설정을 담은 템플릿이고, 컨테이너는 그 이미지와 실행 설정으로 생성한 환경입니다. 하나의 이미지로 여러 컨테이너를 만들 수 있으며, 컨테이너마다 상태와 쓰기 영역이 있습니다.

**컨테이너가 VM보다 가벼운 이유는 무엇인가요?**

일반적인 Linux 컨테이너는 별도 게스트 커널을 부팅하지 않고 호스트 커널을 공유하면서 격리된 프로세스로 실행되기 때문입니다.

**docker run -d이면 컨테이너가 계속 실행되나요?**

아닙니다. CLI의 연결 방식을 바꾸는 옵션이며 주 프로그램의 수명을 늘리지 않습니다. 주 프로세스가 끝나면 컨테이너도 종료됩니다.

**컨테이너가 Up인데 API 요청은 왜 실패할 수 있나요?**

실행 상태와 요청 처리 가능 상태는 다릅니다. 잘못된 수신 주소, 잘못된 포트 매핑, 초기화 미완료 등이 원인일 수 있습니다. 이번에는 loopback 수신과 매핑 대상 포트를 구분했습니다.

**requirements를 소스보다 먼저 복사한 이유는 무엇인가요?**

소스만 변경했을 때 의존성 설치 결과를 캐시로 재사용하기 위해서입니다. 실제 실습에서도 설치 단계는 CACHED였고 새 소스는 이미지에 반영되었습니다.

**환경 변수 파일을 바꾼 뒤 stop/start하면 적용되나요?**

`docker run --env-file`로 생성한 컨테이너의 환경 변수는 생성 시 설정됩니다. 원본 파일을 수정한 뒤 기존 컨테이너를 다시 시작하는 것만으로는 갱신되지 않습니다.

**EXPOSE와 -p는 무엇이 다른가요?**

EXPOSE는 이미지의 포트 정보를 기록하고, -p는 호스트 포트와 컨테이너 포트를 연결합니다. 실제 서버의 수신 주소와 포트도 맞아야 합니다.

**COPY와 ADD 중 무엇을 사용했나요?**

소스 파일을 그대로 넣기 위해 COPY를 사용했습니다. ADD에는 로컬 tar 아카이브 자동 해제 등의 추가 기능이 있어, 해당 기능이 필요한 경우에 선택할 수 있습니다.

# 참조

아래 문서는 2026년 11월 8일 기준으로 확인했습니다. 개념과 명령 사용법은 공식 문서를 기준으로 정리했고, 실습 결과는 학습 중 직접 확인한 내용을 구분해 기록했습니다.

- [Docker overview](https://docs.docker.com/get-started/docker-overview/) — Docker 구성 요소와 역할
- [Running containers](https://docs.docker.com/engine/containers/run/) — 실행 옵션과 기본 설정 덮어쓰기
- [Run multiple processes in a container](https://docs.docker.com/engine/containers/multi-service_container/) — 주 프로세스와 서비스 분리
- [docker container stop](https://docs.docker.com/reference/cli/docker/container/stop/) — 종료 신호와 대기 시간
- [docker container logs](https://docs.docker.com/reference/cli/docker/container/logs/) — 로그 관찰
- [Port publishing and mapping](https://docs.docker.com/engine/network/port-publishing/) — 호스트 IP와 포트 매핑
- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/) — Dockerfile 명령별 의미
- [Dockerfile overview](https://docs.docker.com/build/concepts/dockerfile/) — 빌드와 이미지 구성
- [Build variables](https://docs.docker.com/build/building/variables/) — ARG와 ENV
- [Build secrets](https://docs.docker.com/build/building/secrets/) — 빌드 시 Secret 전달 원칙
- [Storage](https://docs.docker.com/engine/storage/) — 이미지 레이어와 컨테이너 쓰기 영역
- [Docker build cache](https://docs.docker.com/build/cache/) — 캐시 재사용
- [Build cache invalidation](https://docs.docker.com/build/cache/invalidation/) — 캐시 무효화 조건
- [Optimize cache usage](https://docs.docker.com/build/cache/optimize/) — 명령 순서와 컨텍스트 크기
- [Build context](https://docs.docker.com/build/concepts/context/) — 컨텍스트와 .dockerignore
- [Building best practices](https://docs.docker.com/build/building/best-practices/) — 빌드 기본 원칙과 ADD/COPY 선택
- [docker container run](https://docs.docker.com/reference/cli/docker/container/run/) — 생성·실행 옵션
- [docker container exec](https://docs.docker.com/reference/cli/docker/container/exec/) — 추가 프로세스와 대화형 옵션
- [docker buildx build](https://docs.docker.com/reference/cli/docker/buildx/build/) — 빌드 옵션
- [docker container ls](https://docs.docker.com/reference/cli/docker/container/ls/) — 상태 목록과 필터
- [docker inspect](https://docs.docker.com/reference/cli/docker/inspect/) — 상세 정보와 출력 형식