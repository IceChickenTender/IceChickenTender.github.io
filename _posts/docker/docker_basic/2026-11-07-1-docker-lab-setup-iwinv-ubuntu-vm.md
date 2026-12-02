---
title: "[Docker] 1. 원격 서버로 Docker 학습하기 — iwinv Ubuntu VM 준비와 Docker 설치"
categories:
  - Docker
tags:
  - Docker
toc: true
toc_sticky: true
toc_label: "원격 서버로 Docker 학습하기 — iwinv Ubuntu VM 준비와 Docker 설치"
---

# 개요

Docker 학습을 시작하면서 가장 먼저 고민한 것은 실습 환경이었습니다. 제가 사용하던 Windows PC는 오래된 장비였고, MacBook은 macOS Catalina 10.15.7에 메모리 8GB, 부족한 저장 공간이라는 제약이 있었습니다.

그래서 로컬 컴퓨터에서는 SSH로 접속하고, Docker 설치와 컨테이너 실행은 원격 Ubuntu VM에서 진행하기로 했습니다. 이 글에서는 iwinv에서 가상 서버를 선택한 과정부터 방화벽과 SSH 설정, Docker 공식 APT 저장소를 이용한 설치, `hello-world` 실행 확인까지 차근차근 정리합니다.

이번 환경을 준비한 목적은 금융 데이터 기반 RAG 프로젝트에 필요한 Docker 실습을 진행하는 것입니다. 서버 인프라 전체를 깊게 공부하기보다는, 이후 FastAPI와 Elasticsearch 컨테이너를 직접 실행할 수 있는 환경을 마련하는 데 집중했습니다.

> 이 글은 실제 서버 생성 화면과 실습 결과를 바탕으로 절차를 재구성했습니다. 공식 문서 확인일은 **2026년 11월 07일**입니다. 요금·상품 재고·관리 콘솔 화면은 달라질 수 있으니 신청할 때 다시 확인합니다. 명령 예시의 서버 주소와 접속 계정은 본인의 값으로 바꿔 사용합니다. 실제 IP와 인증 정보는 예시에 넣지 않았습니다.

# 1. 원격 Ubuntu VM을 선택한 이유

당시 사용하던 장비와 고려했던 제약은 다음과 같습니다.

| 장비 | 운영체제와 메모리 | 실습 환경을 결정할 때 고려한 점 |
| --- | --- | --- |
| Windows PC | Windows 10, RAM 16GB | 오래된 장비로 전반적인 성능 저하를 경험하고 있었습니다. |
| MacBook | macOS Catalina 10.15.7, RAM 8GB | 오래된 운영체제, 메모리와 저장 공간의 제약이 있었습니다. |

물론 RAM이 16GB라는 이유만으로 Docker를 사용할 수 없는 것은 아닙니다. 로컬 설치 가능 여부는 운영체제 지원, 가상화 기능, 남은 저장 공간, 실제 작업 부하를 함께 살펴봐야 합니다. 다만 이번에는 장비 문제를 해결하는 데 시간을 쓰기보다, 일정한 Linux 환경에서 Docker를 학습하는 쪽을 선택했습니다.

원격 VM을 사용하면 로컬 컴퓨터는 주로 터미널 입출력을 담당합니다. 이미지 다운로드와 빌드, 컨테이너 실행에 필요한 CPU·메모리·디스크는 VM의 자원을 사용하게 됩니다.

| 위치 | 이 환경에서 하는 일 |
| --- | --- |
| Windows PowerShell 또는 Mac 터미널 | SSH 명령 실행, 원격 터미널 사용 |
| iwinv Ubuntu VM | Docker Engine 설치, 이미지 빌드와 저장, 컨테이너 실행 |
| VM 안의 컨테이너 | 앞으로 만들 FastAPI 애플리케이션 등의 실행 |

**SSH 접속 후 입력하는 `docker` 명령은 Ubuntu VM에서 실행됩니다.** 따라서 이 구성에서는 Windows PC나 MacBook에 Docker Desktop을 설치할 필요가 없습니다.

여기서 VM과 컨테이너의 관계도 구분할 필요가 있습니다. iwinv에서 빌린 대상은 Ubuntu 운영체제와 커널을 실행하는 VM입니다. 앞으로 만들 Linux 컨테이너는 이 VM의 커널을 공유합니다. 로컬 Windows나 macOS의 커널을 공유하는 구성은 아닙니다.

---

# 2. iwinv에서 가상 서버 선택하기

먼저 관리 콘솔의 가상 서버 메뉴에서 서버 생성을 시작합니다. 공식 가이드의 현재 메뉴 경로는 왼쪽 사이드바에서 **컴퓨트 → 가상 서버 → 생성하기**입니다. 콘솔이 개편되면 표시 이름이 달라질 수 있습니다.

<div align="center">
  <img src="/assets/images/docker/docker_basic/1/iwinv_vm_menu.png" width="35%" height="40%"/>
</div>

## 2.1 실제 선택한 사양

| 항목 | 선택하거나 견적에서 확인한 내용 |
| --- | --- |
| 서비스 | 가상 서버 |
| ZONE | `KR1-Z04` |
| 상품 | `vgna_4_n` |
| CPU | 공유형 4 vCPU |
| 메모리 | 4GB |
| 기본 디스크 | NVMe 50GB |
| 운영체제 | Ubuntu 24.04 LTS, 64bit |
| 견적에 표시된 트래픽 | 20GB/일 |
| 네트워크 포트 | 2.5Gbps |
| 서버 이름 | `Learn Docker` |
| 설명 | `Docker 학습용 서버` |
| 수량 | 1대 |

이 사양은 Docker 기본 실습과 작은 애플리케이션을 실행하기 위해 선택했습니다. 이후 Elasticsearch까지 함께 실행할 때에는 메모리 제한과 데이터 규모를 조절해야 합니다. 4GB 서버를 선택했다고 해서 대규모 금융 데이터 처리나 LLM 자체 실행에도 충분하다는 뜻은 아닙니다.

공유형 vCPU는 물리 코어를 전용으로 할당받는 것과도 다릅니다. 따라서 상품의 자원 사용 정책을 함께 확인해야 합니다. 현재 상품 안내에는 공유형 서버의 vCPU 사용률 제한도 명시되어 있습니다.

## 2.2 KR1-Z04를 선택한 이유

서버를 생성할 당시에는 `KR1-Z01`, `KR1-Z02`에서 원하는 `vgna_4_n` 상품을 선택할 수 없었습니다. 반면 `KR1-Z04`에서는 해당 상품을 선택할 수 있었습니다.

이 때문에 원하는 상품을 생성할 수 있는 `KR1-Z04`를 선택했습니다. 특정 ZONE이 Docker 학습에 필수이거나 더 빠르다고 판단한 것은 아닙니다. 서버 한 대로 실습하는 단계에서는 필요한 사양과 기능을 제공하는지 확인하는 것이 우선이었습니다.

이 글을 따라 하실 때에도 `KR1-Z04`를 꼭 선택하실 필요는 없습니다. 현재 선택 가능한 ZONE에서 사양·가격·방화벽 지원을 확인합니다. 특히 일반 ZONE과 Lite ZONE은 지원 기능이 같다고 가정하지 않는 것이 좋습니다.

## 2.3 Ubuntu와 기본 디스크를 선택한 이유

운영체제는 Ubuntu 24.04 LTS를 선택했습니다. Docker Engine 공식 설치 문서에서 지원하는 Ubuntu 버전이고, 이후 설치 과정을 공식 APT 저장소 방식으로 진행할 수 있기 때문입니다.[^docker-install]

별도의 블록스토리지는 추가하지 않았습니다. 선택한 상품에 이미 기본 디스크가 포함되어 있어서, 초기 Docker 실습 파일과 이미지를 여기에 저장할 수 있습니다.

**클라우드의 추가 블록스토리지를 신청하지 않아도 Docker volume 실습은 가능합니다.** 일반적인 로컬 Docker volume도 Docker 호스트의 저장 공간을 사용할 수 있습니다. 추가 클라우드 디스크와 Docker volume은 서로 다른 개념이라는 점을 기억해야 합니다.

---

# 3. 서버를 생성하기 전에 요금 구조 확인하기

저는 처음에 서버를 생성하면서 월 이용료를 결제할 것으로 생각했습니다. 그런데 iwinv의 해당 가상 서버는 사용에 따라 요금이 산정되는 후불 구조였습니다.

실제 생성 견적에서 확인한 기본 서버 가격은 다음과 같습니다.

| 구분 | 부가세 별도 | 부가세 10%를 포함한 계산 |
| --- | ---: | ---: |
| 일 요금 | 890원 | 979원 |
| 월 요금 | 24,000원 | 26,400원 |

공식 요금 정책에 따르면 일 요금제는 **신청 즉시 하루 요금이 발생하고, 이후 매일 0시를 기준으로 하루 요금이 추가**됩니다. 가상 서버 등 해당 상품을 같은 달에 27일 이상 사용하면 안내된 월 요금이 적용됩니다. 카드 후불 결제는 전월 이용료를 다음 달 1일에 청구하는 방식입니다.[^billing]

즉, 이 상품은 시간당 요금제로 계산하는 것이 아닙니다. 몇 시간만 사용하더라도 일 단위 산정 기준을 적용받습니다.

또한 26,400원이 모든 사용에 대한 무조건적인 총액 상한은 아닙니다. 기본 제공량을 초과한 아웃바운드 트래픽이나 별도로 신청한 유료 자원이 있다면 비용이 추가될 수 있습니다. 저는 생성 견적에 표시된 `20GB/일`과 실제 요금 화면을 기준으로 트래픽 조건을 확인했습니다. 안내 화면마다 월 환산 숫자가 다르게 보인다면, 임의로 같은 조건이라고 해석하지 말고 적용 기준을 확인합니다.

## 서버 전원 종료와 과금의 관계

서버 전원을 끄는 것만으로 과금이 멈추지는 않습니다. iwinv 상품 안내에는 서버를 Power off한 경우에도 정상 요금이 부과된다고 명시되어 있습니다.

| 행동 | 의미 | 서버 이용료가 끝나는가 |
| --- | --- | --- |
| SSH에서 `exit` | 내 접속 세션 종료 | 아니요 |
| 컨테이너 정지 | VM 안의 특정 컨테이너 실행 중지 | 아니요 |
| VM 전원 OFF | VM의 운영체제 실행 중지 | 아니요 |
| VM 삭제·해지 | 해당 가상 서버 서비스 종료 | 해당 서버의 추가 과금 종료 기준이 됨 |

서버를 삭제하더라도 이미 발생한 이용료는 남습니다. 별도로 신청한 블록스토리지나 추가 IP 등의 부가서비스도 각각 정리해야 할 수 있습니다. 학습 종료 후 삭제할 때 확인할 사항은 글 마지막에서 다시 정리합니다.

---

# 4. 상세 설정

서버 생성 화면에서는 보안 설정, 네트워크 할당 방식, NAT Gateway, SSH Key, Script 등의 항목을 만나게 됩니다.

이번 환경을 준비할 때의 설정 기준은 다음과 같습니다.

| 항목 | 설정 기준 | 이유 |
| --- | --- | --- |
| ELCAP 방화벽 | 사용할 정책을 생성하고 서버에 적용 | SSH 접속 출발지를 제한하기 위해서 |
| 네트워크 | 생성 화면의 VPC 방식과 기본 제공 공인 IP를 기준으로 확인 | 공인 IP로 SSH 접속할 수 있는 구성을 확보하기 위해서 |
| NAT Gateway | 추가 연결하지 않음 | 이번 단일 VM 실습에서 별도 서비스가 필요하지 않았음 |
| 추가 블록스토리지 | 신청하지 않음 | 기본 디스크로 초기 실습 진행 |
| SSH Key | PC에서 만든 공개 키 등록 후 선택 | Windows PC에서 키 인증으로 접속하기 위해서 |
| Script | 사용하지 않음 | 초기 설치를 직접 수행하고 결과를 확인하기 위해서 |

## 4.1 네트워크 부가 기능

VPC 방식에서는 VM의 사설 IP와 외부 접속용 공인 IP가 구분될 수 있습니다. 인터넷에 있는 PC에서는 콘솔에 표시된 **공인 IP**로 접속하면 됩니다.

여기서 NAT Gateway를 추가하지 않았다는 말은, iwinv가 제공하는 네트워크 내부에 주소 변환이 전혀 없다는 뜻은 아닙니다. 이번 구성에서 별도의 NAT Gateway 상품을 신청하지 않았다는 의미입니다.

Script 항목은 초기 작업을 자동화할 명령이 준비되어 있을 때 활용할 수 있습니다. 이번에는 Docker 설치 단계 자체를 이해하고 결과를 확인하는 것이 목적이라 비워 두었습니다.

## 4.2 ELCAP 방화벽 설정하기

공인 IP가 있는 서버에는 외부에서 접근을 시도할 수 있습니다. 이번 환경에서는 ELCAP 방화벽을 이용해 필요한 연결을 허용했습니다.

ELCAP이 Docker 실행에 꼭 필요한 것은 아닙니다. 다만 이번 실습에서는 iwinv 콘솔에서 접속 출발지와 포트를 관리할 수 있어서 사용했습니다. 공식 안내에 따르면 ELCAP은 기본적으로 인바운드와 아웃바운드를 차단하므로, 두 방향의 규칙을 각각 확인해야 합니다. 다음은 ELCAP 방화벽 설정 창입니다.

<div align="center">
  <img src="/assets/images/docker/docker_basic/1/ELCAP_settings.png" width="55%" height="40%"/>
</div>

### 4.2.1 이름과 ICMP 설정

| 항목 | 값 |
| --- | --- |
| 이름 | `learn-docker-fw` |
| ICMP 허용 | 예 |
| 설명 | Docker 학습용 서버의 접근 정책임을 알 수 있는 메모 |

ICMP 허용은 `ping` 같은 연결 확인과 관련된 설정입니다. 이것을 허용한다고 SSH나 웹 애플리케이션 포트까지 자동으로 열리는 것은 아닙니다.

### 4.2.2 Inbound: 내 접속 IP에서 SSH 허용

Inbound는 외부에서 서버로 들어오는 연결을 뜻합니다. 초기 원격 접속에 필요한 항목은 SSH입니다.

| 서비스 | 프로토콜 | 목적지 포트 | Source |
| --- | --- | ---: | --- |
| SSH | TCP | 22 | 현재 접속할 장소의 공인 IPv4 |

콘솔에서 **Inbound Rule 추가 → SSH → 내 아이피**를 선택합니다. 표시된 IP가 현재 사용하는 접속 환경의 공인 IP인지 확인하면 됩니다. 직접 CIDR로 지정하는 경우에는 IPv4 주소 하나를 `/32`로 나타낼 수 있습니다.

여기서 입력하는 것은 **서버의 IP가 아니라 접속하는 쪽의 공인 IP**입니다. 집 공유기 내부 주소인 `192.168.x.x`를 외부 SSH 허용 주소로 넣는 것도 목적에 맞지 않습니다.

`내 아이피`는 지금 콘솔에 접속한 네트워크의 주소를 규칙에 넣어 주는 편의 기능입니다. 노트북을 다른 장소로 가져갔을 때 새 IP를 자동으로 따라가 주는 기능은 아닙니다.[^elcap-create]

### 4.2.3 Outbound: 패키지와 이미지 다운로드에 필요한 통신

Outbound는 서버에서 외부로 나가는 연결을 뜻합니다. Ubuntu 패키지 저장소와 Docker 저장소에 접속하려면 이 방향의 통신도 필요합니다.

아래 표는 이번 학습 환경을 재현할 때 사용할 규칙입니다. 최종 규칙 화면 전체를 그대로 옮긴 것은 아니고, 필요한 통신을 기준으로 설정 항목을 정리했습니다.

| 용도 | 프로토콜 | 목적지 포트 | Destination |
| --- | --- | ---: | --- |
| DNS | UDP | 53 | `0.0.0.0/0` |
| DNS의 TCP 통신 | TCP | 53 | `0.0.0.0/0` |
| HTTP 패키지 저장소 등 | TCP | 80 | `0.0.0.0/0` |
| HTTPS 저장소·이미지 다운로드 등 | TCP | 443 | `0.0.0.0/0` |
| NTP 시간 동기화 | UDP | 123 | `0.0.0.0/0` |

`0.0.0.0/0`은 모든 IPv4 목적지를 뜻합니다. 이 표에서는 **지정한 프로토콜과 목적지 포트로 나가는 통신**을 허용하고 있습니다. 모든 인바운드를 허용한다는 뜻은 아닙니다.

iwinv 공식 안내에서도 패키지 다운로드에 HTTP·HTTPS와 DNS 통신이 필요하다고 설명하고 있습니다.[^elcap-policy] DNS는 UDP뿐 아니라 TCP도 고려했습니다.[^dns] 시간 동기화 규칙을 추가할 때에는 기본 Rule의 `Timeserver / TCP 37`과 `NTP / UDP 123`을 구분합니다.[^ntp]

Linux 기본 Rule을 눌러 항목을 추가했다면 실제 포트 목록을 확인하고 필요한 규칙으로 조정합니다. 이후 다른 외부 서비스를 사용한다면 그 서비스가 요구하는 통신을 추가로 검토하면 됩니다.

설정을 마친 뒤에는 **생성할 VM에 `learn-docker-fw`가 선택되어 적용되는지** 확인합니다. 방화벽 정책을 만드는 것과 서버에 적용하는 것은 구분해서 확인해야 합니다.

아래 이미지는 ELCAP의 Inbound 및 Outbound 세팅을 완료한 후에 대한 이미지입니다.

<div align="center">
  <img src="/assets/images/docker/docker_basic/1/elcap_inbound_settings.png" width="55%" height="40%"/>
  <figcaption>ELCAP Inbound 세팅</figcaption>
</div>

<br>

<div align="center">
  <img src="/assets/images/docker/docker_basic/1/elcap_outbound_settings.png" width="55%" height="40%"/>
  <figcaption>ELCAP Outbound 세팅</figcaption>
</div>

## 4.3 Windows PC에서 SSH 키 준비하기

SSH는 원격 서버의 터미널에 접속하기 위한 방법입니다. 인증에는 서버 계정 비밀번호를 사용할 수도 있고, 공개 키와 개인 키로 이루어진 키 쌍을 사용할 수도 있습니다.

이번에는 Windows PC에서 SSH 키를 준비해 서버 생성 시 등록했습니다. 다음 명령은 **원격 Ubuntu가 아니라 Windows PowerShell**에서 실행합니다.

### 4.3.1 SSH 클라이언트 확인

```powershell
ssh -V
```

OpenSSH 버전이 표시되면 SSH 클라이언트를 실행할 수 있는 상태입니다. 명령을 찾을 수 없다면 Windows의 선택적 기능에서 OpenSSH 클라이언트 설치 여부를 확인합니다. 원격 Linux에 접속하는 용도이므로 Windows에 SSH 서버를 설치할 필요는 없습니다.

### 4.3.2 키 파일 생성

먼저 키를 저장할 디렉터리를 준비하고, 학습 서버용 파일 이름을 지정합니다.

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.ssh" | Out-Null
ssh-keygen -t ed25519 -C "iwinv-learn-docker-pc" -f "$env:USERPROFILE\.ssh\iwinv_learn_docker"
```

| 요소 | 의미 |
| --- | --- |
| `$env:USERPROFILE` | 현재 Windows 사용자의 홈 디렉터리 |
| `New-Item -ItemType Directory` | 디렉터리 준비 |
| `-Force` | 디렉터리가 이미 있어도 해당 준비 명령을 수행하도록 지정 |
| `Out-Null` | 디렉터리 생성 명령의 일반 출력을 숨김 |
| `ssh-keygen` | SSH 키 쌍 생성 도구 |
| `-t ed25519` | 사용할 키 알고리즘 지정 |
| `-C` | 키를 구분하기 위한 설명 지정 |
| `-f` | 생성할 개인 키의 저장 경로 지정 |

같은 경로에 기존 키가 있어 덮어쓰기 여부를 묻는다면, 덮어쓰지 말고 다른 파일 이름을 사용합니다. 이어서 나오는 passphrase 입력은 **개인 키 파일을 보호하는 암호**를 설정하는 과정입니다.[^ssh-key]

생성되는 두 파일은 역할이 다릅니다.

| 파일 | 역할 | iwinv 등록 여부 |
| --- | --- | --- |
| `iwinv_learn_docker` | 개인 키 | 등록하지 않음. 로컬에서 보호 |
| `iwinv_learn_docker.pub` | 공개 키 | 이 파일의 내용을 등록 |

다음 명령으로 공개 키의 내용을 확인합니다.

```powershell
Get-Content "$env:USERPROFILE\.ssh\iwinv_learn_docker.pub"
```

출력에서 `ssh-ed25519`로 시작하는 한 줄을 복사합니다. 개인 키 파일이나 passphrase를 콘솔의 공개 키 입력란에 넣으면 안 됩니다.

### 4.3.3 iwinv에 공개 키 등록

iwinv에 VM을 생성하면 등록한 이메일로 계정명과 접속 비밀번호를 주기 때문에 저는 개인적으로 공개 키 등록을 하지 않아도 생각은 하지만 혹시 몰라 등록 과정을 정리해 보았습니다.

SSH Key 관리 화면에서 생성 버튼을 누르면 **SSH KEY 등록** 창이 표시됩니다. 이 창에는 앞에서 준비한 공개 키를 입력하면 됩니다.

| 입력 항목 | 입력 내용 |
| --- | --- |
| Key 이름 | `learn-docker-pc` |
| SSH Key | `.pub` 파일에서 읽은 공개 키 한 줄 |

등록을 마치면 서버 생성 화면의 SSH Key 항목에서 해당 키를 선택합니다. 현재 공식 가이드의 SSH Key 관리 경로는 **내 정보 → 인증 관리 → SSH Key 관리**입니다.

다음은 `SSH Key 관리`에서 `생성하기` 버튼을 누르면 나오는 화면입니다.

<div align="center">
  <img src="/assets/images/docker/docker_basic/1/sshkey_screen.png" width="55%" height="40%"/>
</div>

### 4.3.4 서버 비밀번호와 키 passphrase의 차이

| 인증 정보 | 쓰이는 곳 |
| --- | --- |
| 서버 계정 비밀번호 | 원격 서버에 계정 비밀번호로 인증할 때 |
| 개인 키 passphrase | 로컬의 개인 키를 사용할 수 있도록 해제할 때 |

키 인증을 사용하더라도 passphrase를 입력할 수 있습니다. 따라서 접속할 때 암호를 입력했다는 사실만으로 서버 비밀번호 인증을 사용했다고 판단해서는 안 됩니다.

키를 사용하면 비밀번호 추측에 의존하는 인증을 줄이고, 접속 장비별로 인증 수단을 관리할 수 있습니다. 물론 개인 키를 안전하게 보관하는 것이 전제입니다.

---

### 4.3.5 Windows PowerShell에서 키 인증으로 접속

```powershell
ssh -i "$env:USERPROFILE\.ssh\iwinv_learn_docker" root@203.0.113.10
```

| 부분 | 의미 |
| --- | --- |
| `ssh` | SSH 클라이언트 실행 |
| `-i 경로` | 인증에 사용할 개인 키 파일 지정 |
| `root` | 원격 서버에 로그인할 계정 |
| `@` 뒤 주소 | 접속할 서버의 공인 IP |

SSH 기본 포트는 22번입니다. 다른 포트를 사용하는 환경에서는 `ssh -p 포트번호 ...`로 지정할 수 있지만, 이번에는 기본 포트를 사용했습니다.

처음 접속하는 서버에서는 호스트 키 확인 메시지가 나올 수 있습니다. 여기서 확인하는 키는 앞에서 만든 사용자 인증용 키와 다릅니다. 서버의 신원을 확인하기 위한 키입니다. 처음 연결할 때에는 신뢰할 수 있는 별도 경로로 서버의 지문을 확인한 뒤 수락합니다. 이미 접속하던 서버의 지문이 바뀌었다면 재설치 등의 이유가 있는지 먼저 확인해야 합니다.

---

# 5. 최종 견적 확인 후 서버 생성

서버를 생성하기 직전에는 화면에서 다음 항목을 다시 확인했습니다.

| 확인 항목 | 이 실습에서 확인한 내용 |
| --- | --- |
| ZONE와 상품 | `KR1-Z04`, `vgna_4_n` |
| 운영체제 | Ubuntu 24.04 LTS 64bit |
| 기본 자원 | 4 vCPU, RAM 4GB, NVMe 50GB |
| 방화벽 | `learn-docker-fw` |
| SSH Key | `learn-docker-pc` |
| Script | 사용 안 함 |
| 서버 수량 | 1대 |
| 기본 이용료 | 890원/일, 24,000원/월, 부가세 별도 |

생성 시 별도의 월 요금 결제 창이 나오지 않더라도 무료로 사용을 시작하는 것은 아닙니다. 서버 생성과 함께 일 요금이 발생한다는 점을 확인하고 진행합니다.

---

# 6. 공인 IP와 계정 확인 후 SSH 접속

서버가 운영 중 상태가 되면 관리 콘솔에서 공인 IP를 확인합니다. 접속 계정과 비밀번호는 서버 신청 후 받은 안내 이메일에서 찾을 수 있었습니다. 공식 생성 가이드에도 이메일로 IP·계정·비밀번호를 안내한다고 설명되어 있습니다.

아래의 `203.0.113.10`은 문서용 예시 주소입니다. **실제 연결 가능한 주소가 아니므로 본인 서버의 공인 IP로 바꿔 실행합니다.** 접속 계정도 안내받은 값을 사용하면 됩니다. 이번 실습에서 확인한 계정은 `root`였습니다.

# 6.1 외부에서 노트북으로 접속할 때

학습 도중 외부에서 MacBook으로 접속할 일이 있었습니다. 이때에는 두 가지를 구분해서 확인했습니다.

1. **접속 경로 허용:** 현재 장소의 공인 IP가 ELCAP의 SSH Inbound 규칙에 허용되어 있는지 확인합니다.
2. **계정 인증:** 이 Mac에서 사용할 키가 있는지, 또는 서버가 비밀번호 인증을 허용하는지 확인합니다.

기존 방화벽 정책의 SSH 허용 목록에 외부 장소의 현재 공인 IP를 추가하면 됩니다. 집에서도 계속 접속할 예정이라면 집 IP 규칙은 유지하고 별도의 규칙으로 추가할 수 있습니다. 장소를 옮길 때마다 모든 IP를 허용하는 방식으로 바꿀 필요는 없습니다.

당시 MacBook에는 SSH 키를 준비하지 않았습니다. 서버가 비밀번호 인증을 허용하고 있어서 Mac 터미널에서 다음 형태로 접속했습니다.

```bash
ssh root@203.0.113.10
```

서버 계정 비밀번호를 묻는 메시지가 나오면 비밀번호를 입력하면 됩니다. 입력 중 문자가 보이지 않는 것은 일반적인 비밀번호 입력 동작입니다. 비밀번호 인증도 SSH의 암호화된 연결을 통해 진행됩니다.[^ssh-manual]

비밀번호를 알고 있어도 방화벽에서 차단하면 접속할 수 없습니다. 반대로 방화벽을 통과하더라도 인증에 실패하면 로그인할 수 없습니다. 이 두 단계를 나눠서 생각하면 접속 문제의 원인을 좁히기 쉽습니다.

---

# 7. Ubuntu VM의 상태와 자원 확인

Docker를 설치하기 전에 원하는 서버에 접속했는지, 운영체제와 자원이 예상과 맞는지 확인합니다. 아래부터는 별도 표시가 없는 한 **SSH로 접속한 Ubuntu VM**에서 명령을 실행합니다.

## 7.1 계정과 운영체제

```bash
whoami
cat /etc/os-release
```

실제로 확인한 주요 값은 다음과 같습니다.

```text
root

PRETTY_NAME="Ubuntu 24.04.4 LTS"
VERSION_ID="24.04"
VERSION_CODENAME=noble
```

`whoami`는 현재 명령을 실행하는 계정을 확인하는 명령입니다. `/etc/os-release`는 운영체제 식별 정보가 들어 있는 파일이고, `cat`으로 내용을 읽을 수 있습니다.

서버 생성 시 선택한 이름은 Ubuntu 24.04 LTS였고, 실제 배포 이미지에서는 세부 버전이 24.04.4로 표시되었습니다. 설치 시점에 따라 세부 버전은 달라질 수 있습니다.

## 7.2 메모리·디스크·CPU

```bash
free -h
df -h
nproc
```

| 명령 | 확인 목적 | 실제 확인한 주요 결과 |
| --- | --- | --- |
| `free -h` | 메모리와 swap 상태 | 메모리 약 3.8Gi, available 약 3.4Gi, swap 0B |
| `df -h` | 파일시스템별 디스크 사용량 | `/` 파일시스템 약 48G, 사용 약 3.2G, 여유 약 45G |
| `nproc` | 현재 프로세스에서 사용 가능한 처리 장치 수 | 4 |

`-h`는 사람이 읽기 쉬운 단위로 표시하는 옵션입니다. 상품 화면의 용량과 OS에서 보이는 숫자는 단위와 시스템 사용분 등 때문에 그대로 일치하지 않을 수 있습니다. 여기서는 숫자가 정확히 같은지보다 실습에 필요한 자원과 여유 공간이 있는지 확인했습니다.

## 7.3 Docker 설치 여부

```bash
docker --version
```

처음에는 `Command 'docker' not found`라는 안내가 표시되었습니다. 새 VM에 Docker CLI가 아직 설치되지 않은 상태였습니다.

Ubuntu가 설치 후보로 `docker.io`나 다른 패키지를 보여 주기도 합니다. 이번에는 **Docker 공식 저장소에서 배포하는 패키지**를 설치하는 경로를 선택했습니다.

---

# 8. Docker 공식 APT 저장소로 설치하기

설치는 Docker 공식 문서의 Ubuntu용 **Install using the apt repository** 절차를 기준으로 진행합니다. 아래 명령은 새로 만든 Ubuntu 24.04 VM에 `root` 계정으로 접속한 상황에 맞춰 정리했습니다.

이미 `root`로 접속한 상태라 아래 명령에서는 `sudo`를 생략했습니다. 일반 계정으로 따라 하신다면 관리자 권한이 있는지 확인하고, 관리자 권한이 필요한 단계는 공식 문서의 `sudo` 형태로 실행합니다. 특히 셸의 `>` 리다이렉션은 앞 명령에 `sudo`만 붙인다고 관리자 권한으로 실행되는 것은 아니라는 점을 기억해야 합니다.

기존에 Docker나 `containerd`, `runc`를 사용하는 서버라면, 공식 문서의 충돌 패키지 확인·제거 절차와 현재 서비스에 미치는 영향을 먼저 확인해야 합니다. 이번 실습에서는 Docker가 설치되지 않은 신규 VM을 사용했습니다.

## 8.1 APT 패키지 목록 갱신

```bash
apt update
```

APT는 Ubuntu에서 소프트웨어 패키지를 설치하고 관리하는 도구입니다. `apt update`는 등록된 저장소에서 **설치 가능한 패키지 목록과 버전 정보**를 가져옵니다.[^apt]

실습에서는 Ubuntu 저장소 정보가 내려오고 `Reading package lists... Done`이 출력되었습니다. 업그레이드 가능한 패키지가 있다는 안내도 표시되었습니다.

다만 이 명령을 실행했다고 기존 패키지 전체가 새 버전으로 설치된 것은 아닙니다. `update`는 목록 갱신, `upgrade`는 설치된 패키지의 실제 갱신이라는 차이가 있습니다. 따라서 이번 `apt update` 결과를 전체 OS 업데이트가 완료되었다는 뜻으로 해석하지는 않습니다.

## 8.2 HTTPS 접근과 다운로드에 필요한 도구

```bash
apt install -y ca-certificates curl
```

| 항목 | 역할 |
| --- | --- |
| `apt install` | 지정한 패키지 설치 |
| `-y` | 설치 확인 질문에 자동으로 동의 |
| `ca-certificates` | HTTPS 서버 인증서 검증에 사용하는 CA 인증서 모음 |
| `curl` | URL을 통해 데이터를 받아오는 명령행 도구 |

`-y`는 설치할 패키지를 확인한 상황에서 사용하는 편의 옵션입니다. 설치 변경 사항을 직접 확인하고 싶다면 `-y`를 생략하고, APT의 안내를 읽은 뒤 진행하셔도 됩니다.

## 8.3 Docker 저장소의 서명 검증 키 등록

```bash
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
```

이 단계에서는 Docker 저장소에서 받은 패키지 정보를 검증하는 데 사용할 공개 키를 준비합니다. 앞에서 서버 로그인에 사용한 SSH 키와는 용도가 다릅니다.

| 명령 또는 옵션 | 의미 |
| --- | --- |
| `install -d` | 파일 설치 도구를 이용해 디렉터리 생성 |
| `-m 0755` | 소유자는 읽기·쓰기·접근, 나머지는 읽기·접근 가능한 디렉터리 권한 지정 |
| `curl -f` | HTTP 오류 응답을 실패로 처리 |
| `curl -s` | 진행률 등 일반 출력을 숨김 |
| `curl -S` | `-s` 사용 중에도 오류 메시지를 표시 |
| `curl -L` | HTTP 리다이렉션을 따라감 |
| `curl -o 경로` | 받은 내용을 지정한 파일에 저장 |
| `chmod a+r` | 모든 사용자에게 파일 읽기 권한을 추가 |

`-fsSL`은 네 개의 짧은 옵션을 묶어 쓴 것입니다.[^curl] 이 명령에서 내려받는 파일은 공개 서명 검증 키입니다. APT가 이 파일을 읽을 수 있도록 권한도 설정합니다.

## 8.4 Docker 패키지 저장소 등록

다음 블록을 Ubuntu 셸에 한 번에 입력합니다.

```bash
cat > /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
```

`cat > 파일 <<EOF`는 `EOF`가 나올 때까지의 여러 줄을 해당 파일에 기록하는 셸 문법입니다. `>`는 같은 경로에 파일이 이미 있으면 그 내용을 덮어씁니다. 이 블록은 새 VM에서 저장소를 처음 등록하는 상황을 기준으로 작성했습니다.

| 설정 | 의미 |
| --- | --- |
| `Types: deb` | 바이너리 패키지 저장소 |
| `URIs` | 패키지 저장소 주소 |
| `Suites` | 현재 Ubuntu 배포판의 코드명. 이 환경에서는 `noble` |
| `Components: stable` | 안정 버전 채널 |
| `Architectures` | 패키지를 설치할 CPU 아키텍처. 이 환경에서는 `amd64` |
| `Signed-By` | 저장소 서명 검증에 사용할 키 파일 |

`$(...)` 부분은 안쪽 명령의 출력으로 바뀝니다. `/etc/os-release`를 읽어 배포판 코드명을 구하고, `dpkg --print-architecture`로 패키지 아키텍처를 확인합니다. 따라서 예시의 `noble`, `amd64`를 모든 서버에 그대로 고정하는 방식은 아닙니다.

저장소를 추가했으니 패키지 목록을 다시 갱신합니다.

```bash
apt update
```

실습에서는 출력에 다음 Docker 저장소 정보가 포함된 것을 확인했습니다. 아래에서는 전송량과 줄 번호를 생략했습니다.

```text
https://download.docker.com/linux/ubuntu noble InRelease
https://download.docker.com/linux/ubuntu noble/stable amd64 Packages
```

이 결과는 APT가 Docker 저장소의 패키지 정보를 가져왔다는 뜻입니다. 아직 Docker Engine 설치가 끝난 것은 아니니, 이어서 실제 패키지를 설치합니다.

## 8.5 Docker Engine과 필요한 플러그인 설치

```bash
apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

| 패키지 | 이 학습에서의 역할 |
| --- | --- |
| `docker-ce` | Docker Engine 설치 |
| `docker-ce-cli` | `docker` 명령행 클라이언트 설치 |
| `containerd.io` | 컨테이너 실행을 뒷받침하는 런타임 구성 요소 설치 |
| `docker-buildx-plugin` | 이미지 빌드에 사용하는 Buildx 플러그인 설치 |
| `docker-compose-plugin` | 여러 서비스 구성을 다룰 Compose 플러그인 설치 |

현재 Docker 빌드에서는 Buildx와 BuildKit이 사용됩니다. 지금은 이미지 빌드에 필요한 도구를 함께 설치한다는 점까지만 이해하시면 됩니다. 내부 실행 구조까지 깊게 다루지는 않습니다.

Compose도 나중에 FastAPI와 Elasticsearch를 함께 실행할 때 사용할 수 있도록 설치합니다. 플러그인 형태로 설치한 Compose는 **`docker compose`** 명령으로 사용할 수 있습니다.

# 9. 설치 결과 확인하기

## 9.1 CLI와 Engine 확인

```bash
docker version
```

실제 출력에서 확인한 버전은 다음과 같습니다. 전체 출력 중 주요 값만 정리했습니다.

```text
Client: Docker Engine - Community
 Version: 29.9.3

Server: Docker Engine - Community
 Engine:
  Version: 29.9.3
```

`docker --version`은 CLI 버전을 간단히 확인할 때 사용할 수 있습니다. 반면 `docker version`은 Client와 Server 정보를 함께 보여 주기 때문에, CLI가 Engine과 통신하는 상태도 확인할 수 있습니다.

이 구성에서는 Client와 Server가 모두 원격 Ubuntu VM에 있습니다. PowerShell 자체가 Docker의 Client 역할을 하는 것은 아닙니다. PowerShell에서 SSH로 접속한 뒤, Ubuntu에 설치된 Docker CLI를 실행하고 있는 것입니다.

## 9.2 Compose 확인

```bash
docker compose version
```

실제 출력은 다음과 같습니다.

```text
Docker Compose version v5.7.0
```

버전 번호는 설치 시점에 따라 달라질 수 있습니다. 이 글의 번호와 정확히 같아야 설치에 성공한 것은 아닙니다. 설치한 프로그램의 버전 정보가 정상적으로 표시되는지 확인합니다.

## 9.3 Engine 연결에 문제가 있을 때의 추가 확인

아래는 Engine 연결에 문제가 있을 때 사용할 수 있는 추가 확인 명령입니다. 앞에서 제시한 실제 버전 출력과는 구분해서 살펴봅니다.

```bash
systemctl status docker --no-pager
```

`systemctl`은 시스템 서비스 상태를 관리하는 명령입니다. `--no-pager`는 결과를 별도의 페이지 보기 화면으로 열지 않고 출력하도록 합니다. 서비스 상태가 `active (running)`인지, 오류가 표시되는지 확인합니다.

설치는 되었지만 서비스가 시작되지 않았다면, 다음 명령으로 시작한 뒤 다시 확인할 수 있습니다.

```bash
systemctl start docker
docker version
```

일반 계정에서 Docker 소켓 권한 오류가 발생한다면 서비스가 중지된 문제와 구분해서 살펴봐야 합니다. 이번 실습은 `root` 접속 상태였고, 일반 계정 권한 구성은 따로 진행하지 않았습니다. 특히 `docker` 그룹에 사용자를 추가하면 root 수준의 권한이 부여되므로, 단순히 `sudo` 입력을 줄이는 설정으로만 생각해서는 안 됩니다.

# 10. hello-world로 실제 컨테이너 실행 확인

이제 버전 확인에 이어, 이미지를 내려받아 컨테이너를 실제로 실행합니다.

```bash
docker run hello-world
```

처음에는 로컬 이미지가 없다는 안내가 나왔습니다. 이후 이미지가 다운로드되고 성공 메시지가 출력되었습니다.

```text
Unable to find image 'hello-world:latest' locally
...
Hello from Docker!
```

`...`는 다운로드 진행 로그를 생략한 표시입니다.

이 실행을 통해 다음 항목을 확인할 수 있었습니다.

1. Docker CLI가 Engine에 실행을 요청할 수 있습니다.
2. VM에서 레지스트리에 접근해 필요한 이미지를 받을 수 있습니다.
3. 이미지로 컨테이너를 만들고 프로그램을 실행할 수 있습니다.
4. 프로그램의 출력을 현재 터미널에서 볼 수 있습니다.

여기까지는 Docker 설치와 기본 실행 경로를 확인한 결과입니다. FastAPI의 외부 접속, 컨테이너 간 통신, 데이터 영속성은 이후 실습에서 따로 확인해야 합니다.

## 10.1 이미지와 컨테이너를 따로 조회

```bash
docker images
docker ps
docker ps -a
```

실제로 확인한 결과는 다음과 같습니다.

| 명령 | 결과 | 해석 |
| --- | --- | --- |
| `docker images` | `hello-world` 이미지가 존재 | 내려받은 이미지가 VM에 남아 있음 |
| `docker ps` | 실행 중인 컨테이너 목록이 비어 있음 | 현재 계속 실행 중인 프로그램은 없음 |
| `docker ps -a` | `hello-world` 컨테이너가 `Exited (0)` | 프로그램이 정상적으로 실행을 마치고 종료됨 |

`docker ps`는 기본적으로 실행 중인 컨테이너를 보여 줍니다. 여기에 `-a`를 붙이면 종료된 것을 포함한 모든 컨테이너를 볼 수 있습니다.

`hello-world`는 메시지를 출력하고 종료하는 프로그램입니다. 따라서 `docker ps`에 나타나지 않는다고 설치가 실패한 것은 아닙니다. 이번 실습에서는 `Exited (0)`과 성공 메시지를 함께 확인했습니다.

이 결과를 통해 **이미지가 존재하는 것**, **컨테이너가 존재하는 것**, **컨테이너가 실행 중인 것**을 구분할 수 있었습니다. 이후 Docker 기본 원리를 학습하면서 이 차이를 자세히 다룹니다.

# 11. 접속과 설치 문제의 확인 순서

아래 표는 같은 환경을 준비하면서 문제가 생겼을 때 참고할 확인 순서입니다. 여기에 적힌 오류를 모두 실제로 겪었다는 뜻은 아닙니다.

| 증상 | 먼저 확인할 항목 |
| --- | --- |
| 외부에서 SSH 접속 시간이 초과됨 | 서버 운영 상태, 공인 IP, 현재 접속 장소의 IP가 방화벽 TCP 22에 허용되어 있는지 |
| `Permission denied` | 계정 이름, 개인 키 경로, 등록된 공개 키, 서버의 인증 허용 방식 |
| 개인 키 파일을 찾을 수 없음 | 명령을 입력한 컴퓨터와 실제 키 파일 위치가 일치하는지 |
| `apt update`에서 이름 해석 실패 | DNS 설정과 Outbound DNS 규칙 |
| 저장소나 이미지 다운로드 실패 | Outbound HTTP·HTTPS, 오류에 표시된 주소, 인증서·시각·레지스트리 제한 등 구체적인 메시지 |
| `docker: command not found` | 설치 명령이 성공했는지, 원격 Ubuntu 셸에서 실행 중인지 |
| Engine 연결 실패 | Docker 서비스 상태와 실행 계정의 권한 |
| `hello-world` 후 `docker ps`가 비어 있음 | `docker ps -a`에서 정상 종료 상태인지 |

연결에 실패했다고 바로 방화벽 문제로 단정할 필요는 없습니다. 네트워크에 도달할 수 있는지, 계정 인증을 통과했는지, 프로그램이 정상적으로 실행 중인지 차례로 확인합니다.

# 12. 학습 종료 시 서버와 비용 정리

실습을 잠시 마치고 SSH 접속만 종료하려면 다음 명령을 사용합니다.

```bash
exit
```

이 명령은 원격 셸을 종료하고 로컬 터미널로 돌아오는 동작입니다. VM을 삭제하는 것은 아니므로 이용료는 계속 발생합니다.

Docker 선행학습을 마치고 더 이상 서버가 필요하지 않다면 다음 순서로 정리할 계획입니다.

1. 직접 작성한 코드, Dockerfile, Compose 파일과 필요한 데이터를 VM 밖에 보관합니다.
2. 보관한 파일을 실제로 열 수 있는지 확인합니다.
3. 관리 콘솔에서 대상 VM을 확인하고 서버 삭제·해지를 진행합니다.
4. 별도로 신청한 부가서비스가 있다면 각각 유지할지 삭제할지 확인합니다.
5. 서버 목록과 실시간 요금 정보를 확인합니다.

VM을 삭제하면 내부 디스크에만 있는 실습 파일을 잃을 수 있습니다. iwinv의 서버 삭제 안내에서도 복구와 부가서비스 정리를 별도로 주의하도록 설명하고 있습니다.[^server-delete]

앞으로 Docker volume으로 데이터를 보관하더라도, 그 저장 공간이 해당 VM 내부 디스크에만 있다면 **VM 자체를 삭제하는 상황에 대한 백업은 되지 않습니다**. 컨테이너 삭제에 대한 데이터 보존과 VM 삭제에 대비한 백업은 구분합니다.[^docker-volumes]

# 13. 준비 결과 확인

이번 과정에서 실제로 확인한 내용을 정리하면 다음과 같습니다.

| 확인 항목 | 결과 |
| --- | --- |
| iwinv 가상 서버 생성 | Ubuntu VM 생성 완료 |
| Windows PC에서 SSH 접속 | 등록한 키를 사용해 접속 확인 |
| 외부 MacBook에서 SSH 접속 | 접속 장소의 방화벽 규칙을 조정하고 비밀번호 인증으로 접속 확인 |
| OS와 자원 | Ubuntu 24.04 계열, 4 vCPU, 약 4GB 메모리 확인 |
| Docker 공식 APT 저장소 | 저장소 패키지 정보 수신 확인 |
| Docker Engine | Client·Server 버전 출력 확인 |
| Docker Compose | 버전 출력 확인 |
| 컨테이너 실행 | `hello-world` 성공 메시지와 정상 종료 상태 확인 |

원격 VM을 마련하면서 서버 사양뿐 아니라 방화벽, 인증 방식, 비용이 발생하는 기준까지 함께 확인했습니다. 이렇게 환경을 준비해 두니 로컬 장비의 제약과 분리해서 Docker 실습을 진행할 수 있게 되었습니다.

# 참고한 공식 문서

아래 링크에서 각 설정과 명령의 공식 설명을 다시 확인할 수 있습니다. 필요한 항목을 찾아볼 때 참고할 수 있으며, 모든 문서를 처음부터 끝까지 읽는 것을 전제로 하지는 않습니다.

[^server-create]: [iwinv — 서버 생성](https://docs.iwinv.kr/service/compute/virtual-machine/vm-guide/server-create/): 생성 항목과 접속 정보 안내.
[^server-product]: [iwinv — 가상 서버 상품 및 이용 안내](https://www.iwinv.kr/server/server): 상품 사양, 공유형 정책, Power off 상태 과금, ZONE별 지원 기능. 본문의 실제 선택값은 생성 당시 견적을 기준으로 정리했습니다.
[^billing]: [iwinv — 서비스 요금 정책](https://docs.iwinv.kr/docs/billing/iwinv_price_policy/): 일·월 요금 산정, 후불 결제, 트래픽 정책.
[^server-delete]: [iwinv — 서버 삭제·해지](https://docs.iwinv.kr/service/compute/virtual-machine/vm-guide/server-delete/): 삭제와 부가서비스 정리 시 주의사항.
[^network]: [iwinv — 네트워크 연결방식](https://docs.iwinv.kr/docs/quick-start/providing-network-connectivity/): VPC와 Direct IP 방식.
[^elcap-policy]: [iwinv — ELCAP 방화벽 관리](https://docs.iwinv.kr/service/security/firewalld/elcap/elcap-guide/manage-port/): 기본 정책과 Inbound·Outbound 개념.
[^elcap-create]: [iwinv — ELCAP 방화벽 생성](https://docs.iwinv.kr/service/security/firewalld/elcap/elcap-guide/create-elcap/): 규칙 입력, 내 IP, 정책 적용과 수정.
[^ssh-key]: [iwinv — SSH Key](https://docs.iwinv.kr/docs/authentication-key/generate-ssh%20keys-and-register-servers/): 키 생성과 공개 키 등록.
[^windows-openssh]: [Microsoft — Get started with OpenSSH for Windows](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse): Windows의 OpenSSH 클라이언트.
[^windows-key]: [Microsoft — Key-based authentication in OpenSSH for Windows](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_keymanagement): 공개 키·개인 키·passphrase.
[^ssh-manual]: [OpenSSH — ssh(1)](https://man.openbsd.org/ssh): 원격 접속, 인증, `-i`, `-p`와 호스트 키 확인.
[^docker-install]: [Docker — Install Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/): 지원 OS, 충돌 패키지, APT 저장소를 이용한 설치와 확인.
[^apt]: [Ubuntu — apt(8)](https://manpages.ubuntu.com/manpages/noble/man8/apt.8.html): 패키지 목록 갱신과 설치.
[^apt-sources]: [Ubuntu — sources.list(5)](https://manpages.ubuntu.com/manpages/noble/man5/sources.list.5.html): APT 저장소 파일의 항목.
[^curl]: [curl — Command line options](https://curl.se/docs/manpage.html): 다운로드 명령에 사용한 옵션.
[^build]: [Docker — Docker Build overview](https://docs.docker.com/build/concepts/overview/): Buildx와 BuildKit의 역할.
[^compose]: [Docker — Install the Docker Compose plugin](https://docs.docker.com/compose/install/linux/): Compose 플러그인과 버전 확인.
[^docker-version]: [Docker — docker version](https://docs.docker.com/reference/cli/docker/version/): Client·Server 정보와 `--version`의 차이.
[^docker-postinstall]: [Docker — Linux post-installation steps](https://docs.docker.com/engine/install/linux-postinstall/): 일반 사용자 권한과 `docker` 그룹의 의미.
[^docker-ps]: [Docker — docker container ls](https://docs.docker.com/reference/cli/docker/container/ls/): 실행 중인 컨테이너와 전체 컨테이너 조회.
[^docker-volumes]: [Docker — Volumes](https://docs.docker.com/engine/storage/volumes/): Docker 호스트의 저장 공간과 컨테이너 수명의 관계.
[^dns]: [IETF — RFC 7766](https://www.rfc-editor.org/rfc/rfc7766): DNS의 TCP 지원.
[^ntp]: [IETF — RFC 5905](https://www.rfc-editor.org/rfc/rfc5905): NTP와 UDP 123번 포트.