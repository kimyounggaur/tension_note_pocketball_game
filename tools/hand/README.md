# 손 에셋을 만드는 도구

`assets/hand/`의 파일을 만든다. 게임은 앞의 다섯 파일을 `index.html`의 HANDS 칸에서 늦게 불러온다. 파일이 없으면 손 없이 돈다.

| 파일 | 내용 |
|---|---|
| `hand_L.glb` | 받치는 손(왼손). 그물 하나, 뼈 22개, 자세 12개(계단식 클립 `Poses`) |
| `hand_R.glb` | 쥔 손(오른손). 왼손의 거울상 |
| `hand_skin.png` | 피부색, 손톱, 마디 주름(1024×1024) |
| `hand_normal.png` | 핏줄, 힘줄, 주름의 요철(512×512, OpenGL 방향) |
| `hand_rough.png` | 피부와 손톱의 거칠기(256×256, 초록 칸) |
| `hand_howto.png` | 룰북 10장의 두 손 사진(960×400). 룰북을 열 때만 불러온다 |

이 폴더의 `hand_poses.png`는 자세 12개를 나란히 찍은 점검표다. 게임에는 싣지 않는다. 이 폴더는 `.vercelignore`로 공개 사이트에서 빠진다.

## 원본과 라이선스

모두 CC0 1.0(퍼블릭 도메인 헌정)이다. 출처를 적을 의무는 없지만 여기에 적어 둔다.

| 원본 | 어디서 | sha256 앞 12자리 |
|---|---|---|
| 몸 그물, 뼈대, 무게, 체형 목표 | [makehumancommunity/mpfb2](https://github.com/makehumancommunity/mpfb2) 30c159e의 `src/mpfb/data` (LICENSE.md C절: 에셋은 CC0) | `base.obj` 8e761e6624b8 |
| 손톱 마스크 `mpfb_fingernails.jpg` | 같은 저장소의 `src/mpfb/data/textures` | 0828222964a1 |
| 피부 사진 그림 `skin_young_asian_male_bare.jpg` | npm `ara3d-data@1.4.0`의 `assets/textures` (`assets/LICENSE.txt`: MakeHuman에서 온 CC0 자료) | 569ca3e9243a |

손마디 관절 자리, 다시 칠한 무게, 자세, 손톱과 주름, 요철과 거칠기는 이 도구가 새로 만든다. MPFB의 코드는 쓰지 않고 자료 파일만 읽는다.

## 만드는 차례

Python 3에 numpy, opencv-python, pillow가 있어야 한다. 원본은 저장소 밖에 받아 둔다.

```sh
export HAND_BUILD=/tmp/hand_build
python3 -I tools/hand/hand_cut.py  <mpfb2>/src/mpfb/data <mpfb_fingernails.jpg> $HAND_BUILD
python3 -I tools/hand/skin_bake.py <skin_young_asian_male_bare.jpg> assets/hand
python3 -I tools/hand/build_glb.py assets/hand
node tools/hand/verify_glb.cjs assets/hand
```

사진 둘(`hand_howto.png`, `hand_poses.png`)은 저장소에서 로컬 서버를 켜고 `tools/hand/photo.html?job=howto`, `?job=sheet`로 찍어 저장한다. 게임과 같은 HANDS 칸을 쓰므로 자세를 바꾸면 사진도 다시 찍는다.

같은 원본이면 같은 바이트가 나온다(numpy 2.5.3, opencv 5.0.0, pillow 13.0.0에서 확인).

## 고치는 자리

- 자세: `poses.py`의 `BRIDGE`(납작한 손), `MID`(둥글게 세운 손), `HIGH`(손끝으로 선 손), `GRIP`(쥔 손). 손가락 각도만 적으면 손끝이 판에, 피부가 큐에 닿는 자리는 프로그램이 찾는다.
- 피부 톤: `skin_bake.py`의 `target_dorsal`(손등의 RGB).
- 손마디 관절: `rig.py`의 `MCP`(mm).

자세를 바꾸면 홈 높이(`rest`)와 몸을 대신하는 구(`body`)도 함께 바뀌어 GLB의 `extras`에 적힌다. 게임은 이 값으로 손을 놓을 자리를 찾는다.
