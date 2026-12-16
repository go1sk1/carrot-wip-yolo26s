"""Reviewed model identities shared by selection, scheduling and recordings.

The four signed Carrot runtime archives were SHA256-verified against the
comma catalog. Their server.py and Session._infer sources are byte-identical
to the installed CD210 runtime; the existing cooperative pins stay enforced.
"""
SCARAB = 'scarab'
SCARAB_NAME = 'Scarab · openpilot 1.0 (콤마 내장)'
SCARAB_SHA256 = '586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c'

SPRINGBOK = 'springbok'
SPRINGBOK_SHA256 = '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'

# Only external policies belong to the Jetson host installer.
MODELS = {
    'cd210-research': ('CD210', '9fcb367ed46e9da9fb73dfbd6c9ebf73a7fc6457dd5bafcb15b5fd96e816bbcc', '2fded84a84b10ffebf898a7c3f467b741997cd19'),
    'n16': ('N16 Nav', '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a', '0cb67d46cc4ac448326cc9b272ebfebdc6fde797'),
    'flip-flop': ('Flip Flop', '35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199', '18de2568b022cff450f9bbe8e1dbc67c43c27815'),
    'light-speed': ('Light speed', '6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21', 'cda6a9f2bbb352edd28241eb7891ccc11f2c8fda'),
    'light-speed-2': ('Light speed 2', '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8', '7c6be06a5b67b49f48b4a68a5a73336ff199c529'),
    SPRINGBOK: ('Springbok · openpilot 1.0', SPRINGBOK_SHA256, '50a1d0adbb54fd89f256709e95b017ccb05b8b3f'),
}
SOURCES = {
    'tools/jetlink/server.py': '43e6b6629b8659f37bef8fa15fc4f4077bb881c1b9c8ca483ab51ae9a254800c',
    'third_party/jetlink/jetlink/server/session.py': '975e36a680fe57a1ed6e865c3bba119903508a0ed21032d83b77295580998591',
}


def identity(key, sha):
    entry = MODELS.get(key)
    if entry is None or entry[1] != sha:
        raise ValueError('지원 모델 정보가 다릅니다. 콤마와 젯슨뷰어를 함께 업데이트하세요.')
    return {'id': key, 'name': entry[0], 'sha256': sha}
