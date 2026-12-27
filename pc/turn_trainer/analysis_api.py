"""Limited, structured trajectory tuning using the OpenAI Responses API."""
import http.client
import json
import ssl
import local_key

MODEL='gpt-5.4-mini'


class NoKey(Exception):
    pass

LIMITS={
    'mlp_width':[16,24,32,48],
    'mlp_steps':[60,80,120,150],
    'mlp_vision_thousandths':[2,5,8,12,16],
    'gru_epochs':[12,20,28,36,48],
    'gru_rate_thousandths':[2,4,6,8],
    'gru_vision_percent':[10,25,50,75,100],
}
TEXT=('analysis','mlp_reason','gru_reason')
SCHEMA={'type':'object','additionalProperties':False,'required':[*TEXT,*LIMITS],
        'properties':{**{k:{'type':'string'} for k in TEXT},
                      **{k:{'type':'integer','enum':v} for k,v in LIMITS.items()}}}

PROMPT="""You are reviewing an offline trajectory prediction experiment. Use only the supplied
numeric aggregate statistics. Do not open files, call tools, use the network or delegate.
Respond in the required JSON. Write concise Korean for analysis, mlp_reason, gru_reason,
each at most 240 characters. No commands, URLs or deployment advice. Distinguish measured
facts and hypotheses. Pick ONE set of permitted hyperparameters for EACH model to improve
three equally important criteria at 3 s without degrading 1/2-second error or either direction.
Do not claim improvement until tested. Inputs are grouped by drive, equal weights per turn.
lateral_m is absolute cross-track error normal to the last observed half-second.
equal_distance_m averages displacement at ten equal travelled distances along the shared
path length span_m. wheel_mae_deg compares predictions with measured steering in degrees
when manual. Minimise these three. Keep errors_m (time-aligned endpoint displacement)
as a non-regression check. longitudinal_m measures along-track error. All at 1/2/3 s.
Do not trade worse steering for displacement. 'left' and 'right' denote turn direction.
through30 and over30 refer to mean turn speed in km/h.
The MLP settings also fit the vehicle-only MLP (vision forced to zero) and both experts
of 결합. Its manual mode also learns trajectory shape and absolute wheel angles from
wide descriptors and past turn progress. The MLP blend estimates travel distance.
If present, same and opposite count matching and opposing signs when both measured and
predicted wheel magnitudes are >=10 deg. opposite_any also counts weaker opposing
predictions for the same measured angles. Do not trade coverage for fewer opposites.
Weights of that blend are trained locally. Suggest only MLP and GRU settings. All validation
drives are held out of fitting in their fold. Null scores mean there is no validation yet:
explain this, choose conservative settings and avoid comparisons.
MLP baseline is tanh hidden width 32, 100 Adam steps, vision multiplier 12 thousandths.
CNN+GRU baseline uses four past/current frames, Adam 40 epochs, rate 8 thousandths,
visual feature multiplier 100 percent. Vehicle features include speed, yaw, steering and indicator.
Favor regularization on small samples. Only aggregate data follows.
"""


def validate(plan):
    if not isinstance(plan,dict) or set(plan)!=set(SCHEMA['required']):
        raise ValueError('API 응답 형식 오류')
    for key,opts in LIMITS.items():
        if type(plan[key]) is not int or plan[key] not in opts:
            raise ValueError('AI 제안이 허용 범위를 벗어났습니다')
    for key in TEXT:
        s=plan[key]
        if not isinstance(s,str) or not s.strip() or len(s)>700 or any(ord(c)<32 and c not in '\r\n\t' for c in s):
            raise ValueError('API 설명 형식 오류')
    return plan


def options(plan):
    validate(plan)
    return {'MLP':dict(size=plan['mlp_width'],steps=plan['mlp_steps'],
                       vision=plan['mlp_vision_thousandths']/1000),
            'CNN+GRU':dict(epochs=plan['gru_epochs'],rate=plan['gru_rate_thousandths']/1000,
                           vision=plan['gru_vision_percent']/100)}


class ApiFailure(RuntimeError):
    """Only fixed local error messages are safe to persist."""
    def __init__(self,status,code):
        self.retryable=status in (408,429,500,502,503,504)
        if code in ('insufficient_quota','credit_balance_exhausted','billing_hard_limit_reached'):
            self.retryable=False
            msg='API 크레딧 또는 사용 한도를 확인하세요'
        else:
            msg={401:'API 키 인증 실패 · 등록 키 확인 필요',
                 403:'프로젝트 권한 확인 필요 · Responses 생성 및 모델 사용 권한',
                 404:'분석 모델 사용 권한 확인 필요',
                 429:'API 요청 한도 초과'}.get(status,'API 요청 실패')
        super().__init__(f'{msg} (HTTP {status})')


def ask(stats,check,*,prompt=PROMPT):
    key=local_key.read()
    if not key:
        raise NoKey()
    body={'model':MODEL,'store':False,'tools':[],'reasoning':{'effort':'low'},
          'max_output_tokens':1600,'instructions':prompt,
          'input':json.dumps(stats,allow_nan=False,separators=(',',':')),
          'text':{'format':{'type':'json_schema','name':'turn_settings' if prompt==PROMPT else 'cutin_settings',
                            'schema':SCHEMA,'strict':True}}}
    check()
    # A fixed HTTPS endpoint, no redirects, no shell, no ambient login or API environment.
    conn=http.client.HTTPSConnection('api.openai.com',timeout=75,context=ssl.create_default_context())
    try:
        conn.request('POST','/v1/responses',body=json.dumps(body).encode('utf-8'),
                     headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        r=conn.getresponse()
        raw=r.read(512*1024+1)
        if r.status!=200:
            code=None
            try:
                code=json.loads(raw)['error']['code']
            except (ValueError,KeyError,TypeError):
                pass
            raise ApiFailure(r.status,code)
    except (OSError,http.client.HTTPException):
        raise RuntimeError('OpenAI API에 연결할 수 없습니다. 인터넷 연결을 확인하세요.') from None
    finally:
        conn.close()
    if len(raw)>512*1024:
        raise ValueError('API 응답 크기 초과')
    packet=json.loads(raw)
    texts=[c.get('text') for item in packet.get('output',[]) if item.get('type')=='message'
           for c in item.get('content',[]) if c.get('type')=='output_text']
    if packet.get('status')!='completed' or len(texts)!=1 or not isinstance(texts[0],str):
        raise ValueError('API 분석 응답이 완료되지 않았습니다')
    usage=packet.get('usage') or {}
    receipt={'endpoint':'/v1/responses','http_status':200,'model':MODEL,
             'input_tokens':int(usage.get('input_tokens',0)),
             'output_tokens':int(usage.get('output_tokens',0))}
    return validate(json.loads(texts[0])),receipt
