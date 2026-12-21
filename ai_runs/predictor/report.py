"""Collect matched comparison results, with no test-time parameter fitting."""
import json,statistics
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent
data=out.parents[1]/'datasets'
def pair(i):
    p=data/('train' if i<5 else 'test')/f'd{i}'
    return [np.fromfile(p/(key+'.DAT'),'<f4').astype(float).reshape(540,960) for key in ['real_full','gt']]
num=den=0.
for i in range(4):
    x,y=pair(i)
    num+=(x*y).sum()
    den+=(x*x).sum()
gain=num/den
sanity={}
for i in [4,5,6]:
    x,y=pair(i)
    e=gain*x-y
    sanity[str(i)]=dict(rmse=np.sqrt((e**2).mean()),inner=np.sqrt((e[8:-8,8:-8]**2).mean()))
print('gain',gain,sanity)
collected={}
for root in sorted(out.glob('seed*')):
    print(root.name)
    rows=[]
    for f in sorted(root.glob('*.json')):
        if f.name=='settings.json': continue
        r=json.loads(f.read_text())
        s=r['summary']
        s['checks']=[t['d4']['rmse'] for t in r['history'] if 'd4' in t]
        for k in ['d4','d5','d6']:
            if k in s:
                a=s[k]
                a['centered_rmse']=(a['rmse']**2-a['bias']**2)**.5
        if 'd5' in s:
            s['test_mean']=.5*(s['d5']['rmse']+s['d6']['rmse'])
        rows.append(s)
    rows.sort(key=lambda s:s['d4']['rmse'])
    for s in rows:
        print(s['arm'],*[round(x,5) if x!=None else '-' for x in [s['d4']['rmse'],s['d4']['inner'],s['d4']['bias'],s['d4']['centered_rmse'],s['top2'],s['d4']['flip'],s['d4']['transitions'],s.get('test_mean')]])
    collected[root.name]=rows
(out/'summary.json').write_text(json.dumps(dict(full_gain=gain,control=sanity,runs=collected),indent=2))
def table():
    lines=['# Predictor 비교 결과','',
    '## 1차 검토 · d4','',
    '같은 초기 가중치와 crop 순서에서 조건별 80회 공동 학습했다. 오차 단위는 DN이다. 두 픽셀의 비중은 logit gradient 제곱합 기준이다.','',
    '| 방식 | 시작 RMSE | 40회 | 80회 | 내부 RMSE | 두 픽셀 비중 | 초기 대비 mask 변화 |',
    '|---|---:|---:|---:|---:|---:|---:|']
    for s in collected['seed21']:
        t=s['d4']
        top='해당 없음' if s['top2'] is None else f"{s['top2']:.3%}"
        lines.append(f"| {s['arm']} | {s['start']['rmse']:.4f} | {s['checks'][0]:.4f} | {t['rmse']:.4f} | {t['inner']:.4f} | {top} | {t['flip']:.2%} |")
    lines+=['','## 2차 확인 · d5와 d6','',
    '동일한 공통 복원부에서 다시 시작했다. crop 순서를 바꾸고 120회 동안 LR을 1e-5에서 1e-6까지 cosine으로 줄였다. 초기화 seed는 같다. 평균은 두 세션 RMSE의 산술평균이다. 마지막 열은 동일한 복원부에서 predictor만 초기화하고 두 장을 다시 촬영한 경우의 평균 RMSE다.','',
    '| 방식 | d4 | d5 | d6 | d5·d6 평균 | 내부 평균 | 초기 mask 재촬영 |',
    '|---|---:|---:|---:|---:|---:|---:|']
    for s in collected.get('seed37',[]):
        avg=lambda field:(s['d5'][field]+s['d6'][field])/2
        reset='고정' if 'initial_mask' not in s else '%.5f'%statistics.mean(a['rmse'] for a in s['initial_mask'].values())
        lines.append(f"| {s['arm']} | {s['d4']['rmse']:.5f} | {s['d5']['rmse']:.5f} | {s['d6']['rmse']:.5f} | {avg('rmse'):.5f} | {avg('inner'):.5f} | {reset} |")
    lines += [f"| Full × {gain:.7f} | {sanity['4']['rmse']:.5f} | {sanity['5']['rmse']:.5f} | {sanity['6']['rmse']:.5f} | {(sanity['5']['rmse']+sanity['6']['rmse'])/2:.5f} | {(sanity['5']['inner']+sanity['6']['inner'])/2:.5f} | 해당 없음 |",'',
    '두 조건 모두 짧은 공동 학습이다. 수렴 성능, 다른 카메라, 실제로 패턴을 띄워 촬영한 결과에 대한 우열은 확인하지 않았다. [실험 조건과 구현](README.md)']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
table()
