"""Matched short joint adaptation. Run after warm.py, from project root."""
from common import *
import argparse,math,statistics
parser=argparse.ArgumentParser()
parser.add_argument('--steps',type=int,default=80)
parser.add_argument('--seed',type=int,default=21)
parser.add_argument('--arms',nargs='+',default=['median','soft_topk','haar','blob','gabor','projected','random'])
parser.add_argument('--test',action='store_true')
parser.add_argument('--decay',action='store_true')
args=parser.parse_args()
root=out/f'seed{args.seed}'
root.mkdir(exist_ok=False)
(root/'settings.json').write_text(json.dumps(vars(args),indent=2))
base=torch.load(out/'warm.pt',map_location='cpu',weights_only=True)
rand=torch.randn((1,1,540,960),device=device,generator=torch.Generator(device=device).manual_seed(123))
fixed=binary_mask(rand)[0]
# Six signed Haar contrasts of a 2x2 block, i.e. all possible 2-on configurations.
h=torch.tensor([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],device=device,dtype=torch.float32)
h=torch.cat([h,-h])
yy,xx=torch.meshgrid(*([torch.arange(-3,4,device=device)]*2),indexing='ij')
filters=[]
for angle in [0,math.pi/4,math.pi/2,3*math.pi/4]:
    kernel=torch.exp(-(xx**2+yy**2)/4.5)*torch.cos(math.pi/2*(xx*math.cos(angle)+yy*math.sin(angle)))
    kernel=kernel-kernel.mean()
    filters.append(kernel/kernel.norm())
bank=torch.stack(filters)[:,None]
def mask(z,arm):
    if arm=='random': return fixed
    if arm in ['median','soft_topk']: return binary_mask(z,backward=arm)[0]
    if arm=='projected':
        # Uniform derivative projected onto the tangent space of the half constraint.
        a=binary_mask(z.detach())[0]
        b=.25*(z-z.mean((-1,-2),keepdim=True))
        return a+(b-b.detach())
    if arm=='haar':
        blocks=F.pixel_unshuffle(z,2)
        v=F.conv2d(blocks,h[:,:,None,None])
        temp=v.detach().abs().median().clamp_min(1.e-7)
        prob=(v/temp).softmax(1)
        hard=F.one_hot(v.argmax(1),6).permute(0,3,1,2).float()
        choice=hard+(prob-prob.detach())
        return F.pixel_shuffle(F.conv2d(choice,((h.T+1)/2)[:,:,None,None]),2)
    if arm=='blob':
        score=F.avg_pool2d(F.pad(z,(2,2,2,2),mode='reflect'),5,1)
    elif arm=='gabor':
        v=F.conv2d(F.pad(z,(3,3,3,3),mode='reflect'),bank)
        score=v.gather(1,v.abs().argmax(1,keepdim=True))
    else: raise ValueError(arm)
    return binary_mask(score,backward='soft_topk')[0]
@torch.no_grad()
def evaluate(n,arm):
    model.eval()
    f,g,p=inputs(n)
    m=mask(logits(f),arm)
    assert m.sum().item()==m.numel()/2 and ((m==0)|(m==1)).all()
    pair=observe(n,p,m)
    r=stats(restore(f,pair,m),g)
    r['transitions']=.5*sum(m.diff(dim=i).abs().mean().item() for i in (-1,-2))
    r['contrast_ratio']=((pair[:,0]-pair[:,1]).abs().mean()/f.mean()).item()
    return r,m
# Check the cached geometry against the production forward after switching sessions.
with torch.no_grad():
    f,g,p=inputs('d0')
    bind('d0')
    ref,m0,_=model(p,input_mode='real',real_full=f,golden_pos=data.golden_positions['d0'])
    bind('d1')
    m=mask(logits(f),'soft_topk')
    assert torch.equal(m,m0)
    check=restore(f,observe('d0',p,m),m)
    diff=(check-ref).square().mean().sqrt().item()
    assert diff<.01,diff
    print('cache check DN',diff)
    for n in train+['d4']: bind(n)
for arm in args.arms:
    model.load_state_dict(base)
    opt=torch.optim.AdamW(list(model.predictor.parameters())+list(model.deblur.parameters()),lr=1e-5,weight_decay=0)
    if args.decay:
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=1.e-6)
    rng=random.Random(args.seed)
    start,first=evaluate('d4',arm)
    print(arm,'initial',start)
    rows=[]
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for i in range(1,args.steps+1):
        model.train()
        n,c=batch(rng)
        f,g,p=inputs(n)
        opt.zero_grad(set_to_none=True)
        z=logits(f)
        z.retain_grad()
        m=mask(z,arm)
        assert m.sum().item()==m.numel()/2
        pair=observe(n,p,m)
        err,norms=update(opt,f,g,pair,m,c)
        if args.decay: scheduler.step()
        top=None
        if arm!='random':
            sq=z.grad.detach().square().flatten()
            top=(sq.topk(2).values.sum()/sq.sum()).item()
            assert math.isfinite(top)
        rows.append(dict(i=i,session=n,crop=c,rmse=err,norm=norms[0],top2=top))
        del z,m,pair
        if i%40==0 or i==args.steps:
            ev,last=evaluate('d4',arm)
            ev['flip']=(last!=first).float().mean().item()
            rows[-1]['d4']=ev
            print(arm,i,round(time.perf_counter()-t,2),ev)
    summary=dict(arm=arm,start=start,d4=ev,
        top2=statistics.median(r['top2'] for r in rows) if arm!='random' else None,
        norm=statistics.median(r['norm'] for r in rows),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.perf_counter()-t)
    if args.test:
        for n in ['d5','d6']:
            summary[n]=evaluate(n,arm)[0]
        # Revert only the predictor. Re-render both observations using that
        # initial mask, leaving the learned restoration network untouched.
        if arm!='random':
            model.predictor.load_state_dict({k.removeprefix('predictor.'):v for k,v in base.items()
                                             if k.startswith('predictor.')})
            summary['initial_mask']={n:evaluate(n,arm)[0] for n in ['d5','d6']}
    (root/(arm+'.json')).write_text(json.dumps(dict(summary=summary,history=rows),allow_nan=False))
    print('finished',arm,summary['top2'],summary['norm'])
    del opt
