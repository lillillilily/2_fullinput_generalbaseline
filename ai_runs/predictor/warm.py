from common import *
cache={}
t=time.time()
with torch.no_grad():
    for n in train:
        f,g,p=inputs(n)
        z=logits(f)
        r=torch.randn_like(z)
        yy,xx=torch.meshgrid(torch.arange(540,device=device),torch.arange(960,device=device),indexing='ij')
        patterns=[z,r,F.avg_pool2d(r,5,1,2),((xx+yy)%2).float()[None,None]]
        for i,a in enumerate(patterns):
            m=binary_mask(a)[0]
            cache[n,i]=(m,observe(n,p,m))
        print('cached',n,time.time()-t)
rng=random.Random(12)
opt=torch.optim.AdamW(model.deblur.parameters(),lr=1e-5,weight_decay=0)
for i in range(1,601):
    n,c=batch(rng)
    f,g,p=inputs(n)
    m,pair=cache[n,rng.randrange(4)]
    opt.zero_grad(set_to_none=True)
    err,_=update(opt,f,g,pair,m,c)
    if i%50==0:
        with torch.no_grad():
            a,b=cache['d0',0]
            f,g,_=inputs('d0')
            row=dict(step=i,seconds=time.time()-t,**stats(restore(f,b,a),g))
            print(row)
            with (out/'warm.jsonl').open('a') as log: print(json.dumps(row),file=log)
    if i in (300,600):
        torch.save(model.state_dict(),out/'warm.tmp')
        (out/'warm.tmp').replace(out/'warm.pt')
