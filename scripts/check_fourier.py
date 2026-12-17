"""GPU numerical preflight against the server's native CPU FFT and its gradients."""
import torch
from seaslice import fourier as f
from scripts.run_evidence import q,OUT
from scripts.common import build_model
from seaslice.losses import total_loss_pro

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(42)
results={}


def compare(key, data, reference, transform):
    cpu=data.detach().requires_grad_()
    gpu=data.cuda().requires_grad_()
    a,b=reference(cpu),transform(gpu)
    g=torch.randn_like(a)
    a.backward(g)
    b.backward(g.cuda())
    err=[((x-y.cpu()).norm()/x.norm()).item() for x,y in [(a,b),(cpu.grad,gpu.grad)]]
    print(key,err,flush=True)
    assert max(err)<1e-5 and all(v>=0 for v in err)
    results[key]=err


for h,w in [(32,32),(64,64),(128,128),(256,256),(65,79),(540,960)]:
    compare(f'fwd_{h}_{w}',torch.randn(1,2,h,w),lambda x:torch.fft.rfft2(x,norm='ortho'),f.rfft2)
    compare(f'inv_{h}_{w}',torch.randn(1,2,h,w//2+1,dtype=torch.complex64),
            lambda x:torch.fft.irfft2(x,s=(h,w),norm='ortho'),lambda x:f.irfft2(x,s=(h,w)))
for m in ('v16_p','v16_e','v14_spectral_closedloop_ortho','v15_turbo_spectral_ortho','wwe_local'):
    net=build_model(m).cuda()
    x=torch.rand(8,3,256,256,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred,aux=net(x)
        loss,_=total_loss_pro(x,pred,aux,x)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    print(m,loss.item(),flush=True)
    del net,pred,aux,loss,x
q.write(OUT/'transform_check.json',dict(matrix=f.MATRIX,errors=results,torch=str(torch.__version__)))
