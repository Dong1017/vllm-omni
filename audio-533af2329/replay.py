import os,sys,hashlib,json,time,ctypes,statistics
from pathlib import Path
import torch,torch_npu,mindiesd,vllm
from importlib.metadata import version
from vllm_omni.diffusion.models.minimax_h3 import vae,packed_tokens
from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_npu as mod
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path(__file__).resolve().parent; plan=json.loads((root/'plan.json').read_bytes());mode=sys.argv[1];on=mode.startswith('on')
for m in (mod,vae,packed_tokens):
 p=Path(m.__file__).resolve();assert sha(p.read_bytes())==plan['source']['vllm_omni/'+str(p).split('/vllm_omni/')[-1]]
versions=[torch.__version__,torch_npu.__version__,version('mindiesd'),vllm.__version__];assert versions[:3]==['2.13.0+cpu','2.13.0.post1','3.3.4'],versions
print('IMPORT_OK',mode,versions,flush=True)
if mode=='pre':sys.exit(0)
torch.npu.set_device(0);dev=torch.device('npu',0);assert torch.npu.device_count()==1 and torch.npu.get_device_name(0) in ('Ascend910B1','Ascend910B2')
acl=ctypes.CDLL(os.environ['ASCEND_HOME_PATH']+'/lib64/libascendcl.so');phy=ctypes.c_int(-1);assert acl.aclrtGetPhyDevIdByLogicDevId(0,ctypes.byref(phy))==0 and phy.value in range(8)
assert mod._supported_device(dev)
clock=time.perf_counter_ns;sync=torch.npu.synchronize
print('BEGIN',mode,phy.value,flush=True)

sync();t=clock();decoder=vae.MiniMaxH3AudioVAE(os.path.join(os.environ['FL2VA'],'audio_vae'),device=dev,load_device=dev,trust_remote_code=True,additional_config=None if on else {mod.AUDIO_VAE_FAST_OPS_CONFIG:False},allow_npu_fast_ops=True);sync();load=(clock()-t)/1e6
assert not decoder._stats_cache and not decoder.remote.training and all(x.device==dev and x.dtype==torch.float32 for x in decoder.remote.parameters())
installed=sum('_conv_forward' in vars(x) for x in decoder.model.decoder.modules());assert installed==42*on,installed
def digest(t):
 assert t.dtype==torch.float32 and torch.isfinite(t.cpu()).all();return sha(t.detach().contiguous().cpu().numpy().tobytes())
with torch.inference_mode():
 raw=(root/'rows.f32').read_bytes();assert sha(raw)==plan['input']['rows'];x=packed_tokens.minimax_h3_unpack_audio_tokens(torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(414,32),audio_t=414,audio_channel=2).to(dev);assert digest(x)==plan['input']['latent']
 ref=root/'ref.sha'
 times=[];torch.npu.reset_peak_memory_stats()
 for i in range(6):
  sync();t=clock();wave=decoder.decode_latent(x);host=clock();sync();end=clock();d=digest(wave)
  if mode=='off1' and i==0:ref.open('x').write(d)
  assert list(wave.shape)==[1,2,165600] and d==ref.read_text(),(mode,d)
  if not i:
   (root/(mode+'.f32')).write_bytes(wave.cpu().contiguous().numpy().tobytes())
  times.append([(host-t)/1e6,(end-host)/1e6,(end-t)/1e6]);del wave
  if not i:print('COLD',mode,times[-1],d,flush=True)
 peak=torch.npu.max_memory_allocated()/2**20;calls=[];original=mod._conv1d_by_residue
 def record(*args):calls.append(args[-1]);return original(*args)
 mod._conv1d_by_residue=record
 assert digest(decoder.decode_latent(x))==ref.read_text() and digest(x)==plan['input']['latent']
 assert sorted(calls)==([3]*21+[5]*21 if on else [])
 print('RESULT '+json.dumps(dict(mode=mode,pid=os.getpid(),card=phy.value,versions=versions,load_ms=load,installed=installed,dispatch=len(calls),times=times,hot=statistics.median(i[-1] for i in times[1:]),peak=peak,wave=d,head=plan['head'],latent=plan['input']['latent'])),flush=True)
