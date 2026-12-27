"""Optional numerical cross-check using CUDA and the synthetic diorama only."""
import math, os, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData
root = Path(__file__).parent.resolve()
if sys.platform == "win32":
    libs = Path(sys.prefix) / "Lib/site-packages/nvidia"
    os.environ.setdefault("CUDA_PATH", str(libs / "cuda_runtime"))
    bins = [str(d) for d in libs.glob("*/bin")]
    handles = [os.add_dll_directory(d) for d in bins]
    os.environ["PATH"] = os.pathsep.join(bins + [os.environ["PATH"]])
os.environ["CUPY_CACHE_DIR"] = str(root / "cupy-cache")
import cupy as cp
print("CuPy", cp.__version__, cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
# Only project(), camera(), load_scene(), framing() are needed here.
import splat_preview as preview
ply = root / "diorama.ply"
verts = PlyData.read(str(ply))["vertex"].data
scene = preview.load_scene(ply)
names = "x y z rot_0 rot_1 rot_2 rot_3 scale_0 scale_1 scale_2".split()
v = np.stack([verts[field].astype(np.float64) for field in names],axis=1)
v[:,:3] -= v[:,:3].mean(axis=0)
data = cp.asarray(v)
project = cp.RawKernel(r'''
extern "C" __global__ void refproject(const double *p, double *out, int n, double az, double el, double scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=n) return;
    p+=10*i;
    out+=9*i;
    double w=p[3], x=p[4], y=p[5], z=p[6];
    double f=1.0/sqrt(w*w+x*x+y*y+z*z);
    w*=f; x*=f; y*=f; z*=f;
    for(int k=-1;k<3;k++){
        double a=p[0], b=p[1], c=p[2];
        if(k>=0) {
            // Apply q v q^-1 with two cross products to each local scale vector.
            double l=exp(p[7+k]);
            a=k==0?l:0; b=k==1?l:0; c=k==2?l:0;
            double u=2*(y*c-z*b), v=2*(z*a-x*c), t=2*(x*b-y*a);
            a+=w*u+y*t-z*v; b+=w*v+z*u-x*t; c+=w*t+x*v-y*u;
        }
        double horizontal=a*cos(az)-c*sin(az), toward=a*sin(az)+c*cos(az);
        double vertical=toward*sin(el)-b*cos(el);
        if(k<0){
            out[0]=scale*horizontal;
            out[1]=scale*vertical;
            out[2]=scale*(toward*cos(el)+b*sin(el));
        } else {
            out[3+k]=scale*horizontal;
            out[6+k]=scale*vertical;
        }
    }
}
''', "refproject")
out = cp.empty((len(v), 9), dtype=cp.float64)
views=[(0,math.pi/2,1024,1024),(math.pi/4, math.pi/4,1024,1024)]
views.extend((math.tau*i/180,math.radians(35),1280,720) for i in range(180))
maxpos=maxaxis=0.
for az,el,width,height in views:
    zoom=preview.framing(scene,width,height,el)
    points, axes=preview.project(scene,preview.camera(az,el),zoom)
    project(((len(v)+127)//128,),(128,),(data,out,np.int32(len(v)),np.float64(az),np.float64(el),np.float64(zoom)))
    result=cp.asnumpy(out)
    assert np.isfinite(result).all() and np.isfinite(points).all() and np.isfinite(axes).all()
    assert np.max(np.abs(result[:,0]))<width/2 and np.max(np.abs(result[:,1]))<height/2
    maxpos=max(maxpos,abs(result[:,:3]-points).max())
    maxaxis=max(maxaxis,abs(result[:,3:]-axes.reshape(-1,6)).max())
print(len(v), "Gaussians,",len(views),"views,",len(v)*len(views),"projections")
print("max position delta",maxpos,"px, max projected axis delta",maxaxis,"px")
assert maxpos<0.001 and maxaxis<0.001
print("PASS")
