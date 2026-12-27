"""Sunroom. Rebuild a synthetic degree-0 Gaussian scene with numpy and plyfile."""
from pathlib import Path
import numpy as np
from numpy import array as A, sin, cos, pi
from plyfile import PlyData, PlyElement
from contextlib import contextmanager
rng=np.random.default_rng(87017)
pieces=[]
def unit(v):
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=-1,keepdims=True))

def rgb(hex):
    if isinstance(hex,str): return A(list(bytes.fromhex(hex)),float)/255
    return A(hex)

basis=np.eye(3)
origin=np.zeros(3)
X,Y,Z=basis.copy()
@contextmanager
def local(center,yaw=0,pitch=0,roll=0):
    global basis,origin
    old=basis,origin
    a,b,c=np.deg2rad([yaw,pitch,roll])
    origin=origin+basis@A(center)
    basis=basis@A([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])@A([[1,0,0],[0,cos(b),-sin(b)],[0,sin(b),cos(b)]])@A([[cos(c),-sin(c),0],[sin(c),cos(c),0],[0,0,1]])
    yield
    basis,origin=old

def emit(p,u,v,w,h,d,color,alpha=.968):
    p=np.atleast_2d(p)
    u,v=np.broadcast_to(u,p.shape),np.broadcast_to(v,p.shape)
    s=np.array(np.broadcast_arrays(w,h,d,np.ones(len(p))*alpha)).T
    v=v-unit(u)*(v*unit(u)).sum(axis=1)[:,None]
    pieces.append(np.column_stack([p@basis.T+origin,unit(u)@basis.T,unit(v)@basis.T,
        np.broadcast_to(s,(len(p),4)),np.broadcast_to(rgb(color),p.shape)]))

def samples(size,step):
    n=max(1,int(np.round(size/step)))
    return (np.arange(n)+.5)*size/n-size*.5,size/n

def panel(center,u,v,a,b,color,step=.075,radius=0,half=None):
    x,dx=samples(a,step*.85)
    y,dy=samples(b,step*.85)
    xx,yy=[i.flatten() for i in np.meshgrid(x,y)]
    p=A(center)+xx[:,None]*u+yy[:,None]*v
    if radius>0:
        core=np.clip(p,-half+radius,half-radius)
        n=unit(p-core)
        p=core+n*radius
        u=unit(u-(u*n).sum(axis=-1)[:,None]*n)
        v=np.cross(n,u)
    emit(p,u,v,dx*.735,dy*.735,min(dx,dy)*.21,color)

def box(p,size,color,r=0,step=.075,faces='xXyYzZ'):
    h=A(size)*.5
    with local(p):
        for i,axis in enumerate([X,Y,Z]):
            for sign in [-1,1]:
                if 'xXyYzZ'[2*i+(sign==1)] not in faces: continue
                a,b=(i+1)%3,(i+2)%3
                panel(sign*axis*h[i],np.eye(3)[a],np.eye(3)[b]*sign,size[a],size[b],color,step,r,h)

def line(a,b,r,color,step=.13):
    delta=A(b)-A(a)
    t=unit(delta)
    v=unit(np.cross(t,Y if abs(t[1])<.85 else X))
    x,dx=samples(np.linalg.norm(delta),step)
    emit((A(a)+A(b))*.5+x[:,None]*t,t,v,dx*.73,r,r,color)

def ellipse(p,r,color,steps=10):
    # Oblate, prolate or spherical shell, sampled by latitude
    for t in np.arange(steps):
        a=pi*((t+.5)/steps-.5)
        n=max(3,int(steps*2*cos(a)))
        b=np.arange(n)*2*pi/n
        d=np.column_stack([cos(b)*cos(a),np.full(n,sin(a)),sin(b)*cos(a)])
        u=np.column_stack([-sin(b),np.zeros(n),cos(b)])*r
        v=np.column_stack([cos(b)*sin(a),np.full(n,-cos(a)),sin(b)*sin(a)])*r
        w=.74*np.linalg.norm(u,axis=-1)*2*pi/n*cos(a)
        h=.74*np.linalg.norm(v,axis=-1)*pi/steps
        emit(p+d*r,u,v,w,h,np.minimum(w,h)*.25,color)

def disc(p,r,color,step=.065):
    n=max(1,round(r/step))
    for j in range(n):
        radius=(j+.5)*r/n
        count=max(3,round(2*pi*radius/step))
        a=np.arange(count)*2*pi/count
        radial=np.column_stack([cos(a),np.zeros(count),sin(a)])
        emit(p+radius*radial,radial,np.cross(Y,radial),.73*r/n,.73*2*pi*radius/count,.009,color)

def drum(p,r1,r2,h,color,step=.068,top=True):
    x,dx=samples(h,step)
    for y in x:
        r=r1+(r2-r1)*(y/h+.5)
        n=max(6,round(2*pi*r/step))
        a=np.arange(n)*2*pi/n
        radial=np.column_stack([cos(a),np.zeros(n),sin(a)])
        emit(A(p)+y*Y+r*radial,np.cross(Y,radial),Y+radial*(r2-r1)/h,.73*2*pi*r/n,dx*.74,.011,color)
    if top: disc(A(p)+Y*h/2,r2,color,step)

def arc(center,r,start,end,thick,color,step=.09):
    n=max(2,round((end-start)*r/step))
    a=start+(np.arange(n)+.5)*(end-start)/n
    u=np.column_stack([-sin(a),cos(a),np.zeros(n)])
    emit(center+r*np.column_stack([cos(a),sin(a),np.zeros(n)]),u,Z,(end-start)*r/n*.75,thick,thick,color)

def count(label):
    print(label,sum(len(t) for t in pieces))

oak='AF5C37'
walnut='683126'
dark='372333'
gold='EAA849'
ivory='FFE7BB'
teal='086165'
terracotta='C85630'
plaster='EFB58C'
# Tiled base and stepped perimeter trim
for i,x in enumerate(np.arange(-5,5)+.5):
    for j,z in enumerate(np.arange(-4,4)+.5):
        c=rgb('FADEB6' if (i+j)%2==0 else 'DB9471')*rng.uniform(.966,1.02)
        panel((x*.56,0,z*.56),X,-Z,.55,.55,c,.073)
box((0,-.116,0),(5.6,.21,4.48),oak,.04,.091,'xXzZ')
box((0,-.257,0),(5.44,.08,4.32),dark,.02,.088,'xXzZ')
for sign in [1,-1]:
    line((-2.8,-.042,2.24*sign),(2.8,-.042,2.24*sign),.022,gold)
    line((2.8*sign,-.042,-2.24),(2.8*sign,-.042,2.24),.022,gold)
count('tiles')
# Three stucco arches, with a recessed bookcase in the rightmost one.
for x in [-2.64,-.88,.88,2.64]:
    box((x,.83,-2),(.31,1.66,.34),plaster,.034,.089,'xXzZ')
    box((x,.115,-2),(.39,.23,.42),terracotta,.02,.094,'xXYzZ')
    box((x,1.60,-2),(.40,.11,.43),ivory,.012,.09,'xXYzZ')
    for s in [-1,1]: line((x+.117*s,.24,-1.825),(x+.117*s,1.54,-1.825),.022,ivory)
for idx,x0 in enumerate([-1.76,0,1.76]):
    with local((x0,1.66,-2)):
        for sign in [-1,1]:
            xx,dx=samples(1.76,.082)
            for x in xx:
                start=np.sqrt(max(0,.727**2-x*x))
                ys,dy=samples(1.095-start,.084)
                emit(np.column_stack([np.full(len(ys),x),ys+(1.095+start)/2,np.full(len(ys),sign*.17)]),
                    X,Y*sign,.74*dx,.76*dy,.016,plaster)
        a=(np.arange(30)+.5)*pi/30
        for z in np.arange(-.125,.126,.0833):
            radial=np.column_stack([cos(a),sin(a),np.zeros(len(a))])
            emit(.727*radial+Z*z,np.cross(Z,radial),-Z,.057,.064,.015,'BF734F')
        arc((0,0,.17),.771,0,pi,.044,ivory)
        arc((0,0,.173),.843,0,pi,.016,terracotta)
        ellipse((0,.943,.177),(.056,.056,.023),gold,3)
        if idx<2:
            # Brass fanlight; the two large openings remain clear.
            arc((0,0,0),.706,0,pi,.022,oak)
            line((-.72,0,0),(.72,0,0),.024,oak)
            for a in np.arange(1,6)*pi/6:
                line((0,0,0),(.71*cos(a),.71*sin(a),0),.013,gold)
            arc((0,0,.011),.215,0,pi,.021,oak)
            box((0,-1.278,.00),(1.49,.75,.21),plaster,0,.11,'YZz')
            box((0,-.88,0),(1.49,.09,.33),ivory,.01,.11,'YZz')
        else:
            for x in np.arange(-.685,.73,.085):
                h=1.66+np.sqrt(max(0,.73**2-x*x))
                ys,dy=samples(h,.086)
                emit(np.column_stack([np.full(len(ys),x),ys+h/2-1.66,np.full(len(ys),-.13)]),X,Y,.066,dy*.75,.02,'18434A')
            box((0,-1.33,.13),(1.48,.65,.53),oak,.02,.095,'YZz')
            for sign in [-1,1]:
                box((sign*.36,-1.34,.42),(.67,.53,.04),'984727',.018,.093,'Z')
                ellipse((sign*.10,-1.31,.478),(.041,.041,.035),gold,3)
            for y in [-.97,-.412,.145]:
                box((0,y,.13),(1.46,.067,.56),'C17E47',.014,.09,'yYZ')
                line((-.73,y,.405),(.73,y,.405),.016,gold)
            for xstart,xend,y in ((-.62,-.09,-.934),(.18,.53,-.377),(-.64,-.24,-.377)):
                x=xstart
                while x<xend:
                    h=rng.uniform(.21,.41)
                    w=rng.uniform(.062,.106)
                    c=rng.choice([ivory,'E79031','057879','D35238','293548','EFE2BA'])
                    box((x+w/2,y+h/2,.159),(w*.96,h,.236),c,.016,.076,'XYZ')
                    line((x+.005,y+h*.77,.282),(x+w-.005,y+h*.77,.282),.009,gold,.1)
                    x+=w
            for j,c in enumerate([gold,ivory,teal]):
                box((.3,-.90+.063*j,.17),(.420-.048*j,.059,.25),c,.014,.073,'xXYZ')
            ellipse((0,.365,.15),(.17,.20,.16),terracotta,6)
            drum((0,.57,.15),.076,.084,.13,terracotta,.06)
box((0,2.78,-2),(5.63,.104,.4),ivory,.025,.1,'xXYzZ')
box((0,2.872,-2),(5.69,.09,.465),terracotta,.022,.10,'xXYzZ')
count('arches')
# Striped wool rug
cx,cz=-.07,.44
for a,b,lo,hi,c in [(1.80,1.28,.96,1,'9A361F'),(1.80,1.28,.885,.96,'FFD08D'),
                     (1.80,1.28,.84,.885,'9A361F'),(1.80,1.28,.77,.84,'F99251'),
                     (1.80,1.28,.72,.77,'FFE2A5'),(1.80,1.28,0,.72,'CF502A')]:
    n=max(1,round((hi-lo)*b/.048))
    for j in range(n):
        r=lo+(j+.5)*(hi-lo)/n
        m=max(4,round(2*pi*r*(a+b)/2/.053))
        t=(np.arange(m)+.5)*2*pi/m
        radial=np.column_stack([a*cos(t),np.zeros(m),b*sin(t)])
        u=np.column_stack([-a*sin(t),np.zeros(m),b*cos(t)])
        emit(A([cx,.036,cz])+r*radial,u,np.cross(Y,u),.735*2*pi*r*np.linalg.norm(u,axis=-1)/m,
             .75*(hi-lo)*a*b/np.linalg.norm(u,axis=-1)/n,.008,rgb(c)*rng.uniform(.965,1.025,(m,1)))
count('rug')
# Plush velvet couch
with local((-.675,0,-1.079)):
    for sx in [-1,1]:
        for sz in [-1,1]:
            line((1.18*sx,.01,.39*sz),(1.116*sx,.26,.33*sz),.056,walnut)
        box((sx*1.292,.535,0),(.24,.645,1.087),'116968',.108,.075)
    box((0,.256,0),(2.63,.242,1.02),'0B494C',.082,.088)
    box((0,.17,0),(2.66,.091,1.025),oak,.027,.083,'xXzZ')
    for i in [-1,0,1]:
        box((i*.786,.459,.11),(.787,.25,.872),'15928A',.111,.072)
        with local((i*.783,.777,-.36),pitch=-8):
            box((0,0,0),(.784,.805,.325),'0C7B78',.148,.071)
            line((-.287,.392,0),(.287,.392,0),.011,'39B0A4')
            for sx in [-1,1]:
                ellipse((sx*.156,.104,.159),(.026,.026,.014),'09575D',3)
    for sign,c in [(-1,'F7B22F'),(1,'F26943')]:
        with local((sign*.898,.815,.031),yaw=-sign*22,pitch=-18,roll=sign*12):
            box((0,0,0),(.47,.478,.204),c,.095,.057)
            for j in [-1,0,1]:
                for s in [-1,1]:
                    line((j*.10,.178*s,.106),(j*.10+.055,.00,.106),.013,ivory)
count('couch')
# Lounge chair turned toward the table
with local((1.885,0,.254),yaw=-70):
    for s in [-1,1]:
        line((s*.49,.027,.432),(s*.49,.737,.295),.046,walnut)
        line((s*.49,.027,-.45),(s*.49,.737,-.25),.046,walnut)
        box((s*.49,.733,.035),(.129,.108,.947),oak,.044,.067)
        line((s*.49,.345,-.462),(s*.49,.345,.432),.054,walnut)
    box((0,.416,.021),(.888,.247,.922),'F19922',.119,.063)
    with local((0,.805,-.364),pitch=-14):
        box((0,0,0),(.976,.907,.260),'F9AF2C',.124,.066)
        for j in [-2,-1,0,1,2]:
            line((j*.15,-.258,.134),(j*.15,.288,.134),.013,'D67A17')
    with local((0,.69,-.064),pitch=-13):
        box((0,0,0),(.636,.305,.183),'187872',.086,.058)
count('chair')
# Coffee table on a fluted pedestal
with local((-.218,0,.453)):
    drum((0,.10,0),.32,.23,.10,walnut,.056)
    drum((0,.273,0),.214,.179,.284,oak,.053)
    for a in np.arange(14)*pi/7:
        d=A([cos(a),0,sin(a)])
        line(.216*d+.137*Y,.18*d+.409*Y,.017,walnut)
    drum((0,.434,0),.58,.625,.089,'93482A',.051,False)
    disc((0,.48,0),.625,'F9CE99',.045)
    with local((0,.483,0),pitch=90):
        arc((0,0,0),.596,0,2*pi,.012,gold,.061)
    with local((.163,.504,.101),yaw=24):
        box((0,0,0),(.341,.044,.233),teal,.011,.043,'xXYZz')
        box((.024,.042,.014),(.289,.035,.21),ivory,.01,.039,'xXYZz')
        box((.026,.063,.012),(.279,.011,.21),terracotta,0,.038,'Y')
        line((-.09,.074,-.045),(.061,.074,-.045),.011,ivory)
    with local((-.201,.478,-.055)):
        ellipse((0,.124,0),(.115,.139,.115),'135656',8)
        drum((0,.259,0),.051,.055,.098,teal,.037)
        for j in range(8):
            a=j*pi*.764
            tip=A([cos(a)*.146,.448+rng.uniform(-.02,.15),sin(a)*.146])
            line((0,.295,0),tip,.009,'556724',.079)
            for k in range(5):
                v=2*pi*k/5
                emit(tip+.033*A([cos(v),.31,sin(v)]),Y,X,.034,.024,.022,
                     ['FF6E29','FFECA6','FFB613'][j%3])
            emit(tip+.036*Y,X,Y,.021,.021,.021,'A64D25')
count('table')
# Swan-neck floor lamp made from turned brass
with local((1.06,0,-.993)):
    drum((0,.066,0),.221,.21,.131,walnut,.059)
    drum((0,.144,0),.159,.079,.059,gold,.052)
    line((0,.156,0),(0,1.63,0),.031,walnut)
    line((.012,.156,.014),(.012,1.63,.014),.024,gold)
    with local((0,1.627,0),yaw=36):
        arc((-.318,0,0),.318,0,pi,.025,gold,.074)
        drum((-.636,-.007,0),.078,.054,.14,oak,.046)
        drum((-.636,-.182,0),.315,.166,.258,'FFE586',.043,False)
        disc((-.636,-.313,0),.304,'FFFAD9',.048)
        with local((-.636,-.31,0),pitch=90):
            arc((0,0,0),.31,0,2*pi,.019,gold,.06)
        ellipse((-.636,-.326,0),(.093,.095,.093),'FFFFCB',6)
count('lamp')
# Glazed pots, split banana leaves, and a low climbing plant
def planter(p,scale,ceramic,leaves=17):
    with local(p):
        s=scale
        drum(Y*.239*s,.209*s,.307*s,.470*s,ceramic,.051*s,False)
        drum(Y*.456*s,.326*s,.326*s,.080*s,ceramic,.052*s,False)
        disc(Y*.488*s,.304*s,walnut,.057*s)
        for j in range(2):
            with local((0,(.326+.049*j)*s,0),pitch=90):
                arc((0,0,0),(.283+.010*j)*s,0,2*pi,.009*s,ivory,.067*s)
        for j in range(leaves):
            a=j*2.3997+rng.uniform(-.13,.13)
            c=rgb(rng.choice(['176952','0E523A','699B48','609447','237744','20875C']))
            f=j/max(1,leaves-1)
            totalheight=1.82-.915*f+rng.uniform(-.095,.081)
            length=.26+.43*f+rng.uniform(-.012,.053)
            width=rng.uniform(.097,.158)
            # Upright stems topped by long, arched leaves
            with local((0,.478*s,0),yaw=np.rad2deg(a)):
                root=A([0,.536*totalheight,.34*length])
                top=A([0,totalheight,length])
                line((0,0,.032*s),root*s,.015*s,'467435',.133*s)
                def mid(t):
                    return root*(1-t)+t*top+Y*(.18+.19*f)*sin(pi*t)
                for k in range(10):
                    t=(k+.5)/10
                    center=mid(t)
                    delta=mid(t+.05)-mid(t-.05)
                    u=unit(delta)
                    w=width*np.power(sin(pi*t),.69)
                    line(mid(t-.05)*s,mid(t+.05)*s,.009*s,'93A361',.2*s)
                    for sign in [-1,1]:
                        v=unit(X*sign+.26*np.cross(X,u))
                        emit((center+v*.48*w)*s,u,v,.729*s*np.linalg.norm(delta),.57*w*s,.015*s,
                             c*(1.035+.10*sign+.12*t)*rng.uniform(.982,1.02))
planter((-2.376,0,-.607),.975,'D85F38')
planter((-2.186,0,1.066),.542,'E69928',12)
planter((2.405,0,-.969),.455,'18615C',9)
count('plants')
# Transparent to the renderer: visibility and gentle contact shading are baked into DC.
data=np.vstack(pieces)
pos=data[:,:3]
u,v=data[:,3:6],data[:,6:9]
n=np.cross(u,v)
sigma,op=data[:,9:12],data[:,12]
color=data[:,13:16]
assert np.all(np.abs(np.linalg.norm(n,axis=1)-1)<1e-6)
def shadow(light,cell=.096):
    # Nearest projected surface along a sampled light direction
    w=unit(A(light))
    t=unit(np.cross(w,Z))
    e=unit(np.cross(w,t))
    xy=np.einsum("ij,jk->ik",pos,np.stack((t,e),axis=1))/cell
    depth=np.einsum("ij,j->i",pos,w)
    ij=np.floor(xy+rng.uniform(0,1,2)).astype(int)
    ij-=ij.min(axis=0)
    address=ij[:,0]*(1+ij[:,1].max())+ij[:,1]
    peak=np.full(1+address.max(),-1e4)
    np.maximum.at(peak,address,depth)
    return (peak[address]-depth>.162).astype(float)
sun=unit(A([-.69,1,.32]))
occlusion=np.mean([shadow(sun+rng.normal(0,.105,3),rng.uniform(.101,.159)) for _ in range(22)],axis=0)
sky=np.mean([shadow((.67*cos(a),1,.67*sin(a)),.134) for a in np.arange(12)*pi/6],axis=0)
diffuse=np.maximum(0,np.einsum("ij,j->i",n,sun))
shade=.831+.167*diffuse+.039*n[:,1]+.031*n[:,2]-.141*occlusion-.086*sky
shade=np.where((sigma[:,1]-sigma[:,2])<.0001,.952,shade)
x,y,z=pos.T
for cx,cz,rx,rz,k in [(-.66,-1.03,1.46,.571,.36),(1.881,.34,.545,.55,.31),
                       (-.218,.453,.435,.444,.34),(-2.38,-.61,.39,.403,.41),
                       (-2.19,1.07,.209,.235,.36),(2.41,-.97,.213,.222,.36),(1.06,-.99,.225,.224,.45)]:
    shade*=1-k*np.exp(-((x-cx)/rx)**2-((z-cz)/rz)**2)*(np.abs(y)<.045)
color*=shade[:,None]*rng.normal(1,.01,(len(pos),1))
bulb=A([.545,1.31,-.621])
glow=np.exp(-np.sum(((pos-bulb)/.495)**2,axis=-1))
color+=glow[:,None]*[.37,.264,.085]
color=np.clip(color,.015,1)
# Matrix columns are local ellipsoid axes. The largest eigenvector gives wxyz
# even for half turns, for which simply dividing by the quaternion trace fails.
r=np.stack((u,v,n),axis=2)
m=np.zeros((len(r),4,4))
m[:,0,0]=np.trace(r,axis1=1,axis2=2)
m[:,0,1]=r[:,2,1]-r[:,1,2]
m[:,0,2]=r[:,0,2]-r[:,2,0]
m[:,0,3]=r[:,1,0]-r[:,0,1]
m[:,1:,0]=m[:,0,1:]
m[:,1:,1:]=r+r.transpose(0,2,1)-np.eye(3)*m[:,0,0,None,None]
q=np.linalg.eigh(m)[1][:,:,-1]
q[q[:,0]<0]*=-1
assert np.max(np.abs(np.linalg.norm(q,axis=1)-1))<1e-6
assert np.all(sigma>0)
names='x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
matrix=np.ascontiguousarray(np.column_stack([pos,(color-.5)/.28209479177387814,np.log(op/(1-op)),np.log(sigma),q]),dtype='<f4')
assert np.all(np.isfinite(matrix))
vertices=matrix.view(np.dtype([(name,'<f4') for name in names])).ravel()
output=Path(__file__).with_name('diorama.ply')
PlyData([PlyElement.describe(vertices,'vertex')],text=False,byte_order='<').write(output)
check=PlyData.read(output)['vertex']
assert check.count==len(vertices) and np.array_equal(check.data,vertices)
print('bounds',pos.min(axis=0),pos.max(axis=0),'sigmas',sigma.min(),sigma.max())
print(output,check.count,output.stat().st_size)
