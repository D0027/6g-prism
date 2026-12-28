"""3D light room: tiles turn as the optimiser works. Author: Deepak"""
import json


def scene_html(data):
    return _HTML.replace("__D__", json.dumps(data, separators=(",", ":")))


_HTML = """<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;background:#0a0806;color:#f6ead0;font:13px Manrope,system-ui,sans-serif}
canvas{width:100%;height:500px;display:block;border-radius:20px;border:1px solid #d4af3755;cursor:grab;touch-action:pan-y}
#k{display:flex;gap:7px;flex-wrap:wrap;padding:10px 0}button{font:inherit;color:#e9c96a;background:#171209;border:1px solid #d4af3766;border-radius:30px;padding:7px 15px;cursor:pointer;transition:.25s}
button.on{background:linear-gradient(120deg,#f7e3a1,#d4a22f);color:#1a1205;box-shadow:0 0 24px #d4af3788}
#race{display:grid;gap:8px}.r{display:grid;grid-template-columns:118px 1fr 52px;gap:8px;align-items:center}.t{height:12px;border-radius:9px;background:#ffffff12;overflow:hidden}.t i{display:block;height:100%;border-radius:9px;transition:width .5s}</style>
<canvas id="c"></canvas><div id="k"><button id="ai" class="on">AI learned</button><button id="cl">Classical</button><button id="p" class="on">Play</button><button id="re">Replay</button></div><div id="race"></div>
<script>
const D=__D__,c=document.getElementById('c'),g=c.getContext('2d'),still=matchMedia('(prefers-reduced-motion: reduce)').matches;
let W,H=500,who='ai',step=still?10:0,clock=0,play=!still,yaw=-.5,drag=null,last=0,T=0,shown=D.ai[step].t.slice();
const COL=['#ffd76a','#ff8a5c','#7fe3c4','#b9a2ff'];
function size(){W=c.getBoundingClientRect().width;const d=devicePixelRatio||1;c.width=W*d;c.height=H*d;g.setTransform(d,0,0,d,0,0)}
function P(x,y,z){const co=Math.cos(yaw),si=Math.sin(yaw),a=x*co-y*si,b=x*si+y*co,f=34/(34+b*.55),s=Math.min(W/27,H/19)*f;return[W/2+a*s,H*.62+(b*.36-z)*s]}
function line(a,b,col,w){g.strokeStyle=col;g.lineWidth=w;g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()}
function poly(p,f){g.beginPath();p.forEach((q,i)=>i?g.lineTo(...q):g.moveTo(...q));g.closePath();g.fillStyle=f;g.fill()}
const race=document.getElementById('race');
const rows=[['AI learned','#ffd76a',()=>D.ai[step].r],['Classical','#ff8a5c',()=>D.cl[step].r],['300-step ceiling','#7fe3c4',()=>D.top]].map(([n,col,f])=>{const e=document.createElement('div');e.className='r';race.appendChild(e);return{e,n,col,f}});
function panel(){const max=Math.max(D.top,D.ai[10].r,D.cl[10].r)*1.05;rows.forEach(o=>{const v=o.f();o.e.innerHTML='<span>'+o.n+'</span><div class="t"><i style="width:'+(100*v/max)+'%;background:'+o.col+'"></i></div><b>'+v.toFixed(2)+'</b>'})}
function frame(now){const dt=Math.min(.05,(now-last)/1000||0);last=now;T+=dt;
 if(play){clock+=dt;if(clock>(step===10?3.5:.6)){clock=0;step=step===10?0:step+1;panel()}}
 const S=D[who][step];shown=shown.map((v,i)=>{let d=S.t[i]-v;d=Math.atan2(Math.sin(d),Math.cos(d));return v+d*(still?1:.12)});
 g.fillStyle='#0a0806';g.fillRect(0,0,W,H);
 for(let i=-12;i<=12;i+=3){line(P(i,-7,0),P(i,7,0),'#d4af3718',1)}for(let j=-7;j<=7;j+=3.5){line(P(-12,j,0),P(12,j,0),'#d4af3718',1)}
 const tile=(i)=>{const col=i%12,row=Math.floor(i/12);return[-3+col*.55,6,1.2+row*.55]};
 const bs=[-11,1,6.5];line(P(-11,1,0),P(...bs),'#d4af37',4);
 for(let i=0;i<144;i++){const[x,y,z]=tile(i),ph=shown[i],w=.25*(.35+.65*Math.abs(Math.cos(ph/2))),h=.25,l=38+28*Math.sin(ph);
  poly([P(x-w,y,z-h),P(x+w,y,z-h),P(x+w,y,z+h),P(x-w,y,z+h)],'hsl('+(38+18*Math.cos(ph))+',75%,'+l+'%)')}
 g.globalCompositeOperation='lighter';
 for(let n=8;n<144;n+=17){const p=tile(n);line(P(...bs),P(...p),'rgba(212,175,55,.13)',1);const f=(T*.7+n*.03)%1;const a=P(...bs),b=P(...p);g.fillStyle='#ffe9a8';g.fillRect(a[0]+(b[0]-a[0])*f-1.5,a[1]+(b[1]-a[1])*f-1.5,3,3)}
 D.u.forEach((u,k)=>{const s=Math.min(1,S.u[k]/5),to=P(u[0],u[1],.4);
  for(let n=k*3+2;n<144;n+=29){const a=P(...tile(n));line(a,to,COL[k]+Math.round(20+s*90).toString(16).padStart(2,'0'),.6+s*2.2);const f=(T*(.35+s)+n*.07)%1;g.fillStyle=COL[k];g.fillRect(a[0]+(to[0]-a[0])*f-2,a[1]+(to[1]-a[1])*f-2,4,4)}
  g.shadowColor=COL[k];g.shadowBlur=10+s*30;g.fillStyle=COL[k];g.beginPath();g.arc(...to,5+s*5,0,7);g.fill();g.shadowBlur=0;g.fillText('User '+(k+1)+'  '+S.u[k].toFixed(2),to[0]-28,to[1]+24)});
 g.globalCompositeOperation='source-over';
 line(P(-9,-1,0),P(9,-1,0),'#ff5a4a55',3);g.fillStyle='#ff8a7a';g.fillText('direct path blocked',...P(5,-2,0));
 g.fillStyle='#f6ead0';g.fillText('BASE STATION',...P(-12,1,7.2));g.fillText('SMART SURFACE · 144 tiles',...P(-3,6,8.4));
 g.fillStyle='#ffd76a';g.font='600 22px Manrope,sans-serif';g.fillText('Step '+step+' / 10',16,32);g.font='13px Manrope,sans-serif';g.fillText(S.r.toFixed(2)+' bit/s/Hz',16,52);
 requestAnimationFrame(frame)}
const $=id=>document.getElementById(id);
function pick(w){who=w;step=0;clock=0;play=true;$('p').classList.add('on');$('ai').classList.toggle('on',w==='ai');$('cl').classList.toggle('on',w==='cl');panel()}
$('ai').onclick=()=>pick('ai');$('cl').onclick=()=>pick('cl');$('re').onclick=()=>pick(who);$('p').onclick=()=>{play=!play;$('p').classList.toggle('on',play)};
c.onpointerdown=e=>{drag=e.clientX;c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(drag!==null){yaw=Math.max(-1,Math.min(1,yaw+(e.clientX-drag)*.006));drag=e.clientX}};c.onpointerup=()=>drag=null;
$('p').classList.toggle('on',play);addEventListener('resize',size);size();panel();requestAnimationFrame(frame);
</script>"""
