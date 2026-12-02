const $=id=>document.getElementById(id);let garment=null,stream=null,facingMode='user';
const show=n=>document.querySelectorAll('.s').forEach(s=>s.classList.toggle('on',s.id==='s-'+n));
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function load(){const d=await (await fetch('/api/catalog')).json();
 $('grid').innerHTML=d.garments.map(g=>`<button class="card" data-id="${g.id}"><img src="${g.image_url}" alt=""><span>${g.name.replace(/</g,'&lt;')}</span></button>`).join('')||'<p>No garments yet. Add garment photos in /admin.</p>';
 $('grid').querySelectorAll('.card').forEach(b=>b.onclick=()=>{garment=b.dataset.id;$('grid').querySelectorAll('.card').forEach(x=>x.classList.toggle('sel',x===b));$('open').disabled=$('up').disabled=false});}
async function openCam(mode){
 stop();
 const tries=[
  {video:{facingMode:{exact:mode},width:{ideal:1080},height:{ideal:1920}},audio:false},
  {video:{facingMode:{ideal:mode},width:{ideal:1080},height:{ideal:1920}},audio:false},
  {video:true,audio:false}
 ];
 let lastErr=null;
 for(const c of tries){try{stream=await navigator.mediaDevices.getUserMedia(c);break}catch(e){lastErr=e;if(e?.name==='NotAllowedError'||e?.name==='SecurityError')throw e}}
 if(!stream)throw lastErr||Error('Camera unavailable');
 const s=stream.getVideoTracks()[0]?.getSettings?.()||{};
 facingMode=(s.facingMode==='environment'||s.facingMode==='user')?s.facingMode:mode;
 $('v').srcObject=stream;$('v').classList.toggle('mirrored',facingMode==='user');
 $('flip').textContent=facingMode==='environment'?'Switch to front cam':'Switch to back cam';
 await $('v').play().catch(()=>{});
}
$('open').onclick=async()=>{$('err').textContent=$('err2').textContent='';try{await openCam(facingMode);show('cam')}catch(e){$('err2').textContent='Camera unavailable. Use Upload a photo instead.'}};
$('flip').onclick=async()=>{$('err').textContent='';$('flip').disabled=true;try{await openCam(facingMode==='environment'?'user':'environment')}catch(e){$('err').textContent='Could not switch camera.'}finally{$('flip').disabled=false}};
$('up').onclick=()=>$('file').click();
$('file').onchange=()=>{const f=$('file').files[0];$('file').value='';if(f)submit(f,'pick')};
$('back').onclick=()=>{stop();show('pick')};
function stop(){stream?.getTracks().forEach(t=>t.stop());stream=null}
async function submit(blob,from){
 const err=from==='cam'?$('err'):$('err2');err.textContent='';
 const f=new FormData();f.append('photo',blob,'photo.jpg');f.append('garment_id',garment);show('wait');
 try{const r=await fetch('/api/tryon',{method:'POST',body:f});if(!r.ok){const t=await r.text();let m;try{m=JSON.parse(t).detail}catch{m=t.slice(0,120)}throw Error(m||'Upload failed')}
  const {job_id}=await r.json();
  for(;;){await sleep(1500);const j=await (await fetch('/api/job/'+job_id)).json();
   if(j.status==='done'){$('out').src='/api/result/'+job_id+'.png';$('qr').src='/api/qr/'+job_id+'.png';stop();show('res');return}
   if(j.status==='error')throw Error(j.error)}
 }catch(e){err.textContent=e.message+(from==='cam'?' Please retake.':' Choose another photo.');show(from)}}
$('snap').onclick=async()=>{$('snap').disabled=true;$('err').textContent='';
 for(let i=5;i>0;i--){$('count').textContent=i;await sleep(1000)}$('count').textContent='';
 const v=$('v'),c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);
 const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',.93));$('snap').disabled=false;submit(blob,'cam')};
$('again').onclick=()=>{garment=null;$('open').disabled=$('up').disabled=true;$('grid').querySelectorAll('.card').forEach(x=>x.classList.remove('sel'));show('pick')};
fetch('/api/engine').then(r=>r.json()).then(d=>{if(d.engine==='stub')$('demo').textContent='Demo mode: no try-on engine connected, so the photo will NOT be dressed. Set TRYON_ENGINE=hf (free test), gemini or fashn (paid), then restart the server.'});
load();
