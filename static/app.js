const $ = id => document.getElementById(id);
let fitPoints=[], calibrationMode=false, photoObjectUrl=null;
let catalog={fabrics:[],designs:[]}, photoBlob=null, photoName='photo.png', selected={fabric:null,design:null,color:'original'}, previewUrl=null, timer=null;
async function load(){
  const r=await fetch('/api/catalog'); catalog=await r.json();
  if(!selected.fabric) selected.fabric=catalog.fabrics[0]?.id;
  if(!selected.design) selected.design=catalog.designs[0]?.id;
  drawChoices('fabrics','fabric');drawChoices('designs','design');updateSummary();
}
function drawChoices(target,kind){
 const arr=kind==='fabric'?catalog.fabrics:catalog.designs;
 $(target).innerHTML=arr.map(a=>`<button class="choice ${selected[kind]===a.id?'selected':''}" data-id="${a.id}"><img src="${a.image_url}" alt=""><span>${escapeHtml(a.name)}</span></button>`).join('')||'<p class="help">No items yet — ask admin to upload some.</p>';
 $(target).querySelectorAll('button').forEach(b=>b.onclick=()=>{selected[kind]=b.dataset.id;drawChoices(target,kind);updateSummary();renderSoon()});
}
function escapeHtml(s){return s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function updateSummary(){ $('fabricname').textContent=catalog.fabrics.find(a=>a.id===selected.fabric)?.name||'—'; $('designname').textContent=catalog.designs.find(a=>a.id===selected.design)?.name||'—'; $('colorname').textContent=selected.color==='original'?'Original':selected.color; }
async function useSample(){const r=await fetch('/static/sample-person.png');photoBlob=await r.blob();photoName='sample-person.png'; $('filelabel').textContent='Sample model loaded';startCalibration();}
$('example').onclick=useSample;
$('photo').onchange=()=>{const file=$('photo').files[0];if(!file)return;if(file.size>12*1024*1024){alert('Max photo size 12MB');return;}photoBlob=file;photoName=file.name;$('filelabel').textContent=file.name;startCalibration();};
$('dropzone').ondragover=e=>e.preventDefault();$('dropzone').ondrop=e=>{e.preventDefault();const f=e.dataTransfer.files[0];if(f?.type.startsWith('image/')&&f.size<=12*1024*1024){photoBlob=f;photoName=f.name;$('filelabel').textContent=f.name;startCalibration();}};
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('selected',x===b));['fabric','design','fit'].forEach(x=>$(x+'-panel').classList.toggle('hidden',x!==b.dataset.tab));});
document.querySelectorAll('[data-color]').forEach(b=>b.onclick=()=>{selected.color=b.dataset.color;document.querySelectorAll('[data-color]').forEach(x=>x.classList.toggle('selected',x===b));updateSummary();renderSoon();});
['size','x','y'].forEach(x=>$(x).oninput=()=>{ $('sizeval').textContent=$('size').value+'%';$('xval').textContent=$('x').value;$('yval').textContent=$('y').value;renderSoon()});
$('reset').onclick=()=>{['size','x','y'].forEach((x,i)=>$(x).value=i===0?100:0);$('size').dispatchEvent(new Event('input'));};
function startCalibration(){fitPoints=[];calibrationMode=true;updatePoints();if(photoObjectUrl) URL.revokeObjectURL(photoObjectUrl);photoObjectUrl=URL.createObjectURL(photoBlob);$('fitphoto').src=photoObjectUrl;$('fitlayer').classList.add('active');$('status').textContent='Mark fitting points';$('download').disabled=true;}
$('calibrate').onclick=()=>{if(!photoBlob)return alert('Upload a photo first');startCalibration();};
$('clearpoints').onclick=()=>{fitPoints=[];updatePoints();$('fitlayer').classList.add('active');};
$('fitphoto').onclick=e=>{if(!calibrationMode)return; const r=e.target.getBoundingClientRect();fitPoints.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);updatePoints();if(fitPoints.length===3){calibrationMode=false;$('fitlayer').classList.remove('active');renderSoon();}};
function updatePoints(){let names=['Left shoulder','Right shoulder','Kurta hem'];$('fitmarkers').innerHTML='';$('pointstatus').textContent=fitPoints.length===3?'Three fitting points marked.':'Mark '+names[fitPoints.length]+' on the photograph ('+fitPoints.length+'/3).';const r=$('fitphoto').getBoundingClientRect(); const parent=$('fitlayer').getBoundingClientRect();fitPoints.forEach((p,i)=>{let m=document.createElement('span');m.className='fitpoint';m.style.left=(r.left-parent.left+r.width*p[0])+'px';m.style.top=(r.top-parent.top+r.height*p[1])+'px';let label=document.createElement('b');label.textContent=names[i];m.appendChild(label);$('fitmarkers').appendChild(m);});}
function renderSoon(){if(fitPoints.length!==3){$('status').textContent='Mark 3 fitting points first';return;}clearTimeout(timer);timer=setTimeout(render,220);}
let renderSeq=0;
async function render(){if(!photoBlob||!selected.fabric||!selected.design)return;const seq=++renderSeq; $('loading').classList.remove('hidden');$('status').textContent='Rendering…';const form=new FormData();form.append('photo',photoBlob,photoName);form.append('fabric_id',selected.fabric);form.append('design_id',selected.design);form.append('size',+$('size').value/100);form.append('x_offset',$('x').value);form.append('y_offset',$('y').value);form.append('embroidery_color',selected.color);form.append('anchors',JSON.stringify(fitPoints));try{const r=await fetch('/api/preview',{method:'POST',body:form});if(!r.ok)throw new Error((await r.json()).detail||'Preview failed');const blob=await r.blob();if(seq!==renderSeq)return;const u=URL.createObjectURL(blob);$('preview').src=u;if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=u;$('download').disabled=false;$('status').textContent='Preview ready';}catch(e){if(seq===renderSeq){$('status').textContent='Unable to render';alert(e.message);}}finally{if(seq===renderSeq)$('loading').classList.add('hidden')}}
$('download').onclick=()=>{if(!previewUrl)return;const a=document.createElement('a');a.href=previewUrl;a.download='bohra-kurta-saya-preview.png';a.click();};
load().catch(e=>{$('status').textContent='Catalogue unavailable';console.error(e)});
