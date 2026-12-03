(() => {
  const el = id => document.getElementById('placement-' + id);
  const dialog = document.getElementById('placement-dialog');
  const canvas = el('canvas'), ctx = canvas.getContext('2d');
  let photo, zones, selected, drag, endpoint;
  const names = {makhi:'Makhi', border:'Border', paan:'Back motif', saya:'Saya', kurta:'Kurta'};
  function redraw() {
    ctx.drawImage(photo, 0, 0, canvas.width, canvas.height);
    const scale = canvas.width / canvas.getBoundingClientRect().width;
    zones.forEach((z, index) => {
      if (!z.points.length) return;
      ctx.beginPath();
      z.points.forEach(([x,y], i) => ctx[i ? 'lineTo' : 'moveTo'](x*canvas.width,y*canvas.height));
      if (!['border','makhi'].includes(z.kind)) ctx.closePath();
      ctx.strokeStyle = index === selected ? '#f65d11' : '#00838c';
      ctx.lineWidth = ['border','makhi'].includes(z.kind) ? Math.max(scale,z.width*canvas.width) : scale*2;
      ctx.globalAlpha = .65;
      ctx.stroke();
      ctx.globalAlpha = 1;
      if (index === selected) z.points.forEach(([x,y]) => {
        ctx.beginPath(); ctx.arc(x*canvas.width,y*canvas.height,3*scale,0,Math.PI*2); ctx.fillStyle='#fff'; ctx.fill(); ctx.lineWidth=scale; ctx.stroke();
      });
    });
  }
  function sync() {
    el('list').replaceChildren(...zones.map((z,i) => new Option((i+1)+' · '+names[z.kind],i)));
    el('list').selectedIndex = selected;
    if (zones[selected]) {
      el('kind').value = zones[selected].kind;
      el('width').value = +(zones[selected].width * 100).toFixed(2);
    }
    redraw();
  }
  function add() {
    zones.push({kind:el('kind').value,width:Number(el('width').value)/100,points:[]});
    selected = zones.length-1; sync();
  }
  el('new').onclick = add;
  el('list').onchange = () => { selected=el('list').selectedIndex; sync(); };
  el('remove').onclick = () => { if(selected>=0) zones.splice(selected,1); selected=zones.length-1; sync(); };
  el('undo').onclick = () => { zones[selected]?.points.pop(); redraw(); };
  el('kind').onchange = () => { if(zones[selected]) zones[selected].kind=el('kind').value; sync(); };
  el('width').oninput = () => { if(zones[selected]) zones[selected].width=Number(el('width').value)/100; redraw(); };
  el('zoom').onchange = () => { canvas.style.width=el('zoom').value+'%'; redraw(); };
  function position(event) {
    const r=canvas.getBoundingClientRect();
    return [(event.clientX-r.left)/r.width,(event.clientY-r.top)/r.height].map(v=>Math.max(0,Math.min(1,v)));
  }
  canvas.onpointerdown = event => {
    if (!zones[selected]) add();
    const points=zones[selected].points, p=position(event), r=canvas.getBoundingClientRect();
    drag=points.findIndex(q => Math.hypot((q[0]-p[0])*r.width,(q[1]-p[1])*r.height)<8);
    if(drag<0) { points.push(p); drag=points.length-1; }
    canvas.setPointerCapture(event.pointerId); redraw();
  };
  canvas.onpointermove = event => { if(drag!=null) {zones[selected].points[drag]=position(event); redraw();} };
  canvas.onpointerup = canvas.onpointercancel = () => { drag=null; };
  el('close').onclick = () => dialog.close();
  document.getElementById('edit-placement').onclick = async () => {
    try {
      endpoint='/api/gemini/session/'+state.sessionId+'/placement/'+state.currentView;
      const result=await apiJson(endpoint);
      photo=new Image(); photo.src=state.baseUrls[state.currentView]; await photo.decode();
      canvas.width=photo.naturalWidth; canvas.height=photo.naturalHeight;
      zones=result.layout.zones; drag=null; selected=zones.length ? 0 : -1;
      el('mode').value=result.layout.mode; el('default').checked=false;
      el('zoom').value='100'; canvas.style.width='100%';
      el('msg').textContent=zones.length && !result.locked ? 'Check the outfit layout against this photo before locking.' : '';
      dialog.showModal(); sync();
    } catch(e) { toast(e.message,true); }
  };
  el('save').onclick = async () => {
    el('save').disabled=true;
    try {
      await apiJson(endpoint,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({
        layout:{mode:el('mode').value,zones:zones.filter(z=>z.points.length)},outfit_default:el('default').checked
      })});
      dialog.close(); await applyCustomization();
    } catch(e) { el('msg').textContent=e.message; }
    finally { el('save').disabled=false; }
  };
})();
