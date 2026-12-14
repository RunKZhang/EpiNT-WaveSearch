// The browser owns the scroll offset and display gains. Only a completed
// selection crosses back to Python, in seconds at the EDF file origin.
export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement;
  let view = root.querySelector('.viewer');
  if (!view) {
    view = document.createElement('div');
    view.className = 'viewer';
    view.innerHTML = `
      <style>
      .viewer {font:13px system-ui;color:var(--st-text-color);border:1px solid #85949b55;border-radius:6px;overflow:hidden}
      .tools,.lead,.axis {display:flex;align-items:center;border-bottom:1px solid #85949b44}
      .tools {padding:5px 10px;gap:10px}
      .tools span {margin-right:auto}
      select,button {font:inherit;color:inherit;border:1px solid #85949b66;border-radius:4px;background:var(--st-background-color);padding:3px;cursor:pointer}
      .axis {margin-left:165px;justify-content:space-between;font:11px monospace;padding:4px 0}
      .rows {height:max(350px,calc(100vh - 264px));overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable}
      .lead {box-sizing:border-box;height:var(--row);gap:4px}
      .lead span {width:96px;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;text-align:center}
      .lead select {width:61px;font-size:12px}
      canvas {flex:1;min-width:0;width:0;height:100%;cursor:crosshair;touch-action:none}
      </style>
      <div class="tools"><span></span><button>Reset gains</button>
      <select aria-label="Row height"><option value="48">Standard</option><option value="32">Compact</option><option value="72">Spacious</option></select></div>
      <div class="axis"></div><div class="rows"></div>`;
    root.append(view);
  }
  const rows = view.querySelector('.rows');
  const density = view.querySelector('.tools select');
  const axis = view.querySelector('.axis');
  const {lo, hi, mark} = data;
  const duration = hi-lo;
  const gainOptions = [0.25,0.5,1,1.5,2,4];
  const nodes = data.rows.map((row,i) => {
    let line = rows.children[i];
    if (!line) {
      line = document.createElement('div');
      line.className = 'lead';
      line.innerHTML = '<span></span><select></select><canvas></canvas>';
      rows.append(line);
      const [name, gain] = line.children;
      name.textContent = row.name;
      name.title = row.name+' [EDF '+row.id+']';
      gain.setAttribute('aria-label',name.title+' display gain');
      for (const g of gainOptions) gain.add(new Option(g+'×',g,false,g===1));
    }
    const [,gain,canvas] = line.children;
    const peak = row.values.reduce((m,y)=>Math.max(m,Math.abs(y)),1);
    function draw(rect=mark) {
      const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio;
      if (!w || !h) return;
      canvas.width=w*dpr; canvas.height=h*dpr;
      const ctx=canvas.getContext('2d');
      ctx.scale(dpr,dpr);
      ctx.fillStyle='#85949b33';
      for(let x=0;x<w;x+=w/6) ctx.fillRect(x,0,1,h);
      ctx.fillRect(0,h/2,w,1);
      if(rect && rect[0]===row.id) {
        ctx.fillStyle='#d5952655';
        ctx.fillRect((rect[1]-lo)*w/duration,0,(rect[2]-rect[1])*w/duration,h);
      }
      ctx.strokeStyle='#288595';
      ctx.beginPath();
      const scale=h*0.46*Number(gain.value)/peak;
      row.values.forEach((v,j)=>{
        const t=row.x ? row.x[j] : row.start+j/row.hz;
        ctx.lineTo(t*w/duration,h/2-v*scale);
      });
      ctx.stroke();
      gain.title='Display range ±'+(h/2/scale).toFixed(1)+' µV';
    }
    gain.onchange=()=>draw();
    let start=null;
    const time=e=>lo+duration*Math.max(0,Math.min(1,(e.clientX-canvas.getBoundingClientRect().left)/canvas.clientWidth));
    canvas.onpointerdown=e=>{
      if(e.button!==0) return;
      canvas.setPointerCapture(e.pointerId);
      start=time(e);
    };
    canvas.onpointermove=e=>{if(start!==null)draw([row.id,start,time(e)])};
    canvas.onpointercancel=()=>{start=null;draw()};
    canvas.onpointerup=e=>{
      if(start===null)return;
      const end=time(e);
      if(Math.abs(end-start)*row.hz>=1)
        setTriggerValue('box',[row.id,Math.min(start,end),Math.max(start,end)]);
      start=null;
    };
    return {line,gain,draw};
  });
  axis.replaceChildren();
  for(let i=0;i<=6;i++){
    const tick=document.createElement('span');
    tick.textContent=Number((lo+i*duration/6).toFixed(2))+'s';
    axis.append(tick);
  }
  function count(){
    const h=Number(density.value);
    const first=1+Math.floor(rows.scrollTop/h);
    const last=Math.min(nodes.length,Math.ceil((rows.scrollTop+rows.clientHeight)/h));
    view.querySelector('.tools span').textContent=first+'–'+last+' / '+nodes.length+' channels';
  }
  function redraw(){
    axis.style.marginRight=(rows.offsetWidth-rows.clientWidth)+'px';
    nodes.forEach(n=>n.draw());
    count();
  }
  view.style.setProperty('--row',density.value+'px');
  density.onchange=()=>{
    const first=rows.scrollTop/nodes[0].line.offsetHeight;
    view.style.setProperty('--row',density.value+'px');
    rows.scrollTop=first*Number(density.value);
    redraw();
  };
  view.querySelector('button').onclick=()=>{nodes.forEach(n=>n.gain.value='1');redraw()};
  rows.onscroll=count;
  if(mark && view.lastJump!==data.jump && data.jump){
    const i=data.rows.findIndex(r=>r.id===mark[0]);
    rows.scrollTop=(i+0.5)*Number(density.value)-rows.clientHeight/2;
  }
  view.lastJump=data.jump;
  const observer=new ResizeObserver(redraw);
  observer.observe(rows);
  return ()=>observer.disconnect();
}
