"""Interactive network viewer for the self-contained HTML report. Node positions are computed in
Python with the force-directed layout of the static network figure (Fruchterman and Reingold,
1991, Software: Practice and Experience 21:1129-1164), so the page only draws; edge classes keep
the colour and dash pattern of the static figures, readable without colour (Okabe and Ito, 2008,
Color Universal Design). Data travel as escaped JSON and reach the page only through textContent."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from html import escape
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from microtriad.errors import ConfigError, DataError
from microtriad.network import CONDITIONAL, ENV_MEDIATED, INDETERMINATE, LATENT_MEDIATED
from microtriad.network.evidence import MODERATE, STRONG, WEAK
from microtriad.report.svg import CLASS_COLORS, DASHES, NEUTRAL, SLOTS, spring_layout

CLASS_ORDER = (CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, INDETERMINATE)
CLASS_LABELS = {
    CONDITIONAL: "conditional",
    ENV_MEDIATED: "environment mediated",
    LATENT_MEDIATED: "latent mediated",
    INDETERMINATE: "indeterminate",
}
OTHER_DASH = "2 2"
LEVELS = (STRONG, MODERATE, WEAK)
FREQ_COLUMNS = ("freq_marginal", "freq_conditional", "freq_latent")
WIDTH, HEIGHT, PAD = 1000, 640, 36
HUBS = 12
EXACT_LAYOUT_MAX = 300
GRID_ITERS = 150


def _css() -> str:
    def palette(mode: int) -> str:
        bg = ("#ffffff", "#191919")[mode]
        ink = ("#191919", "#efefef")[mode]
        ink2 = ("#666666", "#9c9c9c")[mode]
        line = ("#e5e5e5", "#333333")[mode]
        slots = "".join(
            f"--mtx-k{k}:{(s if k < CLASS_COLORS else NEUTRAL)[mode]};" for k, s in enumerate(SLOTS)
        )
        return (
            f"--mtx-bg:{bg};--mtx-ink:{ink};--mtx-ink2:{ink2};--mtx-line:{line};"
            f"--mtx-accent:{SLOTS[0][mode]};--mtx-node:{NEUTRAL[mode]};"
            f"--mtx-k{len(SLOTS)}:{NEUTRAL[mode]};{slots}"
        )

    classes = "".join(
        f".mtx .c{k}{{stroke:var(--mtx-k{k})}}.mtx .f{k}{{fill:var(--mtx-k{k})}}"
        for k in range(len(SLOTS) + 1)
    )
    return (
        f".mtx{{{palette(0)}margin:16px 0 4px;padding:0;border:0;background:transparent;"
        "color:var(--mtx-ink);font:14px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif}"
        f"@media (prefers-color-scheme: dark){{.mtx{{{palette(1)}}}}}"
        ".mtx h3{font-size:15px;margin:0 0 4px}"
        ".mtx .mtx-sub{color:var(--mtx-ink2);font-size:12px;margin:0 0 6px}"
        ".mtx .mtx-note{color:var(--mtx-ink2);font-size:12px;margin:0 0 6px;font-style:italic}"
        ".mtx-controls{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;"
        "font-size:13px;margin:6px 0}"
        ".mtx-controls label{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}"
        ".mtx-group{display:inline-flex;flex-wrap:wrap;gap:4px 10px;align-items:center}"
        ".mtx input[type=search],.mtx select,.mtx button{font:inherit;font-size:13px;"
        "padding:3px 8px;border:1px solid var(--mtx-line);border-radius:6px;"
        "background:var(--mtx-bg);color:var(--mtx-ink)}"
        ".mtx button{cursor:pointer}"
        ".mtx input[type=range]{width:110px;accent-color:var(--mtx-accent)}"
        ".mtx input[type=checkbox]{accent-color:var(--mtx-accent);margin:0}"
        ".mtx :focus-visible{outline:2px solid var(--mtx-accent);outline-offset:2px}"
        ".mtx .mtx-n{color:var(--mtx-ink2);font-variant-numeric:tabular-nums}"
        ".mtx output{font-variant-numeric:tabular-nums;min-width:2.6em}"
        ".mtx-legend{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--mtx-ink2);"
        "font-size:12px;margin:0 0 6px}"
        ".mtx-legend span{display:inline-flex;align-items:center;gap:5px}"
        ".mtx-stage{position:relative;border:1px solid var(--mtx-line);border-radius:8px;"
        "overflow:hidden;background:var(--mtx-bg)}"
        ".mtx-svg{display:block;width:100%;height:auto;touch-action:none;cursor:grab;"
        "user-select:none}"
        ".mtx-svg:active{cursor:grabbing}"
        ".mtx .e{fill:none;stroke-width:1.6;stroke-opacity:.85;stroke-linecap:round}"
        ".mtx .e.sel{stroke-width:3.4;stroke-opacity:1}"
        ".mtx .h{stroke:transparent;stroke-width:9;fill:none;pointer-events:stroke;"
        "cursor:pointer}"
        ".mtx .n{fill:var(--mtx-node);stroke:var(--mtx-bg);stroke-width:1.5;cursor:pointer}"
        ".mtx .n.on{fill:var(--mtx-ink);stroke:var(--mtx-accent);stroke-width:2.5}"
        ".mtx .n.hit{stroke:var(--mtx-accent);stroke-width:2.5}"
        ".mtx .l{font-size:11px;fill:var(--mtx-ink);paint-order:stroke;stroke:var(--mtx-bg);"
        "stroke-width:3px;stroke-linejoin:round;pointer-events:none}"
        ".mtx .dim{opacity:.1}"
        ".mtx-tip{position:absolute;pointer-events:none;background:var(--mtx-bg);"
        "color:var(--mtx-ink);border:1px solid var(--mtx-line);border-radius:6px;"
        "padding:4px 8px;font-size:12px;max-width:340px;box-shadow:0 2px 8px rgba(0,0,0,.18)}"
        ".mtx-card{position:absolute;top:8px;right:8px;width:min(360px,calc(100% - 16px));"
        "max-height:calc(100% - 16px);overflow:auto;background:var(--mtx-bg);"
        "border:1px solid var(--mtx-line);border-radius:8px;padding:10px 12px;font-size:13px;"
        "box-shadow:0 4px 16px rgba(0,0,0,.2)}"
        ".mtx-card h4{margin:0 26px 6px 0;font-size:14px;overflow-wrap:anywhere}"
        ".mtx-card h4:focus{outline:none}"
        ".mtx-close{position:absolute;top:6px;right:6px;border:0!important;"
        "background:none!important;font-size:18px!important;line-height:1;"
        "padding:2px 6px!important}"
        ".mtx-card dl{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin:4px 0}"
        ".mtx-card dt{color:var(--mtx-ink2)}"
        ".mtx-card dd{margin:0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}"
        ".mtx-card ul{list-style:none;padding:0;margin:4px 0}"
        ".mtx-card li button{width:100%;text-align:left;border:0;border-radius:4px;"
        "background:none;padding:3px 4px;display:flex;gap:6px;align-items:center}"
        ".mtx-card li button:hover{background:var(--mtx-line)}"
        ".mtx-card .mtx-links{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}"
        ".mtx [hidden]{display:none!important}"
        + classes
        + "@media (prefers-reduced-motion: no-preference){.mtx .e,.mtx .n,.mtx .l,.mtx .m"
        "{transition:opacity .15s}}"
    )


SCRIPT = r"""
(function(root){
'use strict';
if(!root)return;
var NS='http://www.w3.org/2000/svg';
var D=JSON.parse(root.querySelector('script.mtx-data').textContent);
var N=D.nodes,E=D.edges,C=D.classes,W=D.w,H=D.h;
var svg=root.querySelector('.mtx-svg'),stage=root.querySelector('.mtx-stage');
var layers={};
['e','m','h','n','l'].forEach(function(k){layers[k]=svg.querySelector('g.g'+k);});
var tip=root.querySelector('.mtx-tip'),card=root.querySelector('.mtx-card');
var cardTitle=card.querySelector('h4'),cardBody=card.querySelector('.mtx-body');
var q=function(s){return root.querySelector('[data-role="'+s+'"]');};
var ctl={search:q('search'),freq:q('freq'),freqOut:q('freq-out'),ev:q('evidence'),
  only:q('only'),count:q('count'),reset:q('reset'),
  cls:[].slice.call(root.querySelectorAll('input[data-class]'))};
var RANK={strong:1,moderate:2,weak:3};
var view={k:1,x:0,y:0},sel={node:-1,edge:-1},hover=-1,raf=0,lastFocus=null;
var adj=N.map(function(){return [];});
function mk(tag,cls,parent){var x=document.createElementNS(NS,tag);
  if(cls)x.setAttribute('class',cls);parent.appendChild(x);return x;}
function fmt(v,d){
  return v===null||v===undefined?'not available':Number(v).toFixed(d===undefined?2:d);}
function num(v){return Number(v).toLocaleString('en-US');}
function short(s){return s.length>38?s.slice(0,36)+'\u2026':s;}
E.forEach(function(e,i){
  adj[e.a].push(i);adj[e.b].push(i);
  var dash=C[e.c].dash;
  e.line=mk('line','e c'+e.c,layers.e);
  if(dash)e.line.setAttribute('stroke-dasharray',dash);
  if(e.s===1){e.mark=mk('circle','m f'+e.c,layers.m);e.mark.setAttribute('r','2.6');}
  else if(e.s===-1){e.mark=mk('line','e m c'+e.c,layers.m);e.mark.style.strokeWidth='2';}
  e.hit=mk('line','h',layers.h);e.hit.setAttribute('data-e',i);
  e.rank=RANK[e.ev]||4;
});
N.forEach(function(n,i){
  n.x0=n.x;n.y0=n.y;
  n.r=3+Math.min(n.da,12)*0.4;
  n.key=(n.id+' '+n.label+' '+(n.tax||'')).toLowerCase();
  n.dot=mk('circle','n',layers.n);n.dot.setAttribute('r',n.r.toFixed(1));
  n.dot.setAttribute('data-n',i);
  n.text=mk('text','l',layers.l);n.text.textContent=short(n.label);
});
function sx(n){return n.x*view.k+view.x;}
function sy(n){return n.y*view.k+view.y;}
function seg(el,x1,y1,x2,y2){
  el.setAttribute('x1',x1.toFixed(1));el.setAttribute('y1',y1.toFixed(1));
  el.setAttribute('x2',x2.toFixed(1));el.setAttribute('y2',y2.toFixed(1));}
function draw(){
  raf=0;
  E.forEach(function(e){
    if(!e.vis)return;
    var a=N[e.a],b=N[e.b],x1=sx(a),y1=sy(a),x2=sx(b),y2=sy(b);
    seg(e.line,x1,y1,x2,y2);seg(e.hit,x1,y1,x2,y2);
    if(!e.mark)return;
    var mx=(x1+x2)/2,my=(y1+y2)/2;
    if(e.s===1){e.mark.setAttribute('cx',mx.toFixed(1));e.mark.setAttribute('cy',my.toFixed(1));}
    else{var dx=x2-x1,dy=y2-y1,len=Math.sqrt(dx*dx+dy*dy)||1,px=-dy/len*5,py=dx/len*5;
      seg(e.mark,mx-px,my-py,mx+px,my+py);}
  });
  N.forEach(function(n){
    if(!n.vis)return;
    var x=sx(n),y=sy(n);
    n.dot.setAttribute('cx',x.toFixed(1));n.dot.setAttribute('cy',y.toFixed(1));
    n.text.setAttribute('x',(x+n.r+3).toFixed(1));n.text.setAttribute('y',(y+4).toFixed(1));
  });
}
function schedule(){if(!raf)raf=window.requestAnimationFrame(draw);}
function show(el,on){el.style.display=on?'':'none';}
function classOn(c){
  if(ctl.only.checked)return C[c].key==='conditional';
  var box=ctl.cls[c];return box?box.checked:true;
}
function apply(){
  var minF=Number(ctl.freq.value),maxRank=Number(ctl.ev.value),shown=0;
  ctl.cls.forEach(function(b){b.disabled=ctl.only.checked||b.hasAttribute('data-empty');});
  N.forEach(function(n){n.vis=false;});
  E.forEach(function(e){
    e.vis=classOn(e.c)&&e.bf>=minF-1e-9&&e.rank<=maxRank;
    show(e.line,e.vis);show(e.hit,e.vis);if(e.mark)show(e.mark,e.vis);
    if(e.vis){N[e.a].vis=true;N[e.b].vis=true;shown++;}
  });
  N.forEach(function(n){show(n.dot,n.vis);});
  ctl.freqOut.textContent=minF.toFixed(2);
  ctl.freq.setAttribute('aria-valuetext',minF.toFixed(2));
  ctl.count.textContent=num(shown)+' of '+num(E.length)+' edges shown';
  highlight();schedule();
}
function highlight(){
  var text=ctl.search.value.trim().toLowerCase(),centre={},focus=null,matches=0,size=0;
  if(text){N.forEach(function(n,i){if(n.vis&&n.key.indexOf(text)>=0){centre[i]=1;matches++;}});}
  else if(sel.node>=0)centre[sel.node]=1;
  if(text||sel.node>=0){
    focus={};
    Object.keys(centre).forEach(function(k){var i=Number(k);focus[i]=1;
      adj[i].forEach(function(j){var e=E[j];if(e.vis){focus[e.a]=1;focus[e.b]=1;}});});
    size=Object.keys(focus).length;
  }
  if(sel.edge>=0&&!focus){focus={};focus[E[sel.edge].a]=1;focus[E[sel.edge].b]=1;size=2;}
  E.forEach(function(e,i){
    var lit=!focus||centre[e.a]||centre[e.b]||i===sel.edge;
    e.line.classList.toggle('dim',!lit);if(e.mark)e.mark.classList.toggle('dim',!lit);
    e.line.classList.toggle('sel',i===sel.edge);
  });
  N.forEach(function(n,i){
    var lit=!focus||focus[i]===1;
    n.dot.classList.toggle('dim',!lit);
    n.dot.classList.toggle('on',centre[i]===1||i===sel.node);
    var label=n.vis&&lit&&(n.hub||i===hover||(focus&&focus[i]===1&&size<=40));
    show(n.text,label);
  });
  if(text)ctl.count.textContent=ctl.count.textContent.split(' \u00b7 ')[0]+' \u00b7 '+
    matches+(matches===1?' taxon matches':' taxa match');
}
function centreOn(i){var n=N[i];view.x=W/2-n.x*view.k;view.y=H/2-n.y*view.k;schedule();}
function userPoint(ev){var r=svg.getBoundingClientRect();
  return {x:(ev.clientX-r.left)*W/r.width,y:(ev.clientY-r.top)*H/r.height,s:W/r.width};}
function zoom(f,ux,uy){
  var k=Math.max(0.2,Math.min(16,view.k*f));f=k/view.k;
  view.x=ux-(ux-view.x)*f;view.y=uy-(uy-view.y)*f;view.k=k;schedule();
}
function row(dl,label,value){
  var dt=document.createElement('dt'),dd=document.createElement('dd');
  dt.textContent=label;dd.textContent=value;dl.appendChild(dt);dl.appendChild(dd);return dd;
}
function swatch(c){
  var s=document.createElementNS(NS,'svg');
  s.setAttribute('width','22');s.setAttribute('height','8');
  s.setAttribute('aria-hidden','true');var l=mk('line','e c'+c,s);seg(l,1,4,21,4);
  if(C[c].dash)l.setAttribute('stroke-dasharray',C[c].dash);return s;
}
function button(text,handler,parent){
  var b=document.createElement('button');b.type='button';b.textContent=text;
  b.addEventListener('click',handler);parent.appendChild(b);return b;
}
function openCard(title){
  if(card.hidden||!card.contains(document.activeElement))lastFocus=document.activeElement;
  while(cardBody.firstChild)cardBody.removeChild(cardBody.firstChild);
  cardTitle.textContent=title;card.hidden=false;hideTip();
  try{cardTitle.focus({preventScroll:true});}catch(err){cardTitle.focus();}
}
function closeCard(){
  if(card.hidden)return;
  card.hidden=true;sel.node=-1;sel.edge=-1;highlight();
  if(lastFocus&&lastFocus.focus&&root.contains(lastFocus)){
    try{lastFocus.focus({preventScroll:true});}catch(err){lastFocus.focus();}}
  else svg.focus();
}
function edgeCard(i){
  var e=E[i],a=N[e.a],b=N[e.b];sel.edge=i;sel.node=-1;
  openCard(a.label+' \u2013 '+b.label);
  var dl=document.createElement('dl');cardBody.appendChild(dl);
  var dd=row(dl,'Class','');dd.appendChild(swatch(e.c));
  dd.appendChild(document.createTextNode(' '+C[e.c].label));
  row(dl,'Partial correlation',e.w===null?(e.s===null?'not estimated (conditional edges only)':
    (e.s>0?'positive':'negative')):(e.w>0?'+':'')+fmt(e.w));
  row(dl,'Freq. marginal',fmt(e.fm));row(dl,'Freq. conditional',fmt(e.fc));
  row(dl,'Freq. latent-adjusted',fmt(e.fl));
  row(dl,'q-value (FDR)',fmt(e.q,3));
  row(dl,'Explained by',e.xb||'\u2014');
  if(e.st!==null)row(dl,'Class stability',fmt(e.st)+(e.ns?' ('+e.ns+' scenarios)':''));
  row(dl,'Evidence',e.ev||'not assessed');
  if(e.rs)row(dl,'Reason',e.rs);
  if(e.m)row(dl,'Masked','yes: absent from the marginal network');
  row(dl,'Taxon A',a.id);row(dl,'Taxon B',b.id);
  var links=document.createElement('div');links.className='mtx-links';cardBody.appendChild(links);
  button('Taxon A: '+short(a.label),function(){nodeCard(e.a);},links);
  button('Taxon B: '+short(b.label),function(){nodeCard(e.b);},links);
  highlight();
}
function nodeCard(i){
  var n=N[i];sel.node=i;sel.edge=-1;
  openCard(n.label);
  var dl=document.createElement('dl');cardBody.appendChild(dl);
  row(dl,'ID',n.id);
  if(n.tax)row(dl,'Taxonomy',n.tax);
  if(n.prev!==null)row(dl,'Prevalence',fmt(n.prev));
  row(dl,'Edges (any class)',String(n.da));
  if(n.dc!==null)row(dl,'Conditional edges',String(n.dc));
  var inc=adj[i].slice().sort(function(x,y){return E[x].c-E[y].c||E[y].bf-E[x].bf||x-y;});
  var vis=inc.filter(function(j){return E[j].vis;});
  var h=document.createElement('p');h.className='mtx-sub';
  h.textContent='Neighbours: '+vis.length+' shown'+(inc.length>vis.length?
    ', '+(inc.length-vis.length)+' hidden by the filters':'')+'. Select one for its evidence card.';
  cardBody.appendChild(h);
  var ul=document.createElement('ul');cardBody.appendChild(ul);
  vis.forEach(function(j){
    var e=E[j],o=N[e.a===i?e.b:e.a],li=document.createElement('li');ul.appendChild(li);
    var b=button('',function(){edgeCard(j);},li);
    b.appendChild(swatch(e.c));
    b.appendChild(document.createTextNode(
      short(o.label)+' \u00b7 '+C[e.c].label+' \u00b7 '+fmt(e.bf)));
    b.setAttribute('aria-label',o.label+', '+C[e.c].label+', frequency '+fmt(e.bf));
  });
  highlight();
}
function showTip(ev,text){
  tip.textContent=text;tip.hidden=false;
  var r=stage.getBoundingClientRect(),x=ev.clientX-r.left+14,y=ev.clientY-r.top+14;
  if(x+tip.offsetWidth>r.width-4)x=Math.max(4,ev.clientX-r.left-tip.offsetWidth-10);
  if(y+tip.offsetHeight>r.height-4)y=Math.max(4,ev.clientY-r.top-tip.offsetHeight-10);
  tip.style.left=x+'px';tip.style.top=y+'px';
}
function hideTip(){tip.hidden=true;}
function setHover(i){if(hover!==i){hover=i;highlight();}}
var drag=null;
svg.addEventListener('pointerdown',function(ev){
  if(ev.button!==0)return;
  var t=ev.target,p=userPoint(ev);
  drag={n:t.hasAttribute('data-n')?Number(t.getAttribute('data-n')):-1,
    e:t.hasAttribute('data-e')?Number(t.getAttribute('data-e')):-1,
    x:p.x,y:p.y,cx:ev.clientX,cy:ev.clientY,moved:false};
  try{svg.setPointerCapture(ev.pointerId);}catch(err){}
});
svg.addEventListener('pointermove',function(ev){
  if(drag){
    if(!drag.moved&&Math.abs(ev.clientX-drag.cx)+Math.abs(ev.clientY-drag.cy)<4)return;
    drag.moved=true;hideTip();
    var p=userPoint(ev),dx=p.x-drag.x,dy=p.y-drag.y;drag.x=p.x;drag.y=p.y;
    if(drag.n>=0){N[drag.n].x+=dx/view.k;N[drag.n].y+=dy/view.k;}
    else{view.x+=dx;view.y+=dy;}
    schedule();return;
  }
  var t=ev.target;
  if(t.hasAttribute('data-n')){var i=Number(t.getAttribute('data-n')),n=N[i];
    setHover(i);showTip(ev,n.label+' \u00b7 '+n.da+(n.da===1?' edge':' edges'));}
  else if(t.hasAttribute('data-e')){var e=E[Number(t.getAttribute('data-e'))];setHover(-1);
    showTip(ev,N[e.a].label+' \u2013 '+N[e.b].label+' \u00b7 '+C[e.c].label+
      ' \u00b7 marginal '+fmt(e.fm)+', conditional '+fmt(e.fc)+', latent '+fmt(e.fl)+
      (e.ev?' \u00b7 '+e.ev+' evidence':''));}
  else{setHover(-1);hideTip();}
});
function endDrag(ev){
  if(!drag)return;
  var d=drag;drag=null;
  try{svg.releasePointerCapture(ev.pointerId);}catch(err){}
  if(d.moved||ev.type==='pointercancel')return;
  if(d.n>=0)nodeCard(d.n);else if(d.e>=0)edgeCard(d.e);else closeCard();
}
svg.addEventListener('pointerup',endDrag);
svg.addEventListener('pointercancel',endDrag);
svg.addEventListener('pointerleave',function(){if(!drag){setHover(-1);hideTip();}});
svg.addEventListener('wheel',function(ev){
  ev.preventDefault();var p=userPoint(ev);
  zoom(Math.exp(-ev.deltaY*(ev.deltaMode===1?0.05:0.0015)),p.x,p.y);
},{passive:false});
svg.addEventListener('keydown',function(ev){
  var step=40,k=ev.key,done=true;
  if(k==='ArrowLeft')view.x+=step;else if(k==='ArrowRight')view.x-=step;
  else if(k==='ArrowUp')view.y+=step;else if(k==='ArrowDown')view.y-=step;
  else if(k==='+'||k==='=')zoom(1.25,W/2,H/2);else if(k==='-'||k==='_')zoom(0.8,W/2,H/2);
  else if(k==='0'){view={k:1,x:0,y:0};}else done=false;
  if(done){ev.preventDefault();schedule();}
});
root.addEventListener('keydown',function(ev){
  if(ev.key==='Escape'&&!card.hidden){ev.preventDefault();closeCard();}
});
card.querySelector('.mtx-close').addEventListener('click',closeCard);
ctl.search.addEventListener('input',function(){sel.node=-1;highlight();});
ctl.search.addEventListener('keydown',function(ev){
  if(ev.key!=='Enter')return;ev.preventDefault();
  var text=ctl.search.value.trim().toLowerCase();if(!text)return;
  for(var i=0;i<N.length;i++){if(N[i].vis&&N[i].key.indexOf(text)>=0){
    centreOn(i);nodeCard(i);return;}}
});
[ctl.freq,ctl.ev,ctl.only].concat(ctl.cls).forEach(function(x){
  x.addEventListener('input',apply);x.addEventListener('change',apply);});
ctl.reset.addEventListener('click',function(){
  ctl.cls.forEach(function(b){b.checked=!b.hasAttribute('data-empty');});
  ctl.only.checked=false;ctl.freq.value='0';ctl.ev.value='9';ctl.search.value='';
  N.forEach(function(n){n.x=n.x0;n.y=n.y0;});
  view={k:1,x:0,y:0};hover=-1;card.hidden=true;sel.node=-1;sel.edge=-1;hideTip();apply();
});
apply();
})(document.getElementById(%ID%));
"""


def _float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 4) if math.isfinite(f) else None


def _text(v: Any) -> str | None:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


def _flag(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in ("true", "1", "yes")


def _short(taxon: str) -> str:
    parts = [p.strip() for p in taxon.split(";") if p.strip()]
    if len(parts) < 2:
        return taxon
    for p in reversed(parts):
        name = p.split("__", 1)[-1].strip()
        if name:
            return name
    return taxon


def _payload_json(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for raw, safe in (
        ("<", "\\u003c"),
        (">", "\\u003e"),
        ("&", "\\u0026"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ):
        text = text.replace(raw, safe)
    return text


def _node_table(nodes: pd.DataFrame) -> pd.DataFrame:
    ids = nodes["taxon_id"] if "taxon_id" in nodes.columns else nodes.index.to_series()
    out = pd.DataFrame(index=pd.Index([str(t) for t in ids], name="taxon_id"))
    if out.index.has_duplicates:
        dup = out.index[out.index.duplicated()][0]
        raise DataError(
            "E001",
            f"Taxon '{dup}' appears more than once in the node table.",
            "Give each taxon one row in nodes.tsv.",
        )
    for col in ("label", "taxonomy", "prevalence", "degree_conditional"):
        if col in nodes.columns:
            out[col] = nodes[col].to_numpy()
    return out


def _labels(table: pd.DataFrame, edges: pd.DataFrame, used: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    if "label" in table.columns:
        for t, v in zip(table.index, table["label"], strict=True):
            s = _text(v)
            if s is not None:
                found[t] = s
    for side in ("a", "b"):
        if f"label_{side}" in edges.columns:
            for t, v in zip(edges[f"taxon_{side}"], edges[f"label_{side}"], strict=True):
                s = _text(v)
                if s is not None and s != t:
                    found.setdefault(t, s)
    labels = {t: found.get(t, _short(t)) for t in used}
    counts = pd.Series(list(labels.values())).value_counts()
    for t in used:
        if t not in found and counts.get(labels[t], 0) > 1:
            parts = [p.strip() for p in t.split(";") if p.strip()]
            labels[t] = " · ".join(parts[-2:]) if len(parts) >= 2 else t
    return labels


def _normalized(points: np.ndarray) -> np.ndarray:
    lo = points.min(axis=0)
    span = points.max(axis=0) - lo
    scale = float(span.max())
    if scale <= 0:
        return np.full_like(points, 0.5)
    return (points - lo) / scale + (1 - span / scale) / 2


def grid_layout(
    n: int, pairs: list[tuple[int, int]], *, seed: int = 42, iters: int = GRID_ITERS
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1, (n, 2))
    if n < 2:
        return pos
    k = math.sqrt(1.0 / n)
    e = np.asarray(pairs, dtype=int).reshape(-1, 2)
    temp, cool = 0.1, 0.985 ** (300 / max(iters, 1))
    for _ in range(iters):
        disp = np.zeros((n, 2))
        near = cKDTree(pos).query_pairs(2 * k, output_type="ndarray")
        if len(near):
            d = pos[near[:, 0]] - pos[near[:, 1]]
            push = d * (k * k / ((d**2).sum(-1) + 1e-12))[:, None]
            for axis in (0, 1):
                disp[:, axis] += np.bincount(near[:, 0], push[:, axis], minlength=n)
                disp[:, axis] -= np.bincount(near[:, 1], push[:, axis], minlength=n)
        if len(e):
            d = pos[e[:, 0]] - pos[e[:, 1]]
            pull = d * ((np.sqrt((d**2).sum(-1)) + 1e-9) / k)[:, None]
            for axis in (0, 1):
                disp[:, axis] -= np.bincount(e[:, 0], pull[:, axis], minlength=n)
                disp[:, axis] += np.bincount(e[:, 1], pull[:, axis], minlength=n)
        length = np.sqrt((disp**2).sum(-1)) + 1e-9
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        np.clip(pos, 0.0, 1.0, out=pos)
        temp *= cool
    pos -= pos.min(axis=0)
    pos /= np.maximum(pos.max(axis=0), 1e-9)
    return pos


def _layout(
    used: list[str],
    pairs: list[tuple[int, int]],
    positions: Mapping[str, tuple[float, float]] | None,
    seed: int,
) -> np.ndarray:
    if positions and all(t in positions for t in used):
        pos = np.zeros((len(used), 2))
    elif len(used) <= EXACT_LAYOUT_MAX:
        pos = np.asarray(spring_layout(len(used), pairs, seed=seed), dtype=float).reshape(-1, 2)
    else:
        pos = grid_layout(len(used), pairs, seed=seed)
    if positions:
        given = [k for k, t in enumerate(used) if t in positions]
        if given:
            pts = np.asarray([positions[used[k]] for k in given], dtype=float).reshape(-1, 2)
            if not np.isfinite(pts).all():
                raise DataError(
                    "E002",
                    "Node positions contain missing or infinite coordinates.",
                    "Pass finite (x, y) pairs for every taxon in 'positions'.",
                )
            pos[given] = _normalized(pts)
    return pos


def _edge_record(rec: Mapping[Any, Any], a: int, b: int, cls: int, best: float) -> dict:
    weight = _float(rec.get("weight"))
    sign = _float(rec.get("sign"))
    if sign is None and weight is not None and weight != 0:
        sign = weight
    n_scen = _float(rec.get("n_scenarios"))
    return {
        "a": a,
        "b": b,
        "c": cls,
        "s": None if sign is None or sign == 0 else (1 if sign > 0 else -1),
        "w": weight,
        "fm": _float(rec.get("freq_marginal")),
        "fc": _float(rec.get("freq_conditional")),
        "fl": _float(rec.get("freq_latent")),
        "bf": round(best, 4),
        "q": _float(rec.get("fdr")),
        "xb": _text(rec.get("explained_by")),
        "st": _float(rec.get("class_stability")),
        "ns": None if n_scen is None else int(n_scen),
        "ev": _text(rec.get("evidence")),
        "rs": _text(rec.get("reason")),
        "m": _flag(rec.get("masked", False)),
    }


def _swatch(slot: int, dash: str) -> str:
    style = f" stroke-dasharray='{dash}'" if dash else ""
    return (
        "<svg width='22' height='8' aria-hidden='true'>"
        f"<line class='e c{slot}' x1='1' x2='21' y1='4' y2='4'{style}/></svg>"
    )


def network_explorer(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    positions: Mapping[str, tuple[float, float]] | None = None,
    seed: int = 42,
    max_edges: int = 3000,
) -> str:
    if int(max_edges) < 1:
        raise ConfigError(
            "C001",
            f"max_edges must be at least 1 (got {max_edges}).",
            "Use a positive number of edges for the interactive network.",
        )
    missing = [c for c in ("taxon_a", "taxon_b", "edge_class") if c not in edges.columns]
    if missing:
        raise DataError(
            "E007",
            f"The edge table lacks the column(s) {', '.join(missing)}.",
            "Pass 05_network/edges.tsv or evidence.tsv as written by MicroTriad.",
        )
    table = _node_table(nodes)
    head = (
        "<h3 id='{uid}-h'>Interactive network</h3>"
        "<p class='mtx-sub' id='{uid}-help'>Drag the background to pan, use the wheel to zoom "
        "and drag a taxon to move it. Select an edge or a taxon for its evidence card. "
        "Keyboard: Tab to the chart, arrows pan, + and − zoom, 0 restores the view, Escape "
        "closes the card; in the search box, Enter opens the first matching taxon.</p>"
    )
    if len(edges) == 0:
        return (
            "<section class='mtx' aria-label='Interactive network'>"
            f"<style>{_css()}</style><h3>Interactive network</h3>"
            "<p class='mtx-sub'>No edge to display.</p></section>"
        )

    work = edges.reset_index(drop=True).copy()
    work["taxon_a"] = work["taxon_a"].astype(str)
    work["taxon_b"] = work["taxon_b"].astype(str)
    freq = [
        pd.to_numeric(work[c], errors="coerce").to_numpy(dtype=float)
        for c in FREQ_COLUMNS
        if c in work.columns
    ]
    best = np.zeros(len(work))
    if freq:
        stacked = np.vstack(freq)
        best = np.where(np.isfinite(stacked), stacked, -np.inf).max(axis=0)
        best = np.where(np.isfinite(best), best, 0.0)
    work["_best"] = best
    total = len(work)
    truncated = total > max_edges
    kept = (
        work.sort_values("_best", ascending=False, kind="stable").head(int(max_edges)).sort_index()
        if truncated
        else work
    )

    ends = list(kept["taxon_a"]) + list(kept["taxon_b"])
    present = set(ends)
    used = [t for t in table.index if t in present]
    seen = set(used)
    for t in ends:
        if t not in seen:
            used.append(t)
            seen.add(t)
    index = {t: k for k, t in enumerate(used)}
    pairs = [(index[a], index[b]) for a, b in zip(kept["taxon_a"], kept["taxon_b"], strict=True)]
    pos = _layout(used, pairs, positions, seed)

    all_ends = pd.concat([work["taxon_a"], work["taxon_b"]])
    degree = all_ends.value_counts()
    cond = work["edge_class"] == CONDITIONAL
    degree_cond = pd.concat([work.loc[cond, "taxon_a"], work.loc[cond, "taxon_b"]]).value_counts()
    order = sorted(range(len(used)), key=lambda k: (-int(degree.get(used[k], 0)), k))
    hubs = set(order[:HUBS])
    labels = _labels(table, work, used)

    class_index = {c: k for k, c in enumerate(CLASS_ORDER)}
    other = len(CLASS_ORDER)
    classes = [
        {"key": c, "label": CLASS_LABELS[c], "dash": DASHES[k]} for k, c in enumerate(CLASS_ORDER)
    ]
    edge_cls = [class_index.get(str(c), other) for c in kept["edge_class"]]
    if other in edge_cls:
        classes.append({"key": "other", "label": "other", "dash": OTHER_DASH})

    node_records = []
    for k, t in enumerate(used):
        rec = table.loc[t] if t in table.index else None
        dc = _float(rec.get("degree_conditional")) if rec is not None else None
        node_records.append(
            {
                "id": t,
                "label": labels[t],
                "tax": None if rec is None else _text(rec.get("taxonomy")),
                "prev": None if rec is None else _float(rec.get("prevalence")),
                "dc": int(degree_cond.get(t, 0)) if dc is None else int(dc),
                "da": int(degree.get(t, 0)),
                "x": round(PAD + float(pos[k, 0]) * (WIDTH - 2 * PAD), 1),
                "y": round(PAD + float(pos[k, 1]) * (HEIGHT - 2 * PAD), 1),
                "hub": k in hubs,
            }
        )
    edge_records = [
        _edge_record(rec, index[rec["taxon_a"]], index[rec["taxon_b"]], c, float(rec["_best"]))
        for rec, c in zip(kept.to_dict("records"), edge_cls, strict=True)
    ]
    isolated = int(sum(1 for t in table.index if t not in present))
    payload = {
        "w": WIDTH,
        "h": HEIGHT,
        "classes": classes,
        "nodes": node_records,
        "edges": edge_records,
        "meta": {
            "total_edges": total,
            "shown_edges": len(kept),
            "truncated": truncated,
            "isolated_taxa": isolated,
            "seed": int(seed),
        },
    }
    data = _payload_json(payload)
    uid = "mtx-" + hashlib.sha1(data.encode("utf-8")).hexdigest()[:10]

    counts = pd.Series(edge_cls).value_counts()
    boxes = []
    for k, c in enumerate(classes):
        n = int(counts.get(k, 0))
        empty = " data-empty='1' disabled" if n == 0 else " checked"
        boxes.append(
            f"<label><input type='checkbox' data-class='{k}'{empty}>"
            f"{_swatch(k, str(c['dash']))}{escape(str(c['label']))} "
            f"<span class='mtx-n'>({n:,})</span></label>"
        )
    has_evidence = "evidence" in kept.columns and kept["evidence"].notna().any()
    ev_disabled = "" if has_evidence else " disabled"
    notes = []
    if truncated:
        notes.append(
            f"Showing the {len(kept):,} edges with the highest selection frequency out of "
            f"{total:,}; 05_network/edges.tsv has all of them."
        )
    if isolated:
        notes.append(f"{isolated:,} taxa without edges are not drawn.")
    note_html = f"<p class='mtx-note'>{escape(' '.join(notes))}</p>" if notes else ""
    neutral = f"<line class='e c{len(SLOTS)}' x1='1' x2='21' y1='4' y2='4'/>"
    legend = (
        "<div class='mtx-legend'>"
        f"<span><svg width='22' height='10' aria-hidden='true'>{neutral}"
        f"<circle class='f{len(SLOTS)}' cx='11' cy='4' r='2.6'/></svg>"
        "dot: positive partial correlation</span>"
        f"<span><svg width='22' height='12' aria-hidden='true'>{neutral}"
        f"<line class='e c{len(SLOTS)}' x1='11' x2='11' y1='0' y2='9' "
        "style='stroke-width:2'/></svg>"
        "bar: negative (sign estimated for conditional edges only)</span>"
        f"<span>node size: number of edges; labels: the {HUBS} most connected taxa, others "
        "on hover or selection</span></div>"
    )
    controls = (
        f"<div class='mtx-controls' role='group' aria-label='Network filters'>"
        f"<span class='mtx-group' role='group' aria-label='Edge classes'>{''.join(boxes)}</span>"
        f"<label>Evidence <select data-role='evidence'{ev_disabled}>"
        "<option value='9'>any</option><option value='2'>moderate or strong</option>"
        "<option value='1'>strong only</option></select></label>"
        "<label>Min. frequency <input type='range' data-role='freq' min='0' max='1' step='0.05' "
        "value='0' aria-label='Minimum selection frequency, highest of the three networks'>"
        "<output data-role='freq-out'>0.00</output></label>"
        "<label>Taxon <input type='search' data-role='search' size='18' "
        "placeholder='name or ID' aria-label='Search taxon'></label>"
        "<label><input type='checkbox' data-role='only'>only conditional</label>"
        "<span class='mtx-n' data-role='count' aria-live='polite'></span>"
        "<button type='button' data-role='reset'>Reset</button></div>"
    )
    groups = "".join(f"<g class='g{k}'></g>" for k in "emhnl")
    stage = (
        "<div class='mtx-stage'>"
        f"<svg class='mtx-svg' viewBox='0 0 {WIDTH} {HEIGHT}' tabindex='0' role='group' "
        f"aria-roledescription='network chart' aria-label='Network of {len(used):,} taxa and "
        f"{len(kept):,} edges' aria-describedby='{uid}-help'>{groups}</svg>"
        "<div class='mtx-tip' role='tooltip' hidden></div>"
        f"<div class='mtx-card' role='dialog' aria-modal='false' aria-labelledby='{uid}-t' "
        "hidden><button type='button' class='mtx-close' aria-label='Close card'>×</button>"
        f"<h4 id='{uid}-t' tabindex='-1'></h4><div class='mtx-body'></div></div></div>"
    )
    script = SCRIPT.replace("%ID%", json.dumps(uid))
    return (
        f"<section class='mtx' id='{uid}' aria-labelledby='{uid}-h'>"
        f"<style>{_css()}</style>{head.format(uid=uid)}{note_html}{controls}{legend}{stage}"
        f"<script type='application/json' class='mtx-data'>{data}</script>"
        f"<script>{script}</script></section>"
    )
