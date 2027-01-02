/** Generic local rendering of a custom learned network. All user assets stay in data/original. */
import { createServer } from 'node:http';
import { createReadStream, readFileSync, mkdirSync, statSync, existsSync, renameSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { randomUUID, createHash } from 'node:crypto';
import { launchBrowser, renderPage } from './headless.mjs';
import { serveSite } from './site.mjs';
const args=process.argv.slice(2), mode=args[0]??'preview';
if(!['preview','final'].includes(mode))throw Error('preview or final');
if(process.env.NC_GPU_EXCLUSIVE!=='YES')throw Error('Explicit GPU permission required');
const d='data/original', meta=JSON.parse(readFileSync(d+'/shape-meta.json'));
const provenance=JSON.parse(readFileSync(d+'/export-provenance.json'));
const network=readFileSync(d+'/network.glsl');const finish=existsSync(d+'/finish.glsl')?readFileSync(d+'/finish.glsl'):null;
const sha=createHash('sha256').update(network).digest('hex');
if(sha!==provenance.shader_sha256)throw Error('learned network mismatch');
const width=mode==='preview'?640:Number(args[1]??1280),height=Math.round(width*9/16),fps=30,samples=mode==='preview'?2:Number(args[2]??4),duration=15;
const frames=mode==='preview'?10:duration*fps;
const out=d+'/sky-cathedral.mp4',partial=d+'/sky-cathedral.part.mp4';
mkdirSync(d,{recursive:true});
if(mode==='final'&&(existsSync(out)||existsSync(partial)))throw Error('Refusing video overwrite');
let encoder=null,closed=null,next=0;
if(mode==='final'){
 encoder=spawn('ffmpeg',['-hide_banner','-loglevel','warning','-f','rawvideo','-pix_fmt','rgba','-video_size',width+'x'+height,'-framerate',String(fps),'-i','pipe:0','-vf','vflip,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-movflags','+faststart',partial],{stdio:['pipe','ignore','inherit'],windowsHide:true});await once(encoder,'spawn');closed=once(encoder,'close');
}
const token='/frames/'+randomUUID();let netRequests=0;
const server=createServer((req,res)=>{
 if(finish&&req.url==='/shaders/finish.glsl'&&req.method==='GET'){res.writeHead(200,{'Content-Type':'text/plain','Cache-Control':'no-store','Content-Length':finish.length});return res.end(finish);}
 if(req.url==='/shaders/network.glsl'&&req.method==='GET'){netRequests++;res.writeHead(200,{'Content-Type':'text/plain','Cache-Control':'no-store','Content-Length':network.length});return res.end(network);}
 if(req.method==='POST'){
  if(!encoder||req.socket.remoteAddress!=='127.0.0.1'||req.url!==token+'/'+next||Number(req.headers['content-length'])!==width*height*4||!encoder.stdin.writable)return res.writeHead(400).end();
  req.pipe(encoder.stdin,{end:false});req.on('end',()=>{next++;if(next===1||next%30===0)console.log('frame',next,'/',frames);res.writeHead(204).end();});return;
 }
 return serveSite(req,res);
});
server.listen(0,'127.0.0.1');await once(server,'listening');
const address='http://127.0.0.1:'+server.address().port;
let browser=null;
async function capture({width,height,fps,samples,start,end,token,mode,center,duration}){
 const {canvas,renderer}=window.study;const {gl,resize,draw}=renderer;
 const ext=gl.getExtension('WEBGL_debug_renderer_info'),name=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
 if(/swiftshader|llvmpipe|software/i.test(name))throw Error('software GPU rejected: '+name);
 canvas.width=width;canvas.height=height;resize(width,height);
 const pixels=new Uint8Array(width*height*4);const stats=[];let pending;
 const poseAt=(u,theta,dusk=1)=>{
  const radius=5300+320*Math.cos(u*Math.PI*2);const y=1800+400*Math.sin(u*Math.PI*2);
  const origin=[center[0]+radius*Math.sin(theta),y,center[2]-radius*Math.cos(theta)];
  const dx=center[0]-origin[0],dy=(center[1]-100)-origin[1],dz=center[2]-origin[2];
  return {origin,yaw:Math.atan2(dx,dz)*180/Math.PI,pitch:Math.atan2(dy,Math.hypot(dx,dz))*180/Math.PI,fov:55,dusk,warmth:dusk?.82:0};
 };
 for(let i=start;i<end;i++){
  let u,theta,dusk=1,split=0;
  if(mode==='preview'){u=i<8?i/8:0;theta=i<8?2*Math.PI*u:0;dusk=i===8?0:1;split=i===9?1:0;}
  else{u=i/(duration*fps-1);theta=(-.62+3.57*(u*u*(3-2*u)));}
  const pose=poseAt(u,theta,dusk);const t0=performance.now();
  for(let j=0;j<samples;j++)draw(pose,{time:i/fps,split,step:mode==='preview'?.6:.52,still:true,reset:j===0,resolve:j===samples-1});
  gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
  if(gl.isContextLost()||gl.getError())throw Error('WebGL readback failed '+i);
  let sum=0,lo=255,hi=0;for(let z=0;z<pixels.length;z+=4){let q=(pixels[z]+pixels[z+1]+pixels[z+2])/3;sum+=q;lo=Math.min(lo,q);hi=Math.max(hi,q);}
  const row={frame:i,pose,split,mean:sum/(width*height),lo,hi,render_readback_ms:performance.now()-t0};
  if(mode==='preview'){
   const c=document.createElement('canvas');c.width=width;c.height=height;const ctx=c.getContext('2d');let data=new Uint8ClampedArray(pixels.length);
   for(let y=0;y<height;y++)data.set(pixels.subarray(y*width*4,(y+1)*width*4),(height-1-y)*width*4);
   ctx.putImageData(new ImageData(data,width,height),0,0);row.jpeg=c.toDataURL('image/jpeg',.9).split(',')[1];
  }else{if(!(await fetch(token+'/'+i,{method:'POST',body:new Blob([pixels])})).ok)throw Error('encoder stopped');}
  stats.push(row);
 }
 if(pending&&!(await pending).ok)throw Error('final frame failed');return {renderer:name,stats};
}
try{
 const result={renderer:null,stats:[]};const limit=mode==='preview'?frames:90;
 for(let start=0;start<frames;start+=limit){
  browser=await launchBrowser(['--use-angle=d3d11','--disable-extensions','--disable-background-timer-throttling']);
  try{
   const page=await renderPage(browser,address);
   await page.route('**/*',route=>route.request().url().startsWith(address+'/')?route.continue():route.abort());
   const chunk=await page.evaluate(capture,{width,height,fps,samples,start,end:Math.min(start+limit,frames),token,mode,center:meta.center,duration});
   if(result.renderer&&result.renderer!==chunk.renderer)throw Error('adapter changed');
   result.renderer=chunk.renderer;result.stats.push(...chunk.stats);
   if(mode==='final'&&next!==Math.min(start+limit,frames))throw Error('chunk frame mismatch');
  }finally{await browser.close();browser=null;}
 }
 if(mode==='preview'){const {writeFileSync}=await import('node:fs');for(const row of result.stats){writeFileSync(d+'/preview-'+row.frame+'.jpg',Buffer.from(row.jpeg,'base64'));delete row.jpeg;}}
 else{encoder.stdin.end();if((await closed)[0]!==0||next!==frames)throw Error('incomplete encode');renameSync(partial,out);}
 const {writeFileSync}=await import('node:fs');writeFileSync(d+'/'+mode+'-render.json',JSON.stringify({shader_sha256:sha,network_requests:netRequests,width,height,fps,samples,finish_sha256:finish?createHash('sha256').update(finish).digest('hex'):null,...result},null,2));
 console.log('adapter',result.renderer,'frames',result.stats.length,'learned shader',sha,'requests',netRequests);
}finally{if(browser)await browser.close();server.close();if(encoder)encoder.stdin.destroy();}
