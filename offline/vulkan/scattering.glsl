uint hash32(uint a){a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;return a^(a>>16);}
float rnd(inout uint s){s^=s<<13;s^=s>>17;s^=s<<5;return float(s>>8)*5.960464477539063e-8;}
const float L=12288.,H=4096.,extinction=.072;
int wrapi(int i,int m){return ((i%m)+m)%m;}
int index3(ivec3 p,ivec3 dim,bool tileY){
 p.x=wrapi(p.x,dim.x);p.z=wrapi(p.z,dim.z);p.y=tileY?wrapi(p.y,dim.y):clamp(p.y,0,dim.y-1);
 return (p.z*dim.y+p.y)*dim.x+p.x;
}
float fetch8(ivec3 p,ivec3 dim,bool detail){
 uint i=uint(index3(p,dim,detail));uint a=detail?fine[i>>2]:field[i>>2];return float((a>>((i&3u)*8u))&255u)/255.;
}
float sample8(vec3 uv,ivec3 dim,bool detail){
 vec3 p=uv*vec3(dim)-.5;ivec3 i=ivec3(floor(p));vec3 f=fract(p);
 float a=mix(fetch8(i,dim,detail),fetch8(i+ivec3(1,0,0),dim,detail),f.x);
 float b=mix(fetch8(i+ivec3(0,1,0),dim,detail),fetch8(i+ivec3(1,1,0),dim,detail),f.x);
 float c=mix(fetch8(i+ivec3(0,0,1),dim,detail),fetch8(i+ivec3(1,0,1),dim,detail),f.x);
 float d=mix(fetch8(i+ivec3(0,1,1),dim,detail),fetch8(i+ivec3(1,1,1),dim,detail),f.x);
 return mix(mix(a,b,f.y),mix(c,d,f.y),f.z);
}
float rho(vec3 p){
 vec3 uv=p/vec3(L,H,L);float d=sample8(uv,ivec3(384,128,384),false);
 if(d<=.0001)return 0.;return clamp(1.4*d-.84*sample8(20.*p/12288.,ivec3(96),true),0.,1.);
}
vec4 decodeRGBA8(uint a){return vec4(a&255u,(a>>8)&255u,(a>>16)&255u,a>>24)/255.;}
vec4 fetch4(ivec3 p,bool shape){int i=index3(p,ivec3(192,64,192),false);return decodeRGBA8(shape?shapes[i]:probes[i]);}
vec4 sample4(vec3 p,bool shape){
 vec3 uv=p/vec3(L,H,L)*vec3(192,64,192)-.5;ivec3 i=ivec3(floor(uv));vec3 f=fract(uv);
 vec4 a=mix(fetch4(i,shape),fetch4(i+ivec3(1,0,0),shape),f.x);
 vec4 b=mix(fetch4(i+ivec3(0,1,0),shape),fetch4(i+ivec3(1,1,0),shape),f.x);
 vec4 c=mix(fetch4(i+ivec3(0,0,1),shape),fetch4(i+ivec3(1,0,1),shape),f.x);
 vec4 d=mix(fetch4(i+ivec3(0,1,1),shape),fetch4(i+ivec3(1,1,1),shape),f.x);
 return mix(mix(a,b,f.y),mix(c,d,f.y),f.z);
}
float phaseHG(float mu,float g){float d=1.+g*g-2.*g*mu;return (1.-g*g)*inversesqrt(d)/d;}
float phase(float mu){return .9*phaseHG(mu,.78)+.1*phaseHG(mu,-.24);}
vec3 turn(vec3 axis,float mu,float phi){
 vec3 u=normalize(cross(axis,abs(axis.y)<.9?vec3(0,1,0):vec3(0,0,1)));
 return axis*mu+(u*cos(phi)+cross(axis,u)*sin(phi))*sqrt(max(0.,1.-mu*mu));
}
vec3 scatter(vec3 ray,inout uint rng){
 float g=rnd(rng)<.9?.78:-.24;float s=(1.-g*g)/(1.-g+2.*g*rnd(rng));float mu=(1.+g*g-s*s)/(2.*g);
 return turn(ray,mu,6.2831853*rnd(rng));
}
float sunTransmission(vec3 p){
 float tau=0.,end=(3680.-p.y)/pc.sun.y;
 for(float t=0.;t<end;){
 vec3 q=p+pc.sun.xyz*t;float gap=(.625-sample4(q,false).x)*2048.;
 if(gap>124.){t+=gap-72.;continue;}
 for(int k=0;k<12&&t<end;++k,t+=6.){tau+=rho(p+pc.sun.xyz*(t+3.))*(6.*extinction);if(tau>12.)return 0.;}
 }return exp(-tau);
}
#ifndef REFERENCE_MODE
float depthFetch(ivec3 i){return depth[index3(i,ivec3(384,128,384),false)];}
float depthSample(vec3 p){
 vec3 uv=p/vec3(L,H,L)*vec3(384,128,384)-.5;ivec3 i=ivec3(floor(uv));vec3 f=fract(uv);
 float a=mix(depthFetch(i),depthFetch(i+ivec3(1,0,0)),f.x),b=mix(depthFetch(i+ivec3(0,1,0)),depthFetch(i+ivec3(1,1,0)),f.x);
 float c=mix(depthFetch(i+ivec3(0,0,1)),depthFetch(i+ivec3(1,0,1)),f.x),d=mix(depthFetch(i+ivec3(0,1,1)),depthFetch(i+ivec3(1,1,1)),f.x);
 return mix(mix(a,b,f.y),mix(c,d,f.y),f.z);
}
#endif
vec2 path(vec3 p,vec3 ray,uint rng,int limit){
 ray=scatter(ray,rng);float intensity=0.,weight=1.;
 for(int bounce=0;bounce<limit;++bounce){
 for(;;){p+=ray*(-log(1.-rnd(rng))/extinction);if(p.y<380.||p.y>3980.)return vec2(intensity,weight*(ray.y>0.?.26+.16*ray.y:.085));if(rnd(rng)<rho(p))break;}
 weight*=.9996;
 #ifdef REFERENCE_MODE
 float trans=sunTransmission(p);
 #else
 float tau=depthSample(p+pc.sun.xyz*64.);
 if(tau<12.)for(int k=0;k<4;++k)tau+=rho(p+pc.sun.xyz*(8.+16.*k))*(extinction*16.);
 float trans=exp(-tau);
 #endif
 intensity+=weight*phase(dot(ray,pc.sun.xyz))*trans;ray=scatter(ray,rng);
 if(bounce>=(limit==512?63:255)){float kill=limit==512?.004:.0008;if(rnd(rng)<kill)break;weight*=1./(1.-kill);}
 }return vec2(intensity,0.);
}
