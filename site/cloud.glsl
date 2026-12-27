#version 300 es
precision highp float;
precision highp sampler3D;
precision highp sampler2D;

uniform sampler3D field, fine, probes, sunVolume, sunBlur;
uniform sampler2D noiseMap, history, seaShadow;
uniform bool moving;
uniform float warmth;
uniform vec2 resolution;
uniform vec3 origin, previousOrigin;
uniform mat3 camera, previousCamera;
uniform vec3 sun;
uniform float dusk, time, jitter, stepScale, reuse, split, oldSplit;
out vec4 frag;

const vec3 size = vec3(12288.,4096.,12288.);
const float extinction = .072;
const float horizon = 30000.;

float sat(float x){return clamp(x,0.,1.);}
float sq(float x){return x*x;}
float hash(vec2 p){
    return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715))));
}
float noise(vec2 p){return textureLod(noiseMap,(p+.5)/256.,0.).r;}

// NETWORK

// Strands of thin ice above the cumulus layer, projected on a high sky dome.
float cirrus(vec3 rd){
    vec2 p = rd.xz/(.12+max(0.,rd.y));
    p = mat2(.93,.37,-.37,.93)*p*vec2(1.48,4.8);
    vec2 wind=vec2(time*.016,0.);
    p+=vec2(1.12,1.47)*noise(.68*p+wind)+.38*noise(1.43*p);
    float f = noise(p);
    p.x*=.62;
    f+=.47*noise(p*3.15+wind)+.26*noise(p*7.8)+.15*noise(p*16.)+.085*noise(p*32.);
    return smoothstep(1.038,1.75,f)*smoothstep(.012,.24,rd.y);
}
vec3 sky(vec3 rd,float mu,vec3 air){
    float y=max(rd.y,0.);
    vec3 middle=mix(vec3(.217,.447,.742),vec3(.414,.516,.69),dusk);
    vec3 top=mix(vec3(.059,.194,.409),vec3(.207,.303,.512),dusk);
    vec3 blue=mix(middle,top,smoothstep(.06,.9,y));
    blue=mix(air,blue,1.-exp(-y*6.7));
    float haze=pow(max(mu,0.),6.);
    blue+=vec3(.051,.033,.024)*haze;
    float wisps=cirrus(rd);
    blue=mix(blue,mix(vec3(.985,.973,.943),vec3(1.,.867,.755),dusk),wisps*(.57+.4*haze));
    float d2=max(0.,2.-2.*mu);
    vec3 halo=vec3(1.,.86,.65)*(.010/(.064+d2)+.000024/(.00065+d2));
    return min(vec3(.995,.965,.911),blue+halo)+vec3(2.2,1.96,1.64)*(1.-smoothstep(.000025,.000053,d2));
}
vec3 water(vec3 rd,float mu,vec3 air,float seaDist){
    vec2 p=origin.xz+rd.xz*seaDist;
    vec2 seaUV=p/size.xz;
    float shade=textureLod(seaShadow,seaUV,1.05).g;
    float penumbra=textureLod(seaShadow,seaUV,2.55).g;
    float light=.42+.58*mix(shade,penumbra,.45);
    float range=exp(-seaDist*.000043);
    vec2 wind=vec2(time*.44,time*.16);
    vec2 uv=p*vec2(.087,.23);
    float n=noise(uv*.18+wind*.2)*.32
        +noise(uv*.51-wind*.5)*.28+noise(uv+wind)*.24
        +noise(uv*2.8-wind)*.16;
    float slope=clamp(-rd.y,0.,1.);
    float fresnel=pow(1.-slope,5.);
    vec3 base=mix(vec3(.065,.235,.411),vec3(.264,.425,.614),fresnel);
    base=mix(base, vec3(.295,.4,.472),dusk*.65);
    base*=.34+.73*light+.48*(n-.5);
    vec3 refl=reflect(rd,vec3(0.,1.,0.));
    float glint=clamp(dot(refl,sun),0.,1.);
    float rough=exp(-max(0.,1.-glint)*47.);
    // The sun's reflection spreads vertically on the projected wave field.
    float crossSun=dot(rd.xz,vec2(sun.z,-sun.x));
    float across=exp(-sq(crossSun)/(.002+.014*slope));
    float lobe=across*exp(-sq(refl.y-sun.y)*6.8);
    float flecks=smoothstep(.55-.24*lobe,.77-.25*lobe,n);
    base+=mix(vec3(.96,.913,.85),vec3(1.,.833,.59),dusk)*light*
          (flecks*(.062+.67*lobe+.17*rough)+.079*rough);
    return mix(air,base,range);
}
float density(vec3 p){
    float d=textureLod(field,p/size,0.).r;
    if(d<.0001) return 0.;
    float r=textureLod(fine,p/600.,0.).r;
    return sat(1.4*d-.84*r);
}
float sunDepth(vec3 p,float seed){
    vec3 q=(p+sun*420.)/size;
    float tail=moving ? textureLod(sunVolume,q.xzy,0.).r : textureLod(probes,q,0.).g;
    float tau=36.*tail*tail;
    // Five stratified taps. The shortest interval is nearest the scatterer.
    for(int i=0;i<5;i++){
        float lo=sq(float(i))*16.8,hi=sq(float(i+1))*16.8;
        tau+=density(p+sun*mix(lo,hi,seed))*(hi-lo)*extinction;
        seed=fract(seed+.61803399);
    }
    return tau;
}
float hg(float mu, float g){
    float d=1.+g*g-2.*g*mu;
    return (1.-g*g)*inversesqrt(d)/d;
}
void main(){
    vec2 uv=gl_FragCoord.xy/resolution;
    float aspect=resolution.x/resolution.y;
    vec2 xy=(uv-.5)*vec2(aspect,1.);
    vec3 rd=normalize(camera*vec3(xy,1.));
    float mu=clamp(dot(rd,sun),-1.,1.);
    float hg2=.9*hg(mu,.78)+.1*hg(mu,-.24);
    float angle=sqrt(.5*(1.-mu));
    float glow=pow(max(mu,0.),12.);
    float seaDist=origin.y/max(-rd.y,1e-6);
    vec3 air=mix(vec3(.742,.837,.916),vec3(.824,.79,.736),dusk)
            +vec3(.147,.099,.059)*glow;
    vec3 background=rd.y>=0.?sky(rd,mu,air):water(rd,mu,air,seaDist);
    background=mix(air,background,smoothstep(.0,.069,abs(rd.y)));
    float slope=abs(rd.y)<1e-6?1e-6:rd.y;
    vec2 slab=(vec2(344.,4040.)-origin.y)/slope;
    float end=min(min(horizon,seaDist),max(slab.x,slab.y));
    float t=max(0.,min(slab.x,slab.y));
    float xi=fract(hash(gl_FragCoord.xy)+jitter);
    float lightSeed=fract(hash(gl_FragCoord.yx+27.)+fract(jitter*3.));
    float T=1., z=0.;
    vec3 sum=vec3(0.);
    vec3 sunColor=mix(vec3(1.,.831,.607),vec3(1.,.742,.487),dusk);
    vec3 diffuse=mix(vec3(1.,.901,.77),vec3(1.,.762,.545),dusk);
    vec3 skylight=mix(vec3(.76,.86,1.12),vec3(.82,.837,.984),dusk);
    if(moving){
        sunColor*=mix(vec3(1.),vec3(1.42,.82,.36),warmth);
        diffuse*=mix(vec3(1.),vec3(1.42,.89,.48),warmth);
        skylight*=mix(vec3(1.),vec3(1.08,.96,.87),warmth);
        air+=vec3(.18,.015,-.18)*warmth;
    }
    for(int i=0;i<176;i++){
        if(t>=end || T<.009)break;
        vec3 start=origin+t*rd;
        vec4 a=textureLod(probes,start/size,0.);
        float distanceToCloud=(.625-a.x)*2048.;
        if(distanceToCloud>124.){
            t+=distanceToCloud-72.;
            continue;
        }
        float stepSize=stepScale*clamp(8.+.0048*t,9.,94.);
        vec3 p=start+rd*(xi*stepSize);
        t+=stepSize;
        float rho=density(p);
        if(rho<=.0004) continue;
        a=textureLod(probes,p/size,0.);
        float tau=sunDepth(p,lightSeed);
        float direct=hg2*exp(-tau);
        vec2 bounce=vec2(0.);
#ifdef NEURAL
        if(uv.x>=split){
            if(moving) a.ba=textureLod(sunBlur,(p/size).xzy,0.).rg;
            vec4 f0=vec4(1./(1.+tau),a.b,a.a,sat((a.r-.59)*4.));
            vec4 f1=vec4(rho,p.y/size.y,angle,sun.y);
            bounce=indirect(f0,f1);
        }
#endif
        vec3 ambient=mix(vec3(.005,.017,.058),vec3(.026,.037,.058),dusk);
        vec3 source=ambient+sunColor*direct*.48;
        source+=diffuse*bounce.x*.54+skylight*bounce.y*1.09;
        float opacity=1.-exp(-rho*stepSize*extinction);
        float w=T*opacity;
        sum+=source*w;
        z+=w*(t-.5*stepSize);
        T*=1.-opacity;
        lightSeed=fract(lightSeed+.382);
    }
    float alpha=1.-T;
    float cloudDist=z/max(.0001,alpha);
    vec3 clouds=sqrt(1.-exp(-1.48*sum/max(.0001,alpha)));
    float highlight=smoothstep(.49,.91,clouds.r);
    clouds+=mix(vec3(-.016,-.005,.019),vec3(.027,.022,.013),highlight)*(1.-dusk);
    clouds+=mix(vec3(-.01,-.005,.018),vec3(.026,.021,.018),highlight)*dusk;
    vec3 fog=mix(vec3(.397,.588,.827),vec3(.753,.75,.772),dusk);
    fog=mix(fog,air,sat(cloudDist/22000.+.36*glow));
    clouds=mix(clouds,fog,1.-exp(-cloudDist*(.000052+.000039*smoothstep(2000.,16000.,cloudDist))));
    if(moving)clouds+=vec3(.094,.013,-.075)*warmth;
    vec3 rgb=mix(clouds,min(background,vec3(2.)),T);
    rgb+=vec3(1.,.817,.612)*pow(max(0.,mu),65.)*(.053+dusk*.043);
    float sunSpot=1.-smoothstep(.000028,.000054,2.-2.*mu);
    rgb=mix(rgb,min(rgb,vec3(.992,.946,.876)),dusk*glow*(1.-sunSpot));
    rgb=min(rgb,vec3(1.15));
    float depth=mix(min(seaDist,60000.),cloudDist,smoothstep(.025,.5,alpha));
    // Reproject the depth of the visible scattering lobe to the last camera.
    vec3 prev=transpose(previousCamera)*((origin-previousOrigin)+depth*rd);
    prev.xy*=dot(previousCamera[2],previousCamera[2]);
    vec2 last=.5+prev.xy/max(.1,prev.z)/vec2(aspect,1.);
    vec4 old=textureLod(history,last,0.);
    float weight=reuse;
    if(prev.z<=0. || any(lessThan(last,vec2(0.))) || any(greaterThan(last,vec2(1.))) ||
       (last.x>=oldSplit)!=(uv.x>=split)) weight=0.;
    float delta=length(old.rgb-rgb);
    weight*=1.-.72*smoothstep(.25,.59,delta);
    frag=vec4(mix(rgb,old.rgb,weight),1.);
}
