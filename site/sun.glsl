#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D field;
uniform vec3 sun;
uniform float altitude, extent, strideMeters;
out vec2 light;

// XZ slices of sun depth. The same integration also produces the higher
// resolution ocean shadow at altitude zero. No camera terms enter this pass.
void main(){
    vec2 xz=gl_FragCoord.xy/extent;
    vec3 pos=vec3(xz.x,altitude/4096.,xz.y);
    vec3 ray=sun/vec3(12288.,4096.,12288.);
    float first=max(0.,(380.-altitude)/sun.y);
    float tau=0.;
    vec3 p=pos+ray*(first+0.5*strideMeters);
    vec3 stepVector=ray*strideMeters;
    for(int i=0;i<960;i++){
        if(p.y>.91 || tau>=36.)break;
        // Average over detail erosion for the distant part of the shadow.
        float d=textureLod(field,p,0.).r;
        float rho=max(1.4*d-.456,.12*d);
        tau+=rho*strideMeters*.072;
        p+=stepVector;
    }
    light=vec2(sqrt(min(1.,tau/36.)), exp(-.55*tau));
}
