#version 300 es
precision highp float;
uniform sampler2D frame;
uniform vec2 displaySize;
uniform float warmth;
out vec4 frag;
void main(){
    vec2 uv=gl_FragCoord.xy/displaySize;
    vec2 size=vec2(textureSize(frame,0));
    vec2 px=1./size;
    // Resolve the supersampled image before enhancing local contrast.
    float base=max(0.,log2(size.y/displaySize.y));
    vec3 rgb=textureLod(frame,uv,base).rgb;
    vec3 blurred=(textureLod(frame,uv+px,0.).rgb+textureLod(frame,uv-px,0.).rgb+
                  textureLod(frame,uv+px*vec2(1,-1),0.).rgb+textureLod(frame,uv+px*vec2(-1,1),0.).rgb)*.25;
    rgb+=.34*(rgb-blurred);
    float level=log2(size.y*.011);
    float bloom=textureLod(frame,uv,level).a*.44+textureLod(frame,uv,level+1.3).a*.34
        +textureLod(frame,uv,level+2.6).a*.22;
    rgb+=vec3(1.,.89,.73)*bloom*(.04+.095*warmth);
    rgb*=1.016-.13*dot(uv-.5,uv-.5);
    float grain=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    frag=vec4(rgb+(grain-.5)/255.,1.);
}
