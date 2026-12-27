#version 300 es
precision highp float;
uniform sampler2D frame;
uniform vec2 displaySize;
out vec4 frag;
void main(){
    vec2 uv=gl_FragCoord.xy/displaySize;
    vec2 px=1./vec2(textureSize(frame,0));
    vec3 rgb=texture(frame,uv).rgb;
    vec3 blurred=(texture(frame,uv+px).rgb+texture(frame,uv-px).rgb+
                  texture(frame,uv+px*vec2(1,-1)).rgb+texture(frame,uv+px*vec2(-1,1)).rgb)*.25;
    rgb+=.28*(rgb-blurred);
    rgb*=1.016-.13*dot(uv-.5,uv-.5);
    float grain=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    frag=vec4(rgb+(grain-.5)/255.,1.);
}
