#pragma once
#include <type_traits>

// HIP on some Windows driver configurations does not expose 3D image objects.
// Provide a software sampler with the exact normalized half-texel convention
// and periodic X/Z addressing, preserving the field's boundary behaviour.
struct GpuTexture {
    GP(TextureObject_t) native{};
    const void* linear{};
    int w{}, h{}, d{}, format{}, tileY{};  // 0=R8, 1=R32F, 2=RGBA8
};

D int texIndex(int i, int n, bool wrap) {
    return wrap ? ((i % n + n) % n) : max(0, min(n - 1, i));
}

struct TexAxis {
    int a, b;
    float t;
};

D TexAxis texAxis(float p, int n, bool wrap) {
    p = wrap ? p - floorf(p) : fminf(1.f, fmaxf(0.f, p));
    float q = p * n - .5f;
    int i = static_cast<int>(floorf(q));
    return {texIndex(i, n, wrap), texIndex(i + 1, n, wrap), q - i};
}

D float4 texRead(GpuTexture s, int x, int y, int z) {
    int i = (z * s.h + y) * s.w + x;
    if (s.format == 0)
        return make_float4(static_cast<const unsigned char*>(s.linear)[i] * (1.f / 255), 0, 0, 1);
    if (s.format == 1)
        return make_float4(static_cast<const float*>(s.linear)[i], 0, 0, 1);
    uchar4 p = static_cast<const uchar4*>(s.linear)[i];
    return make_float4(p.x * (1.f / 255), p.y * (1.f / 255), p.z * (1.f / 255), p.w * (1.f / 255));
}

D float4 texLerp(float4 a, float4 b, float t) {
    return make_float4((b.x-a.x)*t+a.x, (b.y-a.y)*t+a.y, (b.z-a.z)*t+a.z, (b.w-a.w)*t+a.w);
}

D float4 sampleLinear(GpuTexture s, float x, float y, float z) {
    TexAxis a = texAxis(x, s.w, true), b = texAxis(y, s.h, s.tileY != 0),
            c = texAxis(z, s.d, true);
    float4 t0 = texLerp(texLerp(texRead(s,a.a,b.a,c.a),texRead(s,a.b,b.a,c.a),a.t),
                        texLerp(texRead(s,a.a,b.b,c.a),texRead(s,a.b,b.b,c.a),a.t),b.t);
    float4 t1 = texLerp(texLerp(texRead(s,a.a,b.a,c.b),texRead(s,a.b,b.a,c.b),a.t),
                        texLerp(texRead(s,a.a,b.b,c.b),texRead(s,a.b,b.b,c.b),a.t),b.t);
    return texLerp(t0,t1,c.t);
}

template<typename T> D T sample3D(GpuTexture s, float x, float y, float z) {
    if (s.native) return tex3D<T>(s.native,x,y,z);
    float4 v = sampleLinear(s,x,y,z);
    if constexpr (std::is_same_v<T,float>) return v.x;
    else return v;
}
