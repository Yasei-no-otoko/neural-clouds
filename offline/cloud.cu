// Offline baker. Positions in metres, Y up. X and Z tile every 12,288 m.
#include "gpu_backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <chrono>
#include <cerrno>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
using std::string;
using std::vector;
#define GPU(call)                                                                                 \
    do {                                                                                           \
        GP(Error_t) status = call;                                                                 \
        if (status != GP(Success)) {                                                               \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, GP(GetErrorString)(status));         \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
#define D __device__ __forceinline__
using V = float3;

D V v(float x, float y, float z) { return make_float3(x, y, z); }

D V operator+(V a, V b) { return v(a.x + b.x, a.y + b.y, a.z + b.z); }

D V operator-(V a, V b) { return v(a.x - b.x, a.y - b.y, a.z - b.z); }

D V operator*(V a, float s) { return v(a.x * s, a.y * s, a.z * s); }

D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

D V unit(V a) { return a * rsqrtf(dot(a, a)); }

D V cross(V a, V b) {
    return v(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

D float lerp(float a, float b, float u) { return (b - a) * u + a; }

D float fade(float t) { return t * t * (3.f - 2.f * t); }

D float smooth(float a, float b, float t) { return fade(__saturatef((t - a) / (b - a))); }

D unsigned hash(unsigned a) {
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    return a ^ (a >> 16);
}

D float random(unsigned &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(state >> 8) * 0x1p-24f;
}

D unsigned seed(int x, int y, int z, int n) {
    return hash(((x + n * 100) % n) + 1301u * ((y + n * 100) % n) + 312733u * ((z + n * 100) % n) +
                4118497u);
}

D float noise(V p, int n = 256) {
    V q = p * float(n);
    int x = floorf(q.x), y = floorf(q.y), z = floorf(q.z);
    float t[4];
    for (int i = 0; i < 4; ++i) {
        int b = y + (i & 1), c = z + (i >> 1);
        t[i] = lerp(float(seed(x, b, c, n)), float(seed(x + 1, b, c, n)), fade(q.x - x));
    }
    return lerp(lerp(t[0], t[1], fade(q.y - y)), lerp(t[2], t[3], fade(q.y - y)), fade(q.z - z)) *
               0x1p-31f -
           1.f;
}

D float worley(V p, int n) {
    V q = p * float(n);
    int x = floorf(q.x), y = floorf(q.y), z = floorf(q.z);
    float d = 2;
    for (int i = x - 1; i <= x + 1; i++)
        for (int j = y - 1; j <= y + 1; j++)
            for (int k = z - 1; k <= z + 1; k++) {
                unsigned s = seed(i, j, k, n);
                V r = v(i + (s & 1023) * .0009765625f, j + ((s >> 10) & 1023) * .0009765625f,
                        k + ((s >> 20) & 1023) * .0009765625f) -
                      q;
                d = fminf(dot(r, r), d);
            }
    return sqrtf(d);
}

constexpr int X = 384, Y = 128, Z = 384, N = X * Y * Z, F = 96;
constexpr float L = 12288.f, H = 4096.f, extinction = .072f;

struct Puff {
    V c, r;
};

D float wrap(float a) { return a - L * roundf(a / L); }

D V position(int i) {
    return v((i % X + .5f) * 32, ((i / X) % Y + .5f) * 32, (i / (X * Y) + .5f) * 32);
}

D V turbulence(V p, int scale) {
    return v(noise(p, scale), noise(p + v(.38, .47, .37), scale),
             noise(p + v(.55, .24, .81), scale));
}

__global__ void density(unsigned char *out, Puff *puffs, int count, int begin, int end) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;
    V p = position(i), t = p * (1 / L);
    out[i] = 0;
    if (p.y < 395 || p.y > 3980) return;
    V q = p + turbulence(t, 21) * 147 + turbulence(t, 45) * 41 + turbulence(t, 96) * 15;
    float d = -2000;
    for (int j = 0; j < count; j++) {
        Puff a = puffs[j];
        float h = q.y - a.c.y;
        if (fabsf(h) > a.r.y + 410) continue;
        V s = v(wrap(q.x - a.c.x), h * a.r.x / a.r.y, wrap(q.z - a.c.z) * a.r.x / a.r.z);
        float b = a.r.x - sqrtf(dot(s, s));
        float blend = fmaxf(0.f, 1 - fabsf(d - b) / 80);
        d = fmaxf(d, b) + 20 * blend * blend;
    }
    if (d < -420) return;
    V w = t + turbulence(t, 63) * .0019f + turbulence(t, 128) * .00085f;
    d += (0.48f - worley(w, 28)) * 320 + (0.50f - worley(w, 62)) * 191 +
         (0.49f - worley(w, 132)) * 97 + (0.50f - worley(t, 250)) * 42;
    d += 43 * noise(t, 26) + 19 * noise(t, 58) + 10 * noise(t, 127) + 4 * noise(t, 282);
    d = fminf(d, p.y - 524.f + 110 * noise(t, 19) + 65 * noise(t, 55) + 25 * noise(t, 147));
    d = fminf(d, 3530.f - p.y + 58 * noise(t, 38) + 32 * noise(t, 140));
    float rho = smooth(-68, 86, d) * (.82f + .15f * noise(t, 49) + .12f * noise(t, 13));
    out[i] = __saturatef(rho) * 255 + .5f;
}

__global__ void detail(unsigned char *out, int begin, int end) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;
    V t = v(i % F + .5f, (i / F) % F + .5f, i / (F * F) + .5f) * (1.f / F);
    V w = t + turbulence(t, 7) * .029f + turbulence(t, 16) * .014f;
    float s = .55f + (worley(w, 6) - .52f) * .83f + (worley(w, 13) - .52f) * .56f +
              (worley(t, 27) - .52f) * .24f + .12f * noise(w, 9) + .071f * noise(t, 37);
    out[i] = __saturatef(s) * 255 + .5f;
}

#include "volume_texture.cuh"

struct Scene {
    GpuTexture field, fine, tau, aux, shape;
    V sun;

    D float rho(V p) {
        float d = sample3D<float>(field, p.x / L, p.y / H, p.z / L);
        if (d <= .0001f) return 0;
        float r = sample3D<float>(fine, 20 * p.x / L, 20 * p.y / L, 20 * p.z / L);
        return __saturatef(1.4f * d - .84f * r);
    }

    D float depth(V p) { return sample3D<float>(tau, p.x / L, p.y / H, p.z / L); }

    D float4 probe(V p) { return sample3D<float4>(aux, p.x / L, p.y / H, p.z / L); }
};

__global__ void bakeDepth(Scene scene, float *tau, int begin, int end) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;
    V p = position(i);
    float sum = 0;
    for (float t = 4; p.y + t * scene.sun.y < H; t += 8)
        sum += scene.rho(p + scene.sun * t);
    tau[i] = sum * extinction * 8;
}

// The solid-angle factor 1/(4 pi) is included in the light intensity.
D float hg(float mu, float g) {
    float d = 1 + g * g - 2 * g * mu;
    return (1 - g * g) * rsqrtf(d) / d;
}

D float phase(float mu) { return .9f * hg(mu, .78f) + .1f * hg(mu, -.24f); }

D V turn(V axis, float mu, float phi) {
    V u = unit(cross(axis, fabsf(axis.y) < .9f ? v(0, 1, 0) : v(0, 0, 1)));
    return axis * mu + (u * cosf(phi) + cross(axis, u) * sinf(phi)) * sqrtf(fmaxf(0, 1 - mu * mu));
}

D V scatter(V ray, unsigned &seed) {
    float g = random(seed) < .9f ? .78f : -.24f;
    float s = (1 - g * g) / (1 - g + 2 * g * random(seed));
    float mu = (1 + g * g - s * s) / (2 * g);
    return turn(ray, mu, 6.2831853f * random(seed));
}

constexpr int count = 74000, columns = 14, threads = 128;

struct Sample {
    V p, ray;
};

__global__ void points(Scene s, Sample *samples, float *x, int light, int begin, int end) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;
    unsigned rng = hash(i + 1043 + light * count) | 1;
    V p;
    float rho;
    do {
        float a = random(rng), b = random(rng), c = random(rng);
        p = v(a * L, b * H, c * L);
        rho = s.rho(p);
        // Favor the visible boundary but include optically thick interiors.
    } while (rho < .012f || (rho > .59f && random(rng) < .76f));
    float m = random(rng);
    float mu = (i % 3 == 0) ? 1 - m * m : 2 * m - 1;
    V ray = turn(s.sun, mu, random(rng) * 6.2831853f);
    samples[i] = {p, ray};
    float4 a = s.probe(p);
    float tail = s.probe(p + s.sun * 420).y;
    float tau = tail * tail * 36;
    for (int k = 0; k < 5; k++) {
        float t0 = 420 * k * k / 25.f, t1 = 420 * (k + 1) * (k + 1) / 25.f;
        float u = random(rng);
        float a = s.rho(p + s.sun * lerp(t0, t1, u));
        float b = s.rho(p + s.sun * lerp(t0, t1, 1 - u));
        tau += .5f * (a + b) * (t1 - t0) * extinction;
    }
    float *f = x + i * columns;
    f[0] = 1 / (1 + tau);
    f[1] = a.z;
    f[2] = a.w;
    f[3] = __saturatef((a.x - .59f) * 4.f);
    f[4] = rho;
    f[5] = p.y / H;
    f[6] = sqrtf(fmaxf(0, 1 - mu) * .5f);
    f[7] = s.sun.y;
    float4 shape = sample3D<float4>(s.shape, p.x / L, p.y / H, p.z / L);
    V n = v(shape.x - .5f, shape.y - .5f, shape.z - .5f);
    f[8] = dot(n, s.sun);
    f[9] = dot(n, ray);
    f[10] = n.y;
    f[11] = shape.w;
}

// The offline image reference integrates the entire solar ray at every
// collision. Only the distance to empty space is shared with the probes.
D float sunTransmission(Scene s, V p) {
    float tau = 0;
    float end = (3680 - p.y) / s.sun.y;
    for (float t = 0; t < end;) {
        V q = p + s.sun * t;
        float gap = (.625f - s.probe(q).x) * 2048;
        if (gap > 124) {
            t += gap - 72;
            continue;
        }
        for (int k = 0; k < 12 && t < end; k++, t += 6) {
            tau += s.rho(p + s.sun * (t + 3)) * (6 * extinction);
            if (tau > 12) return 0;
        }
    }
    return expf(-tau);
}

template <int limit, bool exact = false> D float2 path(Scene s, Sample sample, unsigned rng) {
    // Backwards random walk. Skip next-event estimation at the starting
    // vertex: that is precisely the direct term evaluated in the browser.
    V p = sample.p, ray = scatter(sample.ray, rng);
    float intensity = 0, weight = 1;
    for (int bounce = 0; bounce < limit; bounce++) {
        // Woodcock tracking with a constant density majorant of one.
        for (;;) {
            p = p + ray * (-logf(1 - random(rng)) / extinction);
            if (p.y < 380 || p.y > 3980) {
                float sky = ray.y > 0 ? .26f + .16f * ray.y : .085f;
                return make_float2(intensity, weight * sky);
            }
            if (random(rng) < s.rho(p)) break;
        }
        // Preserve the long paths through the dense core. Near the lit
        // boundary, resolve the first 64 m before reading the depth grid.
        weight *= .9996f;
        float trans;
        if constexpr (exact) {
            trans = sunTransmission(s, p);
        } else {
            float tau = s.depth(p + s.sun * 64);
            if (tau < 12) {
                for (int k = 0; k < 4; k++)
                    tau += s.rho(p + s.sun * (8.f + 16 * k)) * (extinction * 16);
            }
            trans = expf(-tau);
        }
        intensity += weight * phase(dot(ray, s.sun)) * trans;
        ray = scatter(ray, rng);
        if (bounce >= (limit == 512 ? 63 : 255)) {
            constexpr float kill = limit == 512 ? .004f : .0008f;
            if (random(rng) < kill) break;
            weight *= 1 / (1 - kill);
        }
    }
    return make_float2(intensity, 0);
}

// Use independent batches so long walks do not stall a whole block of 1024.
template <int paths, int limit>
__global__ void trace(Scene scene, Sample *samples, float *data, int light, int begin) {
    int i = begin + blockIdx.x;
    unsigned index = (i + count * light) * paths + blockIdx.y * threads + threadIdx.x;
    unsigned seed = hash(index + 481121);
    float2 val = path<limit>(scene, samples[i], seed ? seed : 1);
    for (int shift = 16; shift > 0; shift /= 2) {
        val.x += shuffleDown32(val.x, shift);
        val.y += shuffleDown32(val.y, shift);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&data[i * columns + 12], val.x / paths);
        atomicAdd(&data[i * columns + 13], val.y / paths);
    }
}

template <typename T> T *alloc(size_t n) {
    T *p;
    GPU(GP(Malloc)(&p, n * sizeof(T)));
    return p;
}

template <typename T> vector<T> read(string name) {
    FILE *f = fopen(name.c_str(), "rb");
    if (!f) {
        perror(name.c_str());
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    vector<T> v(ftell(f) / sizeof(T));
    rewind(f);
    if (fread(v.data(), sizeof(T), v.size(), f) != v.size()) exit(1);
    fclose(f);
    return v;
}

template <typename T> void save(string name, T *d, int n) {
    vector<T> v(n);
    GPU(GP(GetLastError)());
    GPU(GP(Memcpy)(v.data(), d, sizeof(T) * n, GP(MemcpyDeviceToHost)));
    FILE *f = fopen(name.c_str(), "wb");
    if (!f || fwrite(v.data(), sizeof(T), n, f) != size_t(n)) exit(1);
    fclose(f);
}

template <typename T>
GpuTexture uploadTexture(const vector<T>& input, int w, int h, int depth, bool tileY = false) {
    if (input.size() != size_t(w) * h * depth) exit(1);
    GpuTexture result{};
    result.w=w; result.h=h; result.d=depth; result.tileY=tileY;
    result.format=std::is_same_v<T,unsigned char>?0:(std::is_same_v<T,float>?1:2);
    auto software=[&]() {
        auto p=alloc<T>(input.size());
        GPU(GP(Memcpy)(p,input.data(),input.size()*sizeof(T),GP(MemcpyHostToDevice)));
        result.linear=p;
        printf("Texture %dx%dx%d: software trilinear\n",w,h,depth);
        return result;
    };
    string mode=std::getenv("NC_TEXTURE_MODE")?std::getenv("NC_TEXTURE_MODE"):"auto";
    if (mode != "auto" && mode != "native" && mode != "software") {
        fprintf(stderr,"NC_TEXTURE_MODE must be auto, native or software\n"); exit(2);
    }
    if(mode=="software") return software();
#if defined(__HIPCC__)
    int available=0, device=0;
    GPU(GP(GetDevice)(&device));
    auto imageStatus=hipDeviceGetAttribute(&available,hipDeviceAttributeImageSupport,device);
    if (mode=="auto" && (imageStatus==hipErrorNotSupported || (imageStatus==hipSuccess && !available)))
        return software();
    GPU(imageStatus);
#endif
    auto channel = GP(CreateChannelDesc)<T>();
    GP(Extent) size = GP_MAKE(Extent)(w, h, depth);
    GP(Array_t) a;
    auto status=GP(Malloc3DArray)(&a, &channel, size, 0);
    if(mode=="auto" && status==GP(ErrorNotSupported)) return software();
    GPU(status);
    GP(Memcpy3DParms) copy{};
    copy.srcPtr = GP_MAKE(PitchedPtr)(const_cast<T*>(input.data()), sizeof(T) * w, w, h);
    copy.dstArray = a;
    copy.extent = size;
    copy.kind = GP(MemcpyHostToDevice);
    status=GP(Memcpy3D)(&copy);
    if(mode=="auto" && status==GP(ErrorNotSupported)) { GPU(GP(FreeArray)(a)); return software(); }
    GPU(status);
    GP(ResourceDesc) res{};
    res.resType = GP(ResourceTypeArray);
    res.res.array.array = a;
    GP(TextureDesc) tex{};
    tex.normalizedCoords = true;
    tex.addressMode[0] = tex.addressMode[2] = GP(AddressModeWrap);
    tex.addressMode[1] = tileY ? GP(AddressModeWrap) : GP(AddressModeClamp);
    tex.filterMode = GP(FilterModeLinear);
    tex.readMode = channel.f == GP(ChannelFormatKindFloat) ? GP(ReadModeElementType)
                                                           : GP(ReadModeNormalizedFloat);
    GP(TextureObject_t) t;
    status=GP(CreateTextureObject)(&t, &res, &tex, nullptr);
    if(mode=="auto" && status==GP(ErrorNotSupported)) { GPU(GP(FreeArray)(a)); return software(); }
    GPU(status);
    result.native=t;
    printf("Texture %dx%dx%d: native image object\n",w,h,depth);
    return result;
}

template <typename T>
GpuTexture loadTexture(string name, int w, int h, int depth, bool tileY = false) {
    return uploadTexture(read<T>(name), w, h, depth, tileY);
}

// Bound individual dispatches on the Windows WDDM driver (no OS/TDR changes).
// All kernel indices and RNG seeds remain the original global indices.
int dispatchChunk(const char* key, int total, int hipDefault, int cudaDefault) {
#if defined(__HIPCC__)
    int result = hipDefault;
#else
    int result = cudaDefault;
#endif
    if (const char* value = std::getenv(key)) {
        char* end = nullptr;
        errno = 0;
        long n = std::strtol(value, &end, 10);
        if (errno || end == value || *end || n < 1 || n > total) {
            fprintf(stderr, "Invalid %s (expected 1..%d)\n", key, total);
            exit(2);
        }
        result = static_cast<int>(n);
    }
    return std::min(result, total);
}

template<typename Launch>
void dispatchRange(const char* name, int total, int chunk, Launch launch) {
    auto start = std::chrono::steady_clock::now();
    for (int begin = 0; begin < total; begin += chunk) {
        int end = std::min(total, begin + chunk);
        launch(begin, end);
        GPU(GP(GetLastError)());
        GPU(GP(DeviceSynchronize)());
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("%s: %d items, chunk %d, %.6f s synchronized wall\n", name, total, chunk, seconds);
    fflush(stdout);
}

void reportDevice() {
    int device;
    GpuDeviceProp prop{};
    GPU(GP(GetDevice)(&device));
    GPU(GP(GetDeviceProperties)(&prop, device));
    int version;
    GPU(GP(RuntimeGetVersion)(&version));
    printf("%s device %d: %s, wave size %d, runtime %d\n",
           GPU_BACKEND_NAME, device, prop.name, prop.warpSize, version);
#if defined(_WIN32) && defined(__HIPCC__)
    char modulePath[32768]{};
    HMODULE mod = GetModuleHandleA("amdhip64_7.dll");
    if (mod && GetModuleFileNameA(mod, modulePath, sizeof modulePath))
        printf("Loaded HIP DLL: %s\n", modulePath);
#endif
    fflush(stdout);
}

#include "reference.cuh"
#include "selftest.cuh"

int main(int argc, char **argv) {
    const string folder = "data/volumes/";
    if (argc < 2) return 1;
    string mode = argv[1];
    if (mode == "device-info") { reportDevice(); return 0; }
    if (mode == "self-test") { reportDevice(); return selfTest(); }
    reportDevice();
    if (mode == "density") {
        auto h = read<Puff>("data/puffs.bin");
        auto p = alloc<Puff>(h.size());
        GPU(GP(Memcpy)(p, h.data(), sizeof(Puff) * h.size(), GP(MemcpyHostToDevice)));
        auto d = alloc<unsigned char>(N);
        dispatchRange("density", N, dispatchChunk("NC_DENSITY_CHUNK", N, 16384, N),
            [&](int begin, int end) { density<<<(end - begin + 255) / 256, 256>>>(d, p, h.size(), begin, end); });
        save(folder + "cloud.bin", d, N);
        dispatchRange("detail", F * F * F, dispatchChunk("NC_DETAIL_CHUNK", F * F * F, 65536, F * F * F),
            [&](int begin, int end) { detail<<<(end - begin + 255) / 256, 256>>>(d, begin, end); });
        save(folder + "detail.bin", d, F * F * F);
        return 0;
    }
    if (mode == "render") return reference(argc, argv, folder);
    bool sampleMode = mode == "trace-sample" || mode == "control-sample";
    if (argc != (sampleMode ? 4 : 3)) return 1;
    int sampleCount = sampleMode ? std::stoi(argv[3]) : count;
    if (sampleCount < 1 || sampleCount > count) return 1;
    string index = argv[2];
    int light = std::stoi(index);
    Scene s{};
    s.field = loadTexture<unsigned char>(folder + "cloud.bin", X, Y, Z);
    s.fine = loadTexture<unsigned char>(folder + "detail.bin", F, F, F, true);
    const V suns[] = {make_float3(-.72f, .57f, sqrtf(1 - .72f * .72f - .57f * .57f)),
                      make_float3(.13f, .185f, sqrtf(1 - .13f * .13f - .185f * .185f)),
                      make_float3(-.65f, .735f, sqrtf(1 - .65f * .65f - .735f * .735f)),
                      make_float3(-.94f, .13f, sqrtf(1 - .94f * .94f - .13f * .13f))};
    if (light < 0 || light > 3) return 1;
    s.sun = suns[light];
    if (mode == "depth") {
        auto tau = alloc<float>(N);
        dispatchRange("depth", N, dispatchChunk("NC_DEPTH_CHUNK", N, 8192, N),
            [&](int begin, int end) { bakeDepth<<<(end - begin + 127) / 128, 128>>>(s, tau, begin, end); });
        save("data/depth.bin", tau, N);
    } else if (mode == "trace" || mode == "control" || sampleMode) {
        s.tau = loadTexture<float>("data/depth.bin", X, Y, Z);
        s.aux = loadTexture<uchar4>((light < 2 ? folder : "data/") + "probes" + index + ".bin", X / 2,
                                Y / 2, Z / 2);
        s.shape = loadTexture<uchar4>(folder + "shape.bin", X / 2, Y / 2, Z / 2);
        auto data = alloc<float>(columns * sampleCount);
        GPU(GP(Memset)(data, 0, sizeof(float) * columns * sampleCount));
        auto samples = alloc<Sample>(sampleCount);
        dispatchRange("points", sampleCount, dispatchChunk("NC_POINTS_CHUNK", sampleCount, 4096, sampleCount),
            [&](int begin, int end) { points<<<(end - begin + 127) / 128, 128>>>(s, samples, data, light, begin, end); });
        bool isControl = mode == "control" || mode == "control-sample";
        if (isControl) {
            dispatchRange("control", sampleCount, dispatchChunk("NC_CONTROL_CHUNK", sampleCount, 32, sampleCount),
                [&](int begin, int end) { trace<256, 512><<<dim3(end - begin, 256 / threads), threads>>>(s, samples, data, light, begin); });
        } else {
            dispatchRange("trace", sampleCount, dispatchChunk("NC_TRACE_CHUNK", sampleCount, 16, sampleCount),
                [&](int begin, int end) { trace<2048, 2048><<<dim3(end - begin, 2048 / threads), threads>>>(s, samples, data, light, begin); });
        }
        save(string(isControl ? "data/control" : "data/train") + (sampleMode ? "-sample" : "") + index + ".bin", data,
             columns * sampleCount);
    } else
        return 1;
}
