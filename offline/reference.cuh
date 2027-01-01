// Offline cloud-lighting reference, accumulated before the display transform.
// The view basis and sun come from the WebGL camera code. Row zero is bottom.
constexpr int subpixels = 4, strata = 16, hits = subpixels * strata;

struct Camera {
    V origin, right, up, forward;
    int width, height;
};

// Find the integral of opacity and sample the distribution of first collisions
// conditional on interacting with cloud. Each depth stratum gets one hit.
// Separating coverage from lighting keeps noise out of the silhouettes.
__global__ void primary(Scene s, Camera c, Sample *samples, float2 *moments, int begin, int finish) {
    int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= finish) return;
    int pixel = i / subpixels;
    float x = (pixel % c.width + .25f + .5f * (i & 1) - .5f * c.width) / c.height;
    float y = (pixel / c.width + .25f + .5f * ((i >> 1) & 1) - .5f * c.height) / c.height;
    V ray = unit(c.forward + c.right * x + c.up * y);
    float start = 0, end = 30000;
    if (fabsf(ray.y) > 1.e-7f) {
        float a = (344 - c.origin.y) / ray.y, b = (4040 - c.origin.y) / ray.y;
        start = fmaxf(0, fminf(a, b));
        end = fminf(end, fmaxf(a, b));
    }
    float alpha = 0, z = 0;
    unsigned rng = hash(i + 172735);
    for (int pass = 0; pass < 2; pass++) {
        float t = start, T = 1;
        int j = 0;
        float target = alpha * random(rng) / strata;
        while (t < end && T > 1.e-5f && j < strata) {
            float gap = (.625f - s.probe(c.origin + ray * t).x) * 2048;
            if (gap > 124) {
                t += gap - 72;
                continue;
            }
            float ds = fminf(2, end - t);
            float tau = ds * extinction * s.rho(c.origin + ray * (t + .5f * ds));
            float next = T * expf(-tau);
            if (pass == 0)
                z += (T - next) * (t + .5f * ds);
            else if (tau > 0) {
                while (j < strata && target < 1 - next) {
                    float dt = __saturatef(logf(T / fmaxf(1.e-8f, 1 - target)) / tau);
                    samples[i * strata + j] = {c.origin + ray * (t + dt * ds), ray};
                    target = alpha * (++j + fminf(.9999f, random(rng))) / strata;
                }
            }
            t += ds;
            T = next;
        }
        if (pass == 0) {
            alpha = 1 - T;
            moments[i] = make_float2(alpha, z);
            if (alpha <= 1.e-6f) return;
        }
    }
}

// One warp per hit. Track independent halves to estimate residual sampling noise.
__global__ void illuminate(Scene scene, Sample *samples, float2 *moments, float4 *sums,
                           float *direct, int begin, int end, int batch) {
    int i = begin + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= end) return;
    int lane = threadIdx.x & 31;
    float alpha = moments[i / strata].x;
    if (alpha <= 1.e-6f) return;
    Sample sample = samples[i];
    if (!batch && !lane)
        direct[i] = alpha * phase(dot(sample.ray, scene.sun)) * sunTransmission(scene, sample.p);
    unsigned rng = hash((i * 32u + lane) ^ hash(batch + 5989));
    float2 val = path<4096, true>(scene, sample, rng ? rng : 1);
    for (int shift = 8; shift > 0; shift /= 2) {
        val.x += shuffleDown32(val.x, shift);
        val.y += shuffleDown32(val.y, shift);
    }
    float bx = shuffle32(val.x, 16), by = shuffle32(val.y, 16);
    if (!lane) {
        float4 total = sums[i];
        total.x += alpha * val.x / 16;
        total.y += alpha * val.y / 16;
        total.z += alpha * bx / 16;
        total.w += alpha * by / 16;
        sums[i] = total;
    }
}

__global__ void resolve(int count, int batches, float2 *moments, float4 *sums, float *direct,
                        float4 *radiance, float4 *other) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 a{}, b{};
    for (int j = 0; j < hits; j++) {
        float4 pair = sums[i * hits + j];
        a.x += (pair.x + pair.z) * .5f / (hits * batches);
        a.y += (pair.y + pair.w) * .5f / (hits * batches);
        a.z += direct[i * hits + j] / hits;
        b.x += pair.x / (hits * batches);
        b.y += pair.y / (hits * batches);
    }
    for (int j = 0; j < subpixels; j++) {
        float2 m = moments[i * subpixels + j];
        a.w += m.x / subpixels;
        b.w += m.y / subpixels;
    }
    radiance[i] = a;
    other[i] = b;
}

int reference(int argc, char **argv, string folder) {
    if (argc != 21) return 1;
    string name = argv[2];
    int w = std::stoi(argv[3]), h = std::stoi(argv[4]), batches = std::stoi(argv[5]);
    if (w <= 0 || h <= 0 || w > 4096 || h > 2160 || batches < 1) return 1;
    auto vec = [&](int i) {
        return make_float3(atof(argv[i]), atof(argv[i + 1]), atof(argv[i + 2]));
    };
    Camera camera = {vec(6), vec(9), vec(12), vec(15), w, h};
    Scene s{};
    s.sun = vec(18);
    s.field = loadTexture<unsigned char>(folder + "cloud.bin", X, Y, Z);
    s.fine = loadTexture<unsigned char>(folder + "detail.bin", F, F, F, true);
    s.aux = loadTexture<uchar4>(folder + "probes0.bin", X / 2, Y / 2, Z / 2);
    int n = w * h;
    Sample *samples = alloc<Sample>(n * hits);
    auto moments = alloc<float2>(n * subpixels);
    auto sums = alloc<float4>(n * hits);
    auto direct = alloc<float>(n * hits);
    auto result = alloc<float4>(n), extra = alloc<float4>(n);
    GPU(GP(Memset)(direct, 0, sizeof(float) * n * hits));
    GPU(GP(Memset)(sums, 0, sizeof(float4) * n * hits));
    dispatchRange("primary", n * subpixels,
        dispatchChunk("NC_PRIMARY_CHUNK", n * subpixels, 1024, n * subpixels),
        [&](int begin, int end) { primary<<<(end - begin + 127) / 128, 128>>>(s, camera, samples, moments, begin, end); });
    const int chunk = dispatchChunk("NC_RENDER_CHUNK", n * hits, 128, 262144);
    for (int batch = 0; batch < batches; batch++) {
        for (int i = 0; i < n * hits; i += chunk) {
            int end = std::min(n * hits, i + chunk);
            illuminate<<<(end - i + 3) / 4, 128>>>(s, samples, moments, sums, direct, i, end,
                                                   batch);
            GPU(GP(GetLastError)());
            GPU(GP(DeviceSynchronize)());
        }
        resolve<<<(n + 127) / 128, 128>>>(n, batch + 1, moments, sums, direct, result, extra);
        save(name + ".bin", result, n);
        save(name + "-extra.bin", extra, n);
        printf("%s %d paths/pixel\n", name.c_str(), (batch + 1) * hits * 32);
        fflush(stdout);
    }
    return 0;
}
