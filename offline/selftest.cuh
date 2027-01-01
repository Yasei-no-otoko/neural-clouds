#pragma once
#include <cstdint>
#include <cstring>
#include <chrono>
// Small deterministic checks for native normalized texture sampling and the
// 32-lane reductions used by Monte Carlo training and reference rendering.
__global__ void testSampling(GpuTexture gray, GpuTexture rgba,
                             GpuTexture depth, GpuTexture detail,
                             float* out) {
    int i = threadIdx.x;
    if (i == 0) {
        out[0] = sample3D<float>(gray, .25f, .25f, .25f);
        out[1] = sample3D<float>(gray, .75f, .25f, .25f);
        out[2] = sample3D<float>(gray, .5f, .5f, .5f);
        out[3] = sample3D<float>(gray, 1.25f, -.2f, .25f);
        out[4] = sample3D<float>(gray, -.25f, .25f, .25f);
        out[5] = sample3D<float>(gray, .25f, 1.2f, .25f);
        float4 c = sample3D<float4>(rgba, .25f, .25f, .25f);
        out[6] = c.x; out[7] = c.y; out[8] = c.z; out[9] = c.w;
        out[10] = sample3D<float>(depth, .5f, .5f, .5f);
        out[11] = sample3D<float>(detail, .25f, 1.75f, .25f);
    }
    float x = float(i + 1);
    for(int shift = 16; shift; shift /= 2) x += shuffleDown32(x, shift);
    if ((i & 31) == 0) out[12 + i / 32] = x;
    float half = float(i + 1);
    for(int shift = 8; shift; shift /= 2) half += shuffleDown32(half, shift);
    float b = shuffle32(half, 16);
    if ((i & 31) == 0) { out[16 + i / 32] = half; out[20 + i / 32] = b; }
}

bool finiteBits(float x) {
    uint32_t u;
    std::memcpy(&u,&x,sizeof u);
    return (u & 0x7f800000u)!=0x7f800000u;
}

int selfTest() {
    vector<unsigned char> gray{0, 255, 64, 128, 32, 96, 160, 224};
    vector<uchar4> rgba(8, make_uchar4(13, 99, 177, 255));
    vector<float> depth{0, 2, 4, 6, 8, 10, 12, 14};
    auto a = uploadTexture(gray, 2, 2, 2);
    auto b = uploadTexture(rgba, 2, 2, 2);
    auto c = uploadTexture(depth, 2, 2, 2);
    auto d = uploadTexture(gray, 2, 2, 2, true);
    auto out = alloc<float>(24);
    testSampling<<<1, 128>>>(a, b, c, d, out);
    GPU(GP(GetLastError)());
    vector<float> actual(24);
    GPU(GP(Memcpy)(actual.data(), out, actual.size() * sizeof(float), GP(MemcpyDeviceToHost)));
    const float expected[] = {
        0,1,959.f / (8 * 255.f),0,1,64.f/255.f,
        13.f/255.f,99.f/255.f,177.f/255.f,1,7,64.f/255.f,
        528,1552,2576,3600,136,648,1160,1672,392,904,1416,1928
    };
    bool ok = true;
    for (int i = 0; i < 24; ++i) {
        if (!finiteBits(actual[i]) || fabsf(actual[i] - expected[i]) > 1e-4f) {
            fprintf(stderr, "self-test item %d: actual %.9g, expected %.9g\n",i,actual[i],expected[i]);
            ok = false;
        }
    }
    printf("Texture (R8/RGBA8/R32F, clamp/wrap/linear) and logical wave32 reductions: %s\n",
           ok ? "PASS" : "FAIL");
    GPU(GP(Free)(out));
    if (!ok) return 1;

    // Exercise every production kernel family on a tiny synthetic workload.
    // Values below are coverage/finite/energy checks, not a full-scene benchmark.
    const int idx=(Z/2*Y+Y/2)*X+X/2, span=64;
    auto vox=alloc<unsigned char>(N);
    auto puff=alloc<Puff>(1);
    Puff hostPuff{make_float3(L*.5f,H*.5f,L*.5f),make_float3(1600,1600,1600)};
    GPU(GP(Memcpy)(puff,&hostPuff,sizeof(hostPuff),GP(MemcpyHostToDevice)));
    density<<<1,128>>>(vox,puff,1,idx,idx+span);
    GPU(GP(GetLastError)());
    vector<unsigned char> v0(span),v1(span);
    GPU(GP(Memcpy)(v0.data(),vox+idx,span,GP(MemcpyDeviceToHost)));
    detail<<<1,128>>>(vox,0,span);
    GPU(GP(GetLastError)());
    GPU(GP(Memcpy)(v1.data(),vox,span,GP(MemcpyDeviceToHost)));
    bool densityOK=*std::max_element(v0.begin(),v0.end())>0;
    bool detailOK=*std::max_element(v1.begin(),v1.end())>*std::min_element(v1.begin(),v1.end());
    printf("density/detail smoke: %s/%s\n", densityOK?"PASS":"FAIL",detailOK?"PASS":"FAIL");
    ok=ok&&densityOK&&detailOK;
    GPU(GP(Free)(vox));GPU(GP(Free)(puff));

    Scene scene{};
    scene.sun=make_float3(0,1,0);
    // Low constant density gives bounded paths while retaining real collisions.
    scene.field=uploadTexture(vector<unsigned char>(8,4),2,2,2);
    scene.fine=uploadTexture(vector<unsigned char>(8,0),2,2,2,true);
    scene.tau=uploadTexture(vector<float>(8,0),2,2,2);
    scene.aux=uploadTexture(vector<uchar4>(8,make_uchar4(159,0,127,127)),2,2,2);
    scene.shape=uploadTexture(vector<uchar4>(8,make_uchar4(127,128,128,32)),2,2,2);
    auto tau=alloc<float>(1);
    bakeDepth<<<1,128>>>(scene,tau,0,1);
    GPU(GP(GetLastError)());
    float actualTau=0;
    GPU(GP(Memcpy)(&actualTau,tau,sizeof(float),GP(MemcpyDeviceToHost)));
    // Voxel zero altitude=16 m; t=4,12,...,4076 gives 510 steps of 8 m.
    float expectedTau=510.f*(1.4f*4.f/255.f)*extinction*8.f;
    bool depthOK=finiteBits(actualTau)&&fabsf(actualTau-expectedTau)<.002f;
    printf("depth smoke: %s (%.6f expected %.6f)\n",depthOK?"PASS":"FAIL",actualTau,expectedTau);
    ok=ok&&depthOK;GPU(GP(Free)(tau));

    auto smp=alloc<Sample>(2); auto records=alloc<float>(2*columns);
    GPU(GP(Memset)(records,0,2*columns*sizeof(float)));
    points<<<1,128>>>(scene,smp,records,0,0,2);
    GPU(GP(GetLastError)());
    vector<float> feature(2*columns), control(2*columns), traced(2*columns);
    GPU(GP(Memcpy)(feature.data(),records,feature.size()*sizeof(float),GP(MemcpyDeviceToHost)));
    trace<256,512><<<dim3(2,256/threads),threads>>>(scene,smp,records,0,0);
    GPU(GP(GetLastError)());
    GPU(GP(Memcpy)(control.data(),records,control.size()*sizeof(float),GP(MemcpyDeviceToHost)));
    GPU(GP(Memcpy)(records,feature.data(),feature.size()*sizeof(float),GP(MemcpyHostToDevice)));
    trace<2048,2048><<<dim3(2,2048/threads),threads>>>(scene,smp,records,0,0);
    GPU(GP(GetLastError)());
    GPU(GP(Memcpy)(traced.data(),records,traced.size()*sizeof(float),GP(MemcpyDeviceToHost)));
    bool trainingOK=true;
    for(int i=0;i<2;i++) {
        for(int j=0;j<12;j++)
            trainingOK=trainingOK&&finiteBits(feature[i*columns+j])&&
                control[i*columns+j]==feature[i*columns+j]&&traced[i*columns+j]==feature[i*columns+j];
        for(int j=12;j<14;j++)
            trainingOK=trainingOK&&finiteBits(control[i*columns+j])&&finiteBits(traced[i*columns+j])&&
                control[i*columns+j]>=0&&traced[i*columns+j]>=0;
        trainingOK=trainingOK&&control[i*columns+13]>0&&traced[i*columns+13]>0;
    }
    printf("points/control/trace smoke (2 samples, original 256/2048 paths): %s\n",trainingOK?"PASS":"FAIL");
    ok=ok&&trainingOK;GPU(GP(Free)(smp));GPU(GP(Free)(records));

    Camera camera{make_float3(L*.5f,4000,L*.5f),make_float3(1,0,0),
                  make_float3(0,0,1),make_float3(0,-1,0),1,1};
    auto samples=alloc<Sample>(hits);
    auto moments=alloc<float2>(subpixels);
    auto sums=alloc<float4>(hits);
    auto direct=alloc<float>(hits);
    auto rad=alloc<float4>(1),extra=alloc<float4>(1);
    GPU(GP(Memset)(sums,0,hits*sizeof(float4)));
    GPU(GP(Memset)(direct,0,hits*sizeof(float)));
    primary<<<1,128>>>(scene,camera,samples,moments,0,subpixels);
    GPU(GP(GetLastError)());
    // Only four of the 64 sampled collisions: this is a kernel smoke, not image reference quality.
    illuminate<<<1,128>>>(scene,samples,moments,sums,direct,0,4,0);
    GPU(GP(GetLastError)());
    resolve<<<1,128>>>(1,1,moments,sums,direct,rad,extra);
    GPU(GP(GetLastError)());
    float4 r{},e{};
    GPU(GP(Memcpy)(&r,rad,sizeof r,GP(MemcpyDeviceToHost)));
    GPU(GP(Memcpy)(&e,extra,sizeof e,GP(MemcpyDeviceToHost)));
    bool renderOK=finiteBits(r.x)&&finiteBits(r.y)&&finiteBits(r.z)&&finiteBits(r.w)&&
                  finiteBits(e.w)&&r.x>=0&&r.y>=0&&r.z>=0&&r.w>.1f&&r.w<=1.f&&e.w>0;
    printf("primary/illuminate/resolve smoke: %s\n",renderOK?"PASS":"FAIL");
    ok=ok&&renderOK;
    GPU(GP(Free)(samples));GPU(GP(Free)(moments));GPU(GP(Free)(sums));GPU(GP(Free)(direct));GPU(GP(Free)(rad));GPU(GP(Free)(extra));
    printf("All production-kernel smoke checks: %s\n",ok?"PASS":"FAIL");
    return ok ? 0 : 1;
}
