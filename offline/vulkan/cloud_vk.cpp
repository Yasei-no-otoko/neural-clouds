#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <random>
#include <numeric>
using namespace std;
constexpr uint32_t X=384,Y=128,Z=384,N=X*Y*Z,F=96;
#define VKCHECK(a) do { auto _r=(a); if(_r!=VK_SUCCESS) throw runtime_error(string(#a)+" = "+to_string(_r)); } while(0)
template<class T> vector<T> read(const string& p){
 ifstream f(p,ios::binary|ios::ate); if(!f)throw runtime_error("read "+p);
 size_t n=size_t(f.tellg()); if(n%sizeof(T))throw runtime_error("invalid file size "+p);
 vector<T> r(n/sizeof(T)); f.seekg(0); f.read((char*)r.data(),n);if(!f)throw runtime_error("read failed "+p);return r;
}
template<class T> void write(const string& p,const T* d,size_t n){
 ofstream f(p,ios::binary); if(!f)throw runtime_error("write "+p);f.write((const char*)d,n*sizeof(T));if(!f)throw runtime_error("write failed "+p);
}
struct Context {
 VkInstance instance{}; VkPhysicalDevice physical{}; VkDevice device{}; VkQueue queue{}; VkCommandPool pool{};
 VkDescriptorSetLayout setLayout{}; VkPipelineLayout layout{}; VkDescriptorPool descPool{}; VkDescriptorSet set{}; VkCommandBuffer cmd{}; VkFence fence{};
 VkPhysicalDeviceProperties prop{}; VkPhysicalDeviceMemoryProperties mem{}; uint32_t family{},timestampBits{};
 Context(){
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName="Neural Clouds";app.apiVersion=VK_API_VERSION_1_2;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ic.pApplicationInfo=&app;VKCHECK(vkCreateInstance(&ic,nullptr,&instance));
  uint32_t n=0;VKCHECK(vkEnumeratePhysicalDevices(instance,&n,nullptr));if(!n)throw runtime_error("No Vulkan GPU");
  vector<VkPhysicalDevice> devs(n);VKCHECK(vkEnumeratePhysicalDevices(instance,&n,devs.data()));
  for(auto d:devs){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(d,&p);if(p.vendorID==0x1002 && string(p.deviceName).find("8060S")!=string::npos){physical=d;break;}}
  if(!physical)for(auto d:devs){VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(d,&p);if(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU||p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){physical=d;break;}}
  if(!physical)throw runtime_error("No hardware Vulkan device; CPU fallback disabled");
  vkGetPhysicalDeviceProperties(physical,&prop);vkGetPhysicalDeviceMemoryProperties(physical,&mem);
  uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&qn,nullptr);vector<VkQueueFamilyProperties> qp(qn);vkGetPhysicalDeviceQueueFamilyProperties(physical,&qn,qp.data());
  for(;family<qn;++family)if(qp[family].queueFlags&VK_QUEUE_COMPUTE_BIT)break;if(family==qn)throw runtime_error("No compute queue");timestampBits=qp[family].timestampValidBits;
  float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&qi; VKCHECK(vkCreateDevice(physical,&dc,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;VKCHECK(vkCreateCommandPool(device,&pi,nullptr,&pool));
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VKCHECK(vkAllocateCommandBuffers(device,&ai,&cmd));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VKCHECK(vkCreateFence(device,&fi,nullptr,&fence));
  array<VkDescriptorSetLayoutBinding,8> binds{};for(uint32_t j=0;j<8;++j){binds[j].binding=j;binds[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;binds[j].descriptorCount=1;binds[j].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
  VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=uint32_t(binds.size());sl.pBindings=binds.data();VKCHECK(vkCreateDescriptorSetLayout(device,&sl,nullptr,&setLayout));
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,128}; VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&setLayout;li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;VKCHECK(vkCreatePipelineLayout(device,&li,nullptr,&layout));
  VkDescriptorPoolSize ds{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ds;VKCHECK(vkCreateDescriptorPool(device,&dp,nullptr,&descPool));VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};sa.descriptorPool=descPool;sa.descriptorSetCount=1;sa.pSetLayouts=&setLayout;VKCHECK(vkAllocateDescriptorSets(device,&sa,&set));
  cout<<"Vulkan device: "<<prop.deviceName<<" API "<<VK_VERSION_MAJOR(prop.apiVersion)<<'.'<<VK_VERSION_MINOR(prop.apiVersion)<<'.'<<VK_VERSION_PATCH(prop.apiVersion)<<" queue "<<family<<endl;
 }
 ~Context(){if(device){vkDeviceWaitIdle(device);vkDestroyFence(device,fence,nullptr);vkDestroyDescriptorPool(device,descPool,nullptr);vkDestroyPipelineLayout(device,layout,nullptr);vkDestroyDescriptorSetLayout(device,setLayout,nullptr);vkDestroyCommandPool(device,pool,nullptr);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
 struct Buffer{
  Context& c;VkBuffer buffer{};VkDeviceMemory memory{};void* ptr{};VkDeviceSize size;
  Buffer(Context& ctx,VkDeviceSize n):c(ctx),size(max(VkDeviceSize(4),n)){
   if(size>c.prop.limits.maxStorageBufferRange)throw runtime_error("storage buffer too large");
   VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;VKCHECK(vkCreateBuffer(c.device,&bi,nullptr,&buffer));
   VkMemoryRequirements req;vkGetBufferMemoryRequirements(c.device,buffer,&req);
   uint32_t type=UINT32_MAX;
   for(uint32_t i=0;i<c.mem.memoryTypeCount;++i)if(req.memoryTypeBits&(1u<<i)){auto f=c.mem.memoryTypes[i].propertyFlags; if((f&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){type=i;if(f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)break;}}
   if(type==UINT32_MAX)throw runtime_error("coherent host-visible storage unavailable");
   VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=req.size;mi.memoryTypeIndex=type;VKCHECK(vkAllocateMemory(c.device,&mi,nullptr,&memory));VKCHECK(vkBindBufferMemory(c.device,buffer,memory,0));VKCHECK(vkMapMemory(c.device,memory,0,size,0,&ptr));memset(ptr,0,size_t(size));
  }
  ~Buffer(){vkUnmapMemory(c.device,memory);vkDestroyBuffer(c.device,buffer,nullptr);vkFreeMemory(c.device,memory,nullptr);}
  template<class T> void load(const vector<T>& a){if(a.size()*sizeof(T)>size)throw runtime_error("buffer input overflow");memcpy(ptr,a.data(),a.size()*sizeof(T));}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
 };
 struct Pipeline{
  Context& c;VkPipeline pipeline{};
  Pipeline(Context& ctx,const string& path):c(ctx){auto words=read<uint32_t>(path);VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=words.size()*4;sm.pCode=words.data();VkShaderModule mod;VKCHECK(vkCreateShaderModule(c.device,&sm,nullptr,&mod));VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=c.layout;ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";auto r=vkCreateComputePipelines(c.device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);vkDestroyShaderModule(c.device,mod,nullptr);VKCHECK(r);}
  ~Pipeline(){vkDestroyPipeline(c.device,pipeline,nullptr);}
 };
 void bind(const array<Buffer*,8>& bs){array<VkDescriptorBufferInfo,8> inf{};array<VkWriteDescriptorSet,8>w{};for(uint32_t j=0;j<8;++j){inf[j]={bs[j]->buffer,0,bs[j]->size}; w[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w[j].dstSet=set;w[j].dstBinding=j;w[j].descriptorCount=1;w[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[j].pBufferInfo=&inf[j];}vkUpdateDescriptorSets(device,8,w.data(),0,nullptr);}
 void launch(Pipeline& p,const void* push,uint32_t bytes,uint32_t groups,uint32_t groupsY=1){
  VKCHECK(vkResetFences(device,1,&fence));VKCHECK(vkResetCommandBuffer(cmd,0));VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;VKCHECK(vkBeginCommandBuffer(cmd,&begin));
  vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p.pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,bytes,push);vkCmdDispatch(cmd,groups,groupsY,1);
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);VKCHECK(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;VKCHECK(vkQueueSubmit(queue,1,&submit,fence));VKCHECK(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
 }
 double trainStep(Pipeline& p,const void* gradPush,const void* adamPush,uint32_t bytes,uint32_t groups,VkQueryPool queries){
  VKCHECK(vkResetFences(device,1,&fence));VKCHECK(vkResetCommandBuffer(cmd,0));VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;VKCHECK(vkBeginCommandBuffer(cmd,&begin));
  if(queries){vkCmdResetQueryPool(cmd,queries,0,2);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);}
  vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p.pipeline);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
  vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,bytes,gradPush);vkCmdDispatch(cmd,groups,1,1);
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);
  vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,bytes,adamPush);vkCmdDispatch(cmd,2,1,1);
  if(queries)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,queries,1);
  b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);VKCHECK(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;VKCHECK(vkQueueSubmit(queue,1,&submit,fence));VKCHECK(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));
  if(!queries)return -1.;uint64_t ts[2];VKCHECK(vkGetQueryPoolResults(device,queries,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
  uint64_t dt=ts[1]-ts[0];if(timestampBits<64)dt&=(uint64_t(1)<<timestampBits)-1;return dt*prop.limits.timestampPeriod*1e-9;
 }
};
struct Push {uint32_t begin,end,count,mode;float sun[4];float camera[16];};
uint32_t chunk(const char* name,uint32_t total,uint32_t fallback){const char* s=getenv(name);uint64_t n=s?stoull(s):fallback;if(!n||n>UINT32_MAX)throw runtime_error("invalid chunk");return uint32_t(min(uint64_t(total),n));}
void dispatch(Context& c,Context::Pipeline& p,Push pc,uint32_t n,uint32_t k,const char* label,uint32_t local=128,uint32_t ys=1){
 auto start=chrono::steady_clock::now();for(uint32_t i=0;i<n;){pc.begin=i;pc.end=i+min(k,n-i);c.launch(p,&pc,sizeof(pc),(pc.end-i+local-1)/local,ys);i=pc.end;}
 cout<<label<<": "<<n<<" items, chunk "<<k<<", "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<" s synchronized wall"<<endl;
}
void setSun(Push& pc,int i){float sx[]={-.72f,.13f,-.65f,-.94f},sy[]={.57f,.185f,.735f,.13f};if(i<0||i>3)throw runtime_error("invalid sun");pc.sun[0]=sx[i];pc.sun[1]=sy[i];pc.sun[2]=sqrtf(1-sx[i]*sx[i]-sy[i]*sy[i]);pc.sun[3]=0;}
int main(int argc,char**argv){try{
 if(argc<2)throw runtime_error("Use device-info, density, depth N, trace/control N, trace-sample/control-sample N count, or render");
 string mode=argv[1];Context c;if(mode=="device-info")return 0;
 string dir="data/volumes/",shader=(filesystem::path(argv[0]).parent_path()/"vulkan").string()+"/";
 Context::Buffer dummy(c,4);array<Context::Buffer*,8> bs;bs.fill(&dummy);Push pc{};
 if(mode=="density"){
  auto puffs=read<float>("data/puffs.bin");if(puffs.empty()||puffs.size()%6)throw runtime_error("invalid puffs");
  Context::Buffer a(c,puffs.size()*4),b(c,N*4ull);a.load(puffs);bs[0]=&a;bs[1]=&b;c.bind(bs);Context::Pipeline p(c,shader+"volume.spv");
  pc.count=uint32_t(puffs.size()/6);dispatch(c,p,pc,N,chunk("NC_DENSITY_CHUNK",N,65536),"density");
  vector<uint8_t> out(N);auto words=(uint32_t*)b.ptr;for(uint32_t j=0;j<N;++j)out[j]=(uint8_t)words[j];write(dir+"cloud.bin",out.data(),N);
  pc.mode=1;dispatch(c,p,pc,F*F*F,chunk("NC_DETAIL_CHUNK",F*F*F,65536),"detail");
  for(uint32_t j=0;j<F*F*F;++j)out[j]=(uint8_t)words[j];write(dir+"detail.bin",out.data(),F*F*F);
 }else if(mode=="depth"&&argc==3){
  setSun(pc,stoi(argv[2]));auto field=read<uint8_t>(dir+"cloud.bin"),fine=read<uint8_t>(dir+"detail.bin");if(field.size()!=N||fine.size()!=F*F*F)throw runtime_error("invalid volume size");
  Context::Buffer a(c,field.size()),b(c,fine.size()),out(c,N*4ull);a.load(field);b.load(fine);bs[0]=&a;bs[1]=&b;bs[2]=&out;c.bind(bs);Context::Pipeline p(c,shader+"depth.spv");
  dispatch(c,p,pc,N,chunk("NC_DEPTH_CHUNK",N,32768),"depth");write("data/depth.bin",(float*)out.ptr,N);
 }else if(mode=="trace"||mode=="control"||mode=="trace-sample"||mode=="control-sample"){
  bool sample=mode.find("-sample")!=string::npos,control=mode.find("control")==0;
  if(argc!=(sample?4:3))throw runtime_error("invalid trace arguments");
  int sun=stoi(argv[2]);setSun(pc,sun);pc.sun[3]=float(sun);
  uint32_t n=sample?uint32_t(stoul(argv[3])):74000u;if(n==0||n>74000)throw runtime_error("invalid sample count");
  auto field=read<uint8_t>(dir+"cloud.bin"),fine=read<uint8_t>(dir+"detail.bin"),probes=read<uint8_t>((sun<2?dir:"data/")+string("probes")+to_string(sun)+".bin"),shape=read<uint8_t>(dir+"shape.bin");auto depth=read<float>("data/depth.bin");
  if(field.size()!=N||fine.size()!=F*F*F||probes.size()!=N/2||shape.size()!=N/2||depth.size()!=N)throw runtime_error("invalid input volume size");
  Context::Buffer a(c,field.size()),b(c,fine.size()),d(c,depth.size()*4ull),q(c,probes.size()),s(c,shape.size()),pts(c,n*6ull*4),records(c,n*14ull*4);
  pc.count=control?256:2048;Context::Buffer part(c,n*(pc.count/128ull)*8);
  a.load(field);b.load(fine);d.load(depth);q.load(probes);s.load(shape);bs={&a,&b,&d,&q,&s,&pts,&records,&part};c.bind(bs);Context::Pipeline p(c,shader+"trace.spv");
  pc.mode=0;dispatch(c,p,pc,n,chunk("NC_POINTS_CHUNK",n,4096),"points");
  pc.mode=1;dispatch(c,p,pc,n,chunk(control?"NC_CONTROL_CHUNK":"NC_TRACE_CHUNK",n,control?32:16),control?"control":"trace",1,pc.count/128);
  pc.mode=2;dispatch(c,p,pc,n,chunk("NC_POINTS_CHUNK",n,4096),"reduce");
  write(string(control?"data/control":"data/train")+(sample?"-sample":"")+to_string(sun)+".bin",(float*)records.ptr,n*14ull);
 }else if(mode=="train-smoke"&&argc==2){
  vector<float> rows;
  for(int sun=0;sun<2;++sun){
   auto a=read<float>("data/train-sample"+to_string(sun)+".bin"),b=read<float>("data/control-sample"+to_string(sun)+".bin");
   if(a.size()%14||a.size()!=b.size()||a.size()<448)throw runtime_error("invalid learning smoke inputs");
   for(size_t i=0;i<a.size();++i){if(!isfinite(a[i])||!isfinite(b[i])||(i%14<12&&a[i]!=b[i])||(i%14>=12&&a[i]<0))throw runtime_error("invalid training data");}
   rows.insert(rows.end(),a.begin(),a.end());
  }
  uint32_t n=uint32_t(rows.size()/14),nt=n*4/5,nv=n-nt,epochs=40,batchSize=256;
  vector<uint32_t> indices(n);iota(indices.begin(),indices.end(),0u);mt19937 rng(493);shuffle(indices.begin(),indices.end(),rng);
  vector<float> input(rows.size());for(uint32_t i=0;i<n;++i)copy_n(rows.begin()+indices[i]*14,14,input.begin()+i*14);
  for(int j=0;j<12;++j){double mean=0,dev=0;for(uint32_t i=0;i<nt;++i)mean+=input[i*14+j];mean/=nt;for(uint32_t i=0;i<nt;++i)dev+=pow(input[i*14+j]-mean,2);dev=max(.001,sqrt(dev/(nt-1)));for(uint32_t i=0;i<n;++i)input[i*14+j]=float((input[i*14+j]-mean)/dev);}
  vector<float> init(194);for(int k=0;k<194;++k){float bound=k<104?1/sqrtf(12):1/sqrtf(8);init[k]=uniform_real_distribution<float>(-bound,bound)(rng);}
  Context::Buffer data(c,input.size()*4ull),weights(c,194*4),grad(c,batchSize*194ull*4),m(c,194*4),v(c,194*4),errors(c,nv*4ull);
  data.load(input);weights.load(init);bs={&data,&weights,&grad,&m,&v,&errors,&dummy,&dummy};c.bind(bs);Context::Pipeline p(c,shader+"train.spv");
  auto eval=[&](){pc.mode=2;pc.begin=0;pc.end=nv;pc.sun[3]=float(nt);c.launch(p,&pc,sizeof(pc),(nv+127)/128);auto e=(float*)errors.ptr;double sum=0;for(uint32_t j=0;j<nv;++j){if(!isfinite(e[j]))throw runtime_error("nonfinite evaluation");sum+=e[j];}return sum/nv;};
  double before=eval();uint32_t iteration=0;
  auto start=chrono::steady_clock::now();
  for(uint32_t epoch=0;epoch<epochs;++epoch)for(uint32_t off=0;off<nt;off+=batchSize){
   uint32_t actual=min(batchSize,nt-off);
   pc.mode=0;pc.begin=0;pc.end=actual;pc.sun[3]=float(off);c.launch(p,&pc,sizeof(pc),(actual+127)/128);
   ++iteration;pc.mode=1;pc.begin=0;pc.end=194;pc.count=actual;pc.sun[0]=.008f;pc.sun[1]=powf(.9f,float(iteration));pc.sun[2]=powf(.999f,float(iteration));c.launch(p,&pc,sizeof(pc),2);
  }
  double after=eval();cout<<"Vulkan MLP 194 parameters; train "<<nt<<" holdout "<<nv<<" epochs "<<epochs<<"; holdout MAE "<<before<<" -> "<<after<<"; synchronized wall "<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<" s"<<endl;
  if(!(after<before))throw runtime_error("learning smoke did not improve");
  write("data/vulkan-smoke-weights.bin",(float*)weights.ptr,194);
 }else if(mode=="train-custom"&&argc==10){
  // Normalized float32 records, common initialization, precomputed per-epoch
  // permutation. All backend comparisons use exactly these binary inputs.
  auto setupStart=chrono::steady_clock::now();
  auto input=read<float>(argv[2]),init=read<float>(argv[3]);auto order=read<uint32_t>(argv[4]);
  uint32_t nt=stoul(argv[5]),nv=stoul(argv[6]),epochs=stoul(argv[7]),batchSize=stoul(argv[8]);string output=argv[9];
  if(!nt||!nv||!epochs||!batchSize||epochs>120||batchSize>8192||nt>296000||nv>296000||uint64_t(nt)*epochs>=16777216||input.size()!=uint64_t(nt+nv)*14||init.size()!=194||order.size()!=uint64_t(nt)*epochs)throw runtime_error("invalid train-custom sizes");
  if(filesystem::exists(output))throw runtime_error("refusing output overwrite");
  for(float x:input)if(!isfinite(x))throw runtime_error("nonfinite input");for(float x:init)if(!isfinite(x))throw runtime_error("nonfinite initial weight");for(uint32_t x:order)if(x>=nt)throw runtime_error("invalid training permutation");
  Context::Buffer data(c,input.size()*4ull),weights(c,194*4),grad(c,batchSize*194ull*4),m(c,194*4),v(c,194*4),errors(c,nv*4ull),orders(c,order.size()*4ull);
  data.load(input);weights.load(init);orders.load(order);bs={&data,&weights,&grad,&m,&v,&errors,&orders,&dummy};c.bind(bs);Context::Pipeline p(c,shader+"train.spv");
  VkQueryPool query{};if(c.timestampBits){VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=2;VKCHECK(vkCreateQueryPool(c.device,&qi,nullptr,&query));}
  double setup=chrono::duration<double>(chrono::steady_clock::now()-setupStart).count();uint32_t iteration=0;float lr=.008f;double gpu=0.;
  auto start=chrono::steady_clock::now();
  for(uint32_t epoch=0;epoch<epochs;++epoch){
   if(epoch==70||epoch==98||epoch==112)lr*=.35f;
   for(uint32_t off=0;off<nt;off+=batchSize){uint32_t n=min(batchSize,nt-off);Push g{},a{};g.mode=0;g.end=n;g.sun[3]=float(off);g.camera[0]=float(epoch*nt);g.camera[1]=1.f;
    ++iteration;a.mode=1;a.end=194;a.count=n;a.sun[0]=lr;a.sun[1]=powf(.9f,float(iteration));a.sun[2]=powf(.999f,float(iteration));
    double t=c.trainStep(p,&g,&a,sizeof(Push),(n+127)/128,query);if(t>=0)gpu+=t;
   }
  }
  double wall=chrono::duration<double>(chrono::steady_clock::now()-start).count();if(query)vkDestroyQueryPool(c.device,query,nullptr);
  auto w=(float*)weights.ptr;for(int k=0;k<194;++k)if(!isfinite(w[k]))throw runtime_error("nonfinite learned weights");write(output,w,194);
  cout<<"TRAIN_CUSTOM {\"train\":"<<nt<<",\"holdout\":"<<nv<<",\"epochs\":"<<epochs<<",\"batch_size\":"<<batchSize<<",\"updates\":"<<iteration<<",\"setup_seconds\":"<<setup<<",\"training_wall_seconds\":"<<wall<<",\"gpu_timestamp_seconds\":"<<(c.timestampBits?gpu:-1.)<<"}"<<endl;
 }else if(mode=="render"&&argc==21){
  string filename=argv[2];uint32_t w=stoul(argv[3]),h=stoul(argv[4]),batches=stoul(argv[5]);
  if(!w||!h||w>4096||h>2160||!batches)throw runtime_error("invalid render size");
  uint32_t n=w*h;pc.count=n;
  for(int j=0;j<4;++j)for(int i=0;i<3;++i)pc.camera[j*4+i]=stof(argv[6+j*3+i]);
  for(int i=0;i<3;++i)pc.sun[i]=stof(argv[18+i]);pc.camera[3]=float(w);pc.camera[7]=float(h);
  auto field=read<uint8_t>(dir+"cloud.bin"),fine=read<uint8_t>(dir+"detail.bin"),probes=read<uint8_t>(dir+"probes0.bin");
  if(field.size()!=N||fine.size()!=F*F*F||probes.size()!=N/2)throw runtime_error("invalid render volumes");
  Context::Buffer a(c,field.size()),b(c,fine.size()),moments(c,n*4ull*8),q(c,probes.size()),samples(c,n*64ull*6*4),sums(c,n*64ull*16),direct(c,n*64ull*4),result(c,n*2ull*16);
  a.load(field);b.load(fine);q.load(probes);bs={&a,&b,&moments,&q,&samples,&sums,&direct,&result};c.bind(bs);Context::Pipeline p(c,shader+"reference.spv");
  pc.mode=0;dispatch(c,p,pc,n*4,chunk("NC_PRIMARY_CHUNK",n*4,1024),"primary");
  for(uint32_t batch=0;batch<batches;++batch){
   pc.mode=1;pc.camera[11]=float(batch);dispatch(c,p,pc,n*64,chunk("NC_RENDER_CHUNK",n*64,128),"illuminate",4);
   pc.mode=2;pc.camera[11]=float(batch+1);dispatch(c,p,pc,n,chunk("NC_PRIMARY_CHUNK",n,1024),"resolve");
   write(filename+".bin",(float*)result.ptr,n*4ull);write(filename+"-extra.bin",(float*)result.ptr+n*4ull,n*4ull);
   cout<<filename<<" "<<(batch+1)*64*32<<" paths/pixel"<<endl;
  }
 }else throw runtime_error("invalid mode");
 return 0;
 }catch(exception&e){cerr<<e.what()<<endl;return 1;}}
