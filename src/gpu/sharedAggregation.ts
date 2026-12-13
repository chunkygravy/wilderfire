// Experimental standalone GPU aggregation benchmark; not used by production rendering.
// Input records: pixel index, red, green, blue, density (five u32 words).
// Each slot holds key+1 and four atomic sums. Zero key means empty.
export const AGGREGATION_WGSL = `
struct Record { pixel:u32, r:u32, g:u32, b:u32, density:u32 }
struct Slot { key:atomic<u32>, r:atomic<u32>, g:atomic<u32>, b:atomic<u32>, density:atomic<u32> }
@group(0) @binding(0) var<storage,read> records:array<Record>;
@group(0) @binding(1) var<storage,read_write> slots:array<Slot>;
@group(0) @binding(2) var<storage,read_write> overflow:atomic<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if(id.x >= arrayLength(&records)){return;}
  let s=records[id.x];
  let key=s.pixel+1u;
  let mask=arrayLength(&slots)-1u;
  let start=(key*2654435761u)&mask;
  for(var p=0u;p<64u;p++){
    let i=(start+p)&mask;
    var k=atomicLoad(&slots[i].key);
    if(k==0u){
      let claim=atomicCompareExchangeWeak(&slots[i].key,0u,key);
      k=select(claim.old_value,key,claim.exchanged);
      // A spurious failure must not advance to another slot for the same key.
      if(k==0u){atomicAdd(&overflow,1u);return;}
    }
    if(k==key){
      atomicAdd(&slots[i].r,s.r);
      atomicAdd(&slots[i].g,s.g);
      atomicAdd(&slots[i].b,s.b);
      atomicAdd(&slots[i].density,s.density);
      return;
    }
  }
  atomicAdd(&overflow,1u);
}
`;
export async function benchmarkAggregation(device: GPUDevice, records: Uint32Array, capacity = 65536) {
  if (!records.length || records.length % 5 || !Number.isSafeInteger(capacity) ||
      capacity < 64 || capacity > 1048576 || (capacity & (capacity-1))) throw new Error('Invalid aggregation dimensions');
  for(let i=0;i<records.length;i+=5) if(records[i]===0xffffffff) throw new Error('Reserved pixel key');
  const bytes=capacity*20;
  const limits=device.limits;
  const groups=Math.ceil(records.length/5/256);
  if(Math.max(bytes,records.byteLength)>limits.maxStorageBufferBindingSize ||
     Math.max(bytes+4,records.byteLength)>limits.maxBufferSize ||
     groups>limits.maxComputeWorkgroupsPerDimension) throw new Error('Aggregation exceeds device limits');
  const buffers: GPUBuffer[]=[];
  const alloc=(size:number,usage:number)=>{const b=device.createBuffer({size,usage});buffers.push(b);return b;};
  try {
    const input=alloc(records.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    const slots=alloc(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST);
    const overflow=alloc(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST);
    const read=alloc(bytes+4,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
    const module=device.createShaderModule({code:AGGREGATION_WGSL});
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
    const bg=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
      {binding:0,resource:{buffer:input}},{binding:1,resource:{buffer:slots}},{binding:2,resource:{buffer:overflow}}]});
    const start=performance.now();
    device.queue.writeBuffer(input,0,new Uint32Array(records));
    const enc=device.createCommandEncoder();
    enc.clearBuffer(slots);enc.clearBuffer(overflow);
    const pass=enc.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bg);
    pass.dispatchWorkgroups(groups);pass.end();
    enc.copyBufferToBuffer(slots,0,read,0,bytes);
    enc.copyBufferToBuffer(overflow,0,read,bytes,4);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const result=new Uint32Array(read.getMappedRange()).slice();
    read.unmap();
    const elapsedMs=performance.now()-start;
    const rejected=result[capacity*5];
    let occupied=0;
    for(let i=0;i<capacity*5;i+=5)if(result[i])occupied++;
    // Never accept a partial histogram: caller must retry the entire batch.
    return {slots:result.subarray(0,capacity*5),rejected,occupied,elapsedMs,
      inputRecords:records.length/5,readbackBytes:bytes+4,valid:rejected===0};
  } finally {for(const b of buffers)b.destroy();}
}
