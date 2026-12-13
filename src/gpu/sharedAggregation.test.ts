import { describe, expect, it } from 'vitest';
import { AGGREGATION_WGSL } from './sharedAggregation';
describe('aggregation prototype',()=>{
  it('retains all four fixed-point channels and reports overflow',()=>{
    for(const field of ['r','g','b','density']) expect(AGGREGATION_WGSL).toContain('atomicAdd(&slots[i].'+field);
    expect(AGGREGATION_WGSL).toContain('atomicAdd(&overflow,1u)');
  });
});
