// Portable checks for the shared latch/recovery policy.
#include "limit_safety.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
int main() {
  using namespace limit_safety;
  ActiveDebounce debounce;
  assert(debounce.update(1u<<10,100)==0);
  assert(debounce.update(1u<<10,5099)==0);
  assert(debounce.update(1u<<10,5100)==(1u<<10));
  debounce.edge(10,false,5101);
  assert(debounce.update(0,5101)==0);
  debounce.edge(10,true,5200);
  debounce.edge(10,false,5300);
  assert(debounce.update(0,10500)==0);
  debounce.edge(10,true,11000);
  debounce.edge(11,true,12000);
  assert(debounce.update((1u<<10)|(1u<<11),16000)==(1u<<10));
  assert(debounce.update((1u<<10)|(1u<<11),17000)==((1u<<10)|(1u<<11)));
  debounce.edge(12,true,0xffffff00u);
  assert(debounce.update(1u<<12,uint32_t(0xffffff00u+5000u))==(1u<<12));
  assert(shouldRecover(false,false,0));
  assert(!shouldRecover(true,false,0));
  assert(!shouldRecover(false,true,0));
  assert(!shouldRecover(false,false,1));
  for (unsigned pin: {6u,7u,15u,20u,21u,22u}) {
    assert(blocksPulse(1u<<pin,0,false));
    assert(blocksPulse(0,1u<<pin,true));
  }
  assert(!blocksPulse(0,0,false));
  assert(!blocksPulse(0,0,true));
  InputSettle settle;
  settle.start(0,1u<<15);
  assert(settle.update(2,0)==Settled::Waiting);
  assert(settle.update(5,1u<<15)==Settled::Waiting);
  assert(settle.update(8,0)==Settled::Waiting);
  assert(settle.update(57,0)==Settled::Waiting);
  assert(settle.update(58,0)==Settled::Ready);
  settle.start(100,1u<<15);
  assert(settle.update(150,1u<<15)==Settled::Ready);
  settle.start(0,0);
  for(unsigned t=20;t<1000;t+=20)assert(settle.update(t,(t/20)%2)==Settled::Waiting);
  assert(settle.update(1000,0)==Settled::Timeout);
  puts("Limit latch/recovery policy passed");
}
