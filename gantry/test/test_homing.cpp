// clang++ -std=c++17 -Igantry gantry/test/test_homing.cpp gantry/homing.cpp -o /tmp/test_homing
#include "homing.h"
#include <cassert>
#include <cstdio>
using namespace homing;
Config config(){ return {-1,135,5,1,2,500,20,20,3,10000,10}; }
int main(){
 Axis h; auto c=config(); assert(h.start(c,false,200,0));
 assert(h.update(false,false,200,1).velocity==-5);
 assert(h.update(true,false,190,2).velocity==0);
 h.update(true,false,190,12); assert(h.phase()==Phase::Release);
 assert(h.update(true,false,190,13).velocity==2);
 h.update(false,false,192,14); h.update(false,false,192,24);
 assert(h.phase()==Phase::Latch); assert(h.update(false,false,192,25).velocity==-1);
 h.update(true,false,191,26); auto out=h.update(true,false,191,36);
 assert(out.setCoordinate && out.coordinateMm==135);
 assert(h.update(true,false,135,37).velocity==2);
 h.update(false,false,136,38); h.update(false,false,136,48);
 assert(h.phase()==Phase::Clear); assert(h.update(false,false,139,49).done);
 Axis pressed; assert(pressed.start(c,true,200,0)); assert(pressed.phase()==Phase::Release);
 Axis timeout; timeout.start(c,false,200,0); assert(timeout.update(false,false,200,10000).error);
 Axis travel; travel.start(c,false,600,0); assert(travel.update(false,false,100,1).error);
 Axis conflict; conflict.start(c,false,200,0); assert(conflict.update(true,true,200,1).error);
 Axis bounce; bounce.start(c,false,200,0); bounce.update(true,false,190,1); bounce.update(false,false,190,5); bounce.update(true,false,190,8); assert(!bounce.update(true,false,190,12).setCoordinate && bounce.phase()==Phase::Seek);
 Axis bad; c.direction=0; assert(!bad.start(c,false,0,0));
 Axis cancel; c=config(); cancel.start(c,false,200,0); cancel.cancel(); assert(cancel.update(false,false,200,1).error);
 Axis positive; c.direction=1; positive.start(c,false,200,0); assert(positive.update(false,false,200,1).velocity==5);
 puts("Homing engine tests passed");
}
