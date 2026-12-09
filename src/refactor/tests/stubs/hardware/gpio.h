#pragma once
#include <stdint.h>
using uint=unsigned int;
constexpr int GPIO_IN=0, GPIO_OUT=1, GPIO_IRQ_EDGE_RISE=1, GPIO_IRQ_EDGE_FALL=2;
extern uint32_t fakeLevels;
extern unsigned fakePulses, fakePulsesAtTrip, fakeTripPin;
extern bool fakeArmed, fakeInterrupts;
extern void (*fakeCallback)(uint,uint32_t);
inline uint32_t gpio_get_all(){return fakeLevels;}
inline void gpio_init(uint){}
inline void gpio_pull_up(uint){}
inline void gpio_pull_down(uint){}
inline void gpio_set_dir(uint,int){}
inline void gpio_set_irq_enabled(uint,int,bool){}
inline void gpio_set_irq_callback(void (*cb)(uint,uint32_t)){fakeCallback=cb;}
inline void fakeDispatch(){ if (fakeArmed && fakeInterrupts) { fakeArmed=false; fakePulsesAtTrip=fakePulses; fakeCallback(fakeTripPin,GPIO_IRQ_EDGE_RISE); } }
inline void gpio_put(uint pin,bool high){
 if(high) fakeLevels|=1u<<pin; else fakeLevels&=~(1u<<pin);
 if(high && (pin==2 || pin==4)) {
   ++fakePulses;
   if(fakePulses==10) { fakeLevels|=1u<<fakeTripPin; fakeArmed=true; fakeDispatch(); }
 }
}
inline void gpio_put_masked(uint32_t mask,uint32_t value){fakeLevels=(fakeLevels&~mask)|(value&mask);}
