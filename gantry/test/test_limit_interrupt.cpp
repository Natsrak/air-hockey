// Executes actual motion.cpp with simulated GPIO/time. No motors or hardware.
#include <cstdint>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstring>
uint32_t fakeLevels=0;
unsigned fakePulses=0, fakePulsesAtTrip=0, fakeTripPin=22;
bool fakeArmed=false,fakeInterrupts=true;
void (*fakeCallback)(unsigned,unsigned)=nullptr;
uint64_t fakeTime=0;
#include "../motion.cpp"
unsigned namedPin(const char *name){for(const auto &s:LIMIT_SWITCHES)if(!std::strcmp(s.name,name))return s.pin;std::abort();}
int main(int argc,char **argv){
 fakeTripPin=namedPin("top_middle");
 if(argc>1)fakeTripPin=unsigned(std::strtoul(argv[1],nullptr,10));
 motionCore1Setup();
 // Exercise real ISR/qualifier: reject a brief active pulse and restart after bounce.
 fakeLevels |= 1u<<fakeTripPin;
 fakeCallback(fakeTripPin,GPIO_IRQ_EDGE_RISE);
 uint64_t edgeAt=fakeTime;
 fakeTime=edgeAt+1000;
 qualifyNormalLimits(fakeTime);
 assert(!motionLimitTrip());
 fakeLevels &= ~(1u<<fakeTripPin);
 fakeCallback(fakeTripPin,GPIO_IRQ_EDGE_FALL);
 fakeTime=edgeAt+3000;
 qualifyNormalLimits(fakeTime);
 assert(!motionLimitTrip());
 assert(!motionQualifiedSwitchInputs());
 Trajectory initial{}; planHold({330,207.645f},&initial);
 initial.startUs=0; initial.resetSteps=true;
 motionSubmit(initial); motionCore1Loop();
 Limits limits{300,3000,59.864f,603.076f,60.245f,634.445f};
 Trajectory moving{};
 assert(planMove({330,207.645f},{0,0},{430,207.645f},{0,0},1,limits,&moving)==PLAN_OK);
 moving.startUs=fakeTime+5000;
 motionSubmit(moving);
 for(int i=0;i<400 && !motionLimitTrip();i++)motionCore1Loop();
 assert(motionLimitTrip() & (1u<<fakeTripPin));
 assert(fakePulsesAtTrip>0);
 assert(fakePulses>=fakePulsesAtTrip); // Pulses may continue during qualification.
 assert((fakeLevels & ((1u<<2)|(1u<<4)))==0);
 unsigned stopped=fakePulses;
 for(int i=0;i<30;i++)motionCore1Loop();
 assert(fakePulses==stopped);
 // Even a queued SET_POS must not release a raw trip latch.
 initial.startUs=fakeTime; initial.resetSteps=true;
 motionSubmit(initial);motionCore1Loop();
 assert(motionLimitTrip());assert(fakePulses==stopped);
 assert(motionHomeStart());motionCore1Loop();
 assert(motionHomeSnapshot().status==HomeStatus::Running || motionHomeSnapshot().status==HomeStatus::Error);
 if(fakeTripPin==namedPin("bottom_right")) {
   unsigned contactPin=namedPin("bottom_right");
   // A tapped bottom-right switch may still bounce after X homing starts.
   // It MUST interrupt pulses, but must not be mistaken for a new Y fault.
   assert(motionHomeSnapshot().status==HomeStatus::Running);
   fakeLevels &= ~(1u<<contactPin);
   fakeLevels |= 1u<<contactPin;
   fakeCallback(contactPin,GPIO_IRQ_EDGE_RISE);
   unsigned before=fakePulses;
   assert(homeIrqEdges & (1u<<contactPin));
   service(axA,fakeTime++); service(axB,fakeTime++);
   assert(fakePulses==before);
   motionCore1Loop();
   assert(motionHomeSnapshot().status==HomeStatus::Running);
   // A genuinely different new switch during X homing remains a fault.
   unsigned newPin=namedPin("top_right");
   if(argc>2) {
     fakeLevels &= ~(1u<<contactPin);
     for(int i=0;i<60;i++)motionCore1Loop();
     assert(!(homeInitialContacts & (1u<<contactPin)));
     newPin=contactPin; // The same contact after stable release is genuinely NEW.
   }
   fakeLevels |= 1u<<newPin;
   fakeCallback(newPin,GPIO_IRQ_EDGE_RISE);
   motionCore1Loop();
   assert(motionHomeSnapshot().status==HomeStatus::Error);
   assert(motionHomeSnapshot().unexpectedSwitchMask & (1u<<newPin));
 }
 std::printf("GPIO %u: IRQ inhibits both STEP outputs and rejects queued resume\n",fakeTripPin);
}
