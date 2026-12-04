// Runs the production motion loop with simulated switch levels and Pico GPIO.
#include <cassert>
#include <cmath>
#include <cstdint>

uint32_t fakeLevels=0;
unsigned fakePulses=100, fakePulsesAtTrip=0, fakeTripPin=0;
bool fakeArmed=false, fakeInterrupts=true;
void (*fakeCallback)(unsigned,unsigned)=nullptr;
uint64_t fakeTime=0;

#include "../refactor-movement/gantry/motion.cpp"

static constexpr uint32_t XM=1u<<16, XP=1u<<11, YM=1u<<17, YP=1u<<13;
static void sampleSwitches(uint32_t forced=0) {
  const auto p=countedPosition();
  uint32_t switches=forced;
  if (p.x<=home_settings::XMIN) switches|=XM;
  if (p.x>=home_settings::XMAX) switches|=XP;
  if (p.y<=home_settings::YMIN) switches|=YM;
  if (p.y>=home_settings::YMAX) switches|=YP;
  constexpr uint32_t mask=XM|XP|YM|YP;
  uint32_t changed=(fakeLevels^switches)&mask;
  fakeLevels=(fakeLevels&~mask)|switches;
  for (unsigned pin=0;pin<32;++pin) {
    if (changed&(1u<<pin))
      fakeCallback(pin,(switches&(1u<<pin))?GPIO_IRQ_EDGE_RISE:GPIO_IRQ_EDGE_FALL);
  }
}
static void setPosition(Vec2 p) {
  float a,b;
  xyToSteps(p,&a,&b);
  axA.count=lroundf(a);
  axB.count=lroundf(b);
  planHold(countedPosition(),&active);
  active.startUs=segStart;
  sampleSwitches();
}
static void homeFrom(Vec2 p, bool noise) {
  setPosition(p);
  assert(motionHomeStart());
  unsigned injected=0, warnings=0;
  bool sawXSeek=false, sawYSeek=false;
  for (unsigned i=0;i<60000;++i) {
    auto h=motionHomeSnapshot(true);
    if (h.warningMask) {
      assert(h.warningAxis==0 && h.warningPhase==homing::Phase::Seek);
      assert(h.warningMask==YP);
      ++warnings;
    }
    if (h.status==HomeStatus::Done) {
      assert(sawXSeek && sawYSeek);
      assert(injected==warnings);
      assert(!motionSwitchInputs());
      assert(std::abs(countedPosition().x-(home_settings::XMIN+5))<.1f);
      assert(std::abs(countedPosition().y-(home_settings::YMIN+5))<.1f);
      return;
    }
    assert(h.status!=HomeStatus::Error);
    if (h.phase==homing::Phase::Seek && h.axisIndex==0) {
      if (!sawXSeek) assert(!motionSwitchInputs());
      sawXSeek=true;
    }
    sawYSeek|=h.phase==homing::Phase::Seek && h.axisIndex==1;
    bool inject=noise && sawXSeek && !sawYSeek && injected<2 && i%50==0;
    sampleSwitches(inject?YP:0);
    if (inject) ++injected;
    motionCore1Loop();
  }
  assert(false && "HOME did not finish");
}
int main() {
  motionCore1Setup();
  homeFrom({home_settings::XMIN-1,200},true);
  homeFrom({home_settings::XMAX+1,200},false);
  homeFrom({300,home_settings::YMIN-1},false);
  homeFrom({300,home_settings::YMAX+1},false);
  homeFrom({home_settings::XMAX+1,home_settings::YMIN-1},false);

  setPosition({300,200});
  assert(motionHomeStart());
  for (unsigned i=0;i<50;++i) {
    sampleSwitches();
    motionCore1Loop();
  }
  assert(motionHomeSnapshot().phase==homing::Phase::Seek);
  unsigned stopped=fakePulses;
  for (unsigned i=0;i<30;++i) {
    sampleSwitches(YP);
    motionCore1Loop();
  }
  assert(fakePulses==stopped);
  assert(motionHomeSnapshot().status==HomeStatus::Error);
  assert(motionHomeSnapshot().unexpectedSwitchMask==YP);

  setPosition({home_settings::XMIN-1,200});
  sampleSwitches(XP);
  assert(motionHomeStart());
  for (unsigned i=0;i<30;++i) motionCore1Loop();
  assert(fakePulses==stopped);
  assert(motionHomeSnapshot().status==HomeStatus::Error);
  assert(motionHomeSnapshot().unexpectedSwitchMask==(XM|XP));
}
