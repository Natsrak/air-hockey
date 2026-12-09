// Runs the production motion loop with simulated switch levels and Pico GPIO.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <string_view>

uint32_t fakeLevels=0;
unsigned fakePulses=100, fakePulsesAtTrip=0, fakeTripPin=0;
bool fakeArmed=false, fakeInterrupts=true;
void (*fakeCallback)(unsigned,unsigned)=nullptr;
uint64_t fakeTime=0;

#include "../refactor-movement/gantry/motion.cpp"

static constexpr uint32_t XM=1u<<16, XP=1u<<11, YM=1u<<17, YM2=1u<<10, YP=1u<<13;
static constexpr float frontSwitchMm=639.445f;
static void sampleSwitches(uint32_t forced=0) {
  const auto p=countedPosition();
  uint32_t switches=forced;
  if (p.x<=home_settings::XMIN) switches|=XM;
  if (p.x>=home_settings::XMAX) switches|=XP;
  if (p.y<=home_settings::YMIN) switches|=YM;
  if (p.y>=frontSwitchMm) switches|=YP;
  constexpr uint32_t mask=XM|XP|YM|YM2|YP;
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
static void backOffFrom(Vec2 point, uint32_t mask, bool xAxis, int away,
                        bool expectOutsideWorkspace=false) {
  setPosition(point);
  for (unsigned i=0;i<30;++i) {
    sampleSwitches();
    motionCore1Loop();
  }
  assert(motionLimitTrip()==mask);
  assert(motionHomeStart(true));
  for (unsigned i=0;i<2000;++i) {
    sampleSwitches();
    motionCore1Loop();
    auto status=motionHomeSnapshot().status;
    if (status==HomeStatus::Done || status==HomeStatus::Error) break;
  }
  if (expectOutsideWorkspace) {
    auto h=motionHomeSnapshot();
    assert(h.status==HomeStatus::Error);
    assert(std::string_view(h.error)=="limit_backoff_outside_workspace");
    assert(!motionSwitchInputs() && countedPosition().y<point.y);
    return;
  }
  assert(motionHomeSnapshot().status==HomeStatus::Done);
  assert(!motionSwitchInputs() && !motionLimitTrip());
  Vec2 end=countedPosition();
  assert(end.x>=home_settings::XMIN && end.x<=home_settings::XMAX);
  assert(end.y>=home_settings::YMIN && end.y<=home_settings::YMAX);
  assert(xAxis ? end.y==point.y && away*(end.x-point.x)>0
               : end.x==point.x && away*(end.y-point.y)>0);
}

static void backoffAfterRelease(uint32_t trip, float y, int direction) {
  setPosition({300,y});
  const auto start=countedPosition();
  assert(!motionSwitchInputs());
  limitTrip=trip;
  assert(motionCanBackOffLimit(trip,0));
  assert(!motionCanBackOffLimit(trip,XP));
  assert(motionHomeStart(true));
  for (unsigned i=0;i<5000;++i) {
    auto h=motionHomeSnapshot();
    const auto p=countedPosition();
    assert(std::abs(p.x-start.x)<.1f);
    assert((p.y-start.y)*direction>=-.05f);
    assert(h.status!=HomeStatus::Error);
    if (h.status==HomeStatus::Done) {
      assert(std::abs((p.y-start.y)*direction-5)<.15f);
      assert(!motionSwitchInputs());
      return;
    }
    sampleSwitches();
    motionCore1Loop();
  }
  assert(false && "Limit backoff did not finish");
}

int main() {
  motionCore1Setup();
  homeFrom({home_settings::XMIN-1,200},true);
  homeFrom({home_settings::XMAX+1,200},false);
  homeFrom({300,home_settings::YMIN-1},false);
  homeFrom({300,frontSwitchMm+1},false);
  homeFrom({home_settings::XMAX+1,home_settings::YMIN-1},false);

  backoffAfterRelease(YM,home_settings::YMIN+1,1);
  backoffAfterRelease(YP,home_settings::YMAX-1,-1);
  assert(!motionCanBackOffLimit(YM|YP,0));
  assert(!motionCanBackOffLimit(0,0));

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

  homeFrom({300,200},false);
  backOffFrom({home_settings::XMIN-1,200},XM,true,1);
  backOffFrom({home_settings::XMAX+1,200},XP,true,-1);
  // Five millimetres of backoff from the physical +Y switch cannot reach the new ceiling.
  backOffFrom({300,frontSwitchMm+1},YP,false,-1,true);
  backOffFrom({300,home_settings::YMIN-1},YM,false,1);
  // GPIO 10 is not installed and must not register as a trip.
  for (unsigned i=0;i<30;++i) {
    sampleSwitches(YM2);
    motionCore1Loop();
  }
  assert(!motionSwitchInputs() && !motionLimitTrip());
  assert(!motionCanBackOffLimit(XM|YM,XM|YM));

  // A contact at an unexpected coordinate preserves the counted position.
  setPosition({300,200});
  for (unsigned i=0;i<30;++i) {
    sampleSwitches(YP);
    motionCore1Loop();
  }
  assert(motionHomeStart(true));
  for (unsigned i=0;i<2000;++i) {
    sampleSwitches(countedPosition().y>=199?YP:0);
    motionCore1Loop();
    if (motionHomeSnapshot().status==HomeStatus::Done) break;
    assert(motionHomeSnapshot().status!=HomeStatus::Error);
  }
  assert(motionHomeSnapshot().status==HomeStatus::Done);
  assert(countedPosition().x==300 && std::abs(countedPosition().y-194)<.2f);
}
