// Included only by the text-demo build, after canonical gantry command handlers.
// All motion remains in motion.cpp; no second step generator or switch map.
static Vec2 demoOrigin={0,0};
static Vec2 demoTargets[5];
static int demoCount=0,demoIndex=0;
static long demoId=100000;
// Drop any queued demo targets.
static void demoCancel() { demoCount=demoIndex=0; }
// Current stepped position in table mm.
static Vec2 demoPosition() { int32_t a,b; motionReadSteps(&a,&b); return stepsToXY(a,b); }
// Print the demo command list.
static void demoHelp() {
  Serial.println("CoreXY text demo: shared gantry IRQ safety; h homes, no automatic park");
  Serial.println("x <mm>       move X relative"); Serial.println("y <mm>       move Y relative");
  Serial.println("g <x> <y>    absolute relative to display origin");
  Serial.println("sq <mm>      square starting here"); Serial.println("d <mm>       both diagonals out and back");
  Serial.println("v <mm/ms>    set motor speed"); Serial.println("a <mm/ms^2>  set motor acceleration");
  Serial.println("ax <mm/ms^2> set X acceleration (0 < value <= 0.02)");
  Serial.println("ay <mm/ms^2> set Y acceleration (0 < value <= 0.02)");
  Serial.println("h            HOME (required before motion)"); Serial.println("z            set display origin only; does NOT home");
  Serial.println("p            print position"); Serial.println("l            print six limit switches");
  Serial.println("send anything during a move = stop");
}
// True if p is inside the soft walls.
static bool demoInside(Vec2 p) {
  return p.x>=lim.xMin && p.x<=lim.xMax && p.y>=lim.yMin && p.y<=lim.yMax;
}
// Send the next queued target as a MOVE once the gantry is idle.
static void demoService() {
  if (motionLimitTrip() || recoveryFailed) { demoCancel(); return; }  // safety stop
  if (demoIndex>=demoCount || moving(time_us_64()) || homeBusy()) return;  // done or busy
  Vec2 p=demoTargets[demoIndex++];
  JsonDocument d; d["x_mm"]=p.x; d["y_mm"]=p.y;
  cmdMove(d,demoId++,time_us_64());
}
// Parse and run one text-demo command line.
static void demoLine(char *line) {
  char *cmd=strtok(line," "); if (!cmd) return;  // blank line
  // Explicit STOP always cancels queued text sequences and recovery.
  if (!strcmp(cmd,"s") || !strcmp(cmd,"STOP")) { demoCancel(); cmdStop(demoId++, false); return; }
  // While homing, allow only read-only commands
  if (homeBusy()) {
    if (!strcmp(cmd,"l")) cmdSwitches(-1);
    else if (!strcmp(cmd,"p")) sendState(time_us_64());
    else if (!strcmp(cmd,"?")) demoHelp();
    else reply(-1,"ERROR","homing_busy");
    return;
  }
  if (moving(time_us_64())) { demoCancel(); cmdStop(demoId++, false); return; }  // any input stops a move
  char *s1=strtok(nullptr," "), *s2=strtok(nullptr," ");
  float n1=s1?atof(s1):0, n2=s2?atof(s2):0;
  if (!isfinite(n1) || !isfinite(n2)) { reply(-1,"ERROR","nonfinite"); return; }  // bad numbers
  // Commands that do not move: help, home, switches, position, origin, limits
  if (!strcmp(cmd,"?")) { demoHelp(); return; }
  if (!strcmp(cmd,"h") || !strcmp(cmd,"HOME")) { demoCancel(); cmdHome(demoId++); return; }
  if (!strcmp(cmd,"l")) { cmdSwitches(-1); return; }
  if (!strcmp(cmd,"p")) { Vec2 p=demoPosition(); Serial.print("X = "); Serial.print(p.x-demoOrigin.x); Serial.print(" Y = "); Serial.println(p.y-demoOrigin.y); sendState(time_us_64()); return; }
  if (!strcmp(cmd,"z")) { demoOrigin=demoPosition(); Serial.println("Display origin set; homing reference unchanged"); return; }
  if (!strcmp(cmd,"ax") || !strcmp(cmd,"ay")) {  // axis acceleration, strictly parsed
    if (!s1) { reply(-1,"ERROR","missing_acceleration"); return; }
    char *end=nullptr; float value=strtof(s1,&end);
    // One finite number in (0, 0.02] mm/ms^2 and nothing else
    if (end==s1 || *end || s2 || !isfinite(value) || value<=0 || value>HARD_AXIS_A_MAX*1e-6f) {
      reply(-1,"ERROR","axis_acceleration_range_0_to_0.02"); return;
    }
    JsonDocument d; d[!strcmp(cmd,"ax")?"ax_mm_ms2":"ay_mm_ms2"]=value;
    cmdLimits(d,demoId++); return;
  }
  if (!strcmp(cmd,"v") || !strcmp(cmd,"a")) {  // motor speed or acceleration
    JsonDocument d; d[!strcmp(cmd,"v")?"v_mm_ms":"a_mm_ms2"]=n1; cmdLimits(d,demoId++); return;
  }
  if (!homed) { reply(-1,"ERROR","home_first_use_h"); return; }  // motion needs a home
  Vec2 p=demoPosition(); demoCancel();
  // Queue the targets for a relative, absolute, square or diagonal move
  if (!strcmp(cmd,"x")) demoTargets[demoCount++]={p.x+n1,p.y};
  else if (!strcmp(cmd,"y")) demoTargets[demoCount++]={p.x,p.y+n1};
  else if (!strcmp(cmd,"g")) demoTargets[demoCount++]={demoOrigin.x+n1,demoOrigin.y+n2};
  else if (!strcmp(cmd,"sq")) {
    demoTargets[demoCount++]={p.x+n1,p.y}; demoTargets[demoCount++]={p.x+n1,p.y+n1};
    demoTargets[demoCount++]={p.x,p.y+n1}; demoTargets[demoCount++]=p;
  } else if (!strcmp(cmd,"d")) {
    demoTargets[demoCount++]={p.x+n1,p.y+n1}; demoTargets[demoCount++]=p;
    demoTargets[demoCount++]={p.x+n1,p.y-n1}; demoTargets[demoCount++]=p;
  } else { demoHelp(); return; }
  // Validate the entire sequence before moving its first leg.
  for (int i=0;i<demoCount;i++) if (!demoInside(demoTargets[i])) {  // any target outside: cancel all
    demoCancel(); reply(-1,"ERROR","outside_table_bounds"); return;
  }
  demoService();
}
