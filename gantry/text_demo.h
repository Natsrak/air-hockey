// Included only by the text-demo build, after canonical gantry command handlers.
// All motion remains in motion.cpp; no second step generator or switch map.
static Vec2 demoOrigin={0,0};
static Vec2 demoTargets[5];
static int demoCount=0,demoIndex=0;
static long demoId=100000;
static void demoCancel() { demoCount=demoIndex=0; }
static Vec2 demoPosition() { int32_t a,b; motionReadSteps(&a,&b); return stepsToXY(a,b); }
static void demoHelp() {
  #ifdef COREXY_BENCH_SQUARES
  Serial.println("CoreXY text demo: bench squares; limit switches disabled");
  Serial.println("arm <x> <y>  enter the current carriage position in table mm");
  Serial.println("sq <mm>      square within the workspace; s stops; p prints state");
  Serial.println("v <mm/ms> sets speed; a, ax, ay <mm/ms^2> set acceleration");
  #else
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
  #endif
}
static bool demoInside(Vec2 p) {
  return p.x>=lim.xMin && p.x<=lim.xMax && p.y>=lim.yMin && p.y<=lim.yMax;
}
static void demoService() {
  if (motionLimitTrip() || recoveryFailed) { demoCancel(); return; }
  if (demoIndex>=demoCount || moving(time_us_64()) || homeBusy()) return;
  Vec2 p=demoTargets[demoIndex++];
  JsonDocument d; d["x_mm"]=p.x; d["y_mm"]=p.y;
  cmdMove(d,demoId++,time_us_64());
}
static void demoLine(char *line) {
  char *cmd=strtok(line," "); if (!cmd) return;
  // Explicit STOP always cancels queued text sequences and recovery.
  if (!strcmp(cmd,"s") || !strcmp(cmd,"STOP")) { demoCancel(); cmdStop(demoId++); return; }
  if (homeBusy()) {
    if (!strcmp(cmd,"l")) cmdSwitches(-1);
    else if (!strcmp(cmd,"p")) sendState(time_us_64());
    else if (!strcmp(cmd,"?")) demoHelp();
    else reply(-1,"ERROR","homing_busy");
    return;
  }
  if (moving(time_us_64())) { demoCancel(); cmdStop(demoId++); return; }
  char *s1=strtok(nullptr," "), *s2=strtok(nullptr," ");
  float n1=s1?atof(s1):0, n2=s2?atof(s2):0;
  if (!isfinite(n1) || !isfinite(n2)) { reply(-1,"ERROR","nonfinite"); return; }
  if (!strcmp(cmd,"?")) { demoHelp(); return; }
  if (!strcmp(cmd,"l")) { cmdSwitches(-1); return; }
  if (!strcmp(cmd,"p")) { Vec2 p=demoPosition(); Serial.print("X = "); Serial.print(p.x-demoOrigin.x); Serial.print(" Y = "); Serial.println(p.y-demoOrigin.y); sendState(time_us_64()); return; }
  #ifdef COREXY_BENCH_SQUARES
  if (!strcmp(cmd,"arm")) {
    if (!s1 || !s2) return reply(-1,"ERROR","use_arm_x_y_mm");
    demoCancel();
    JsonDocument d;
    d["x_mm"]=n1; d["y_mm"]=n2;
    cmdSetPos(d,demoId++);
    return;
  }
  #else
  if (!strcmp(cmd,"h") || !strcmp(cmd,"HOME")) { demoCancel(); cmdHome(demoId++); return; }
  if (!strcmp(cmd,"z")) { demoOrigin=demoPosition(); Serial.println("Display origin set; homing reference unchanged"); return; }
  #endif
  if (!strcmp(cmd,"ax") || !strcmp(cmd,"ay")) {
    if (!s1) { reply(-1,"ERROR","missing_acceleration"); return; }
    char *end=nullptr; float value=strtof(s1,&end);
    if (end==s1 || *end || s2 || !isfinite(value) || value<=0 || value>HARD_AXIS_A_MAX*1e-6f) {
      reply(-1,"ERROR","axis_acceleration_range_0_to_0.02"); return;
    }
    JsonDocument d; d[!strcmp(cmd,"ax")?"ax_mm_ms2":"ay_mm_ms2"]=value;
    cmdLimits(d,demoId++); return;
  }
  if (!strcmp(cmd,"v") || !strcmp(cmd,"a")) {
    JsonDocument d; d[!strcmp(cmd,"v")?"v_mm_ms":"a_mm_ms2"]=n1; cmdLimits(d,demoId++); return;
  }
  #ifdef COREXY_BENCH_SQUARES
  if (strcmp(cmd,"sq")) return reply(-1,"ERROR","bench_squares_only");
  if (!homed) return reply(-1,"ERROR","bench_position_required_use_arm");
  if (n1<=0.0f) return reply(-1,"ERROR","square_size_must_be_positive");
  #else
  if (!homed) { reply(-1,"ERROR","home_first_use_h"); return; }
  #endif
  Vec2 p=demoPosition(); demoCancel();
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
  for (int i=0;i<demoCount;i++) if (!demoInside(demoTargets[i])) {
    demoCancel(); reply(-1,"ERROR","outside_table_bounds"); return;
  }
  demoService();
}
