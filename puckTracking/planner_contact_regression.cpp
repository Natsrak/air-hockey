#include <cstdio>
#include "trajectory.h"
int main(){
 Vec2 start={265.05f,392.9f},goal={319.57735f,486.13891f},zero={0,0};
 Limits limits={50,300,54.5f,600.5f,54.5f,600}; Trajectory t={};
 auto slow=planMove(start,zero,goal,zero,0,limits,&t);
 auto timed=planMove(start,zero,goal,zero,4.5f,limits,&t);
 limits.vMax=100; auto revised=planMove(start,zero,goal,zero,0,limits,&t);
 printf("50 mm/s auto: %s\n50 mm/s explicit 4.5 s: %s\n100 mm/s auto: %s; arrival %.3f s\n",planResultName(slow),planResultName(timed),planResultName(revised),t.arriveS);
 return !(slow==PLAN_NO_SOLUTION && timed==PLAN_OK && revised==PLAN_OK);
}
