# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Physics-step events shared by timed match diagnostics and exploration rewards."""
from collections import Counter, deque
import math


class MatchEvents:
    def __init__(self, env, traces=False):
        self.env = env
        self.traces = traces
        model = env.physics.model
        self.puck = model.geom('puck_geom').id
        self.opponent = model.geom('opponent_geom').id
        self.end = set()
        self.side = set()
        for i in range(model.ngeom):
            name = model.geom(i).name or ''
            if name.startswith(('rail_end_pos', 'corner_ul_end', 'corner_ur_end', 'nub_ul_end', 'nub_ur_end')):
                self.end.add(i)
            if name.startswith(('rail_left', 'rail_right', 'corner_', 'nub_')):
                self.side.add(i)
        left, right = (model.geom('rail_end_pos_' + side) for side in ('left', 'right'))
        radius = model.geom('puck_geom').size[0]
        self.mouth = (left.pos[0]+sum(left.size[:2])+radius, right.pos[0]-sum(right.size[:2])-radius)

    def reset(self, server):
        self.count = Counter()
        self.history = deque(maxlen=24)
        self.samples = {}
        self.opening = True
        self.open_active = server == 'robot'
        self.open_entered = self.open_active
        self.open_touched = False
        self.count['opening_opportunity'] = int(self.open_active)
        self.serve(server)

    def serve(self, server):
        self.ready = server == 'robot'
        self.await_entry = server == 'opponent'
        self.touched = self.crossed = self.banked = False
        self.pending_shot = self.prev_opponent = False
        self.deadline = None
        self.request = None
        self.active_request = None

    def command(self, target, accepted):
        self.request = target
        self.accepted = bool(accepted)
        if accepted:
            self.active_request = target
            self.count['accepted'] += 1
            if self.deadline is not None:
                self.count['comparable_commands'] += 1
                self.count['replaced_early'] += int(self.env.elapsed < self.deadline - 1e-9)
            self.deadline = self.env.elapsed + target[4]

    def sample(self, label):
        if self.traces and label not in self.samples:
            self.samples[label] = list(self.history)

    def tick(self, before, s, robot_touch, goal):
        e, c = self.env, self.count
        partners = set()
        for pair in e.physics.data.contact:
            if pair.dist <= 0 and self.puck in (pair.geom1, pair.geom2):
                partners.add(pair.geom2 if pair.geom1 == self.puck else pair.geom1)
        opponent = self.opponent in partners
        mid = e.length / 2
        incoming = before['puck_y'] >= mid > s['puck_y']
        outgoing = before['puck_y'] < mid <= s['puck_y']
        events = set()
        if self.traces:
            self.history.append(dict(time=e.elapsed, request=self.request.tolist(), accepted=self.accepted,
                paddle=[s['mallet_'+k] for k in ('x','y','vx','vy')],
                puck=[s['puck_'+k] for k in ('x','y','vx','vy')]))
        if self.pending_shot:
            if partners & self.side:
                self.banked = True
            if opponent or partners & self.end or goal or incoming or s['puck_y'] > e.length and not self.mouth[0] <= s['puck_x'] <= self.mouth[1]:
                outcome = ('shot_goal' if goal == 'opponent' else 'opponent_save' if opponent
                           else 'end_wall_or_wide' if partners & self.end or s['puck_y'] > e.length else 'other_return')
                c[outcome] += 1
                c['bank_goals'] += int(outcome == 'shot_goal' and self.banked)
                self.pending_shot = False
        if opponent and not self.prev_opponent:
            self.await_entry = True
            self.ready = self.touched = self.crossed = False
        self.prev_opponent = opponent
        if incoming:
            if self.await_entry:
                self.ready, self.await_entry = True, False
            if self.opening and not self.open_entered:
                self.open_active = self.open_entered = True
                c['opening_opportunity'] += 1
        if robot_touch:
            c['contacts'] += 1
            c['contact_speed_sum'] += math.hypot(s['puck_vx'], s['puck_vy'])
            if self.ready and not self.touched:
                self.touched = True
                events.add('contact')
                self.banked = False
            if self.open_active and not self.open_touched:
                self.open_touched = True
                c['opening_contact'] += 1
                if 'mallet_vx' in s:
                    c['first_paddle_speed_sum'] += math.hypot(s['mallet_vx'], s['mallet_vy'])
                if getattr(e, 'practice', False) and self.active_request is not None:
                    c['timed_first_contacts'] += 1
                    c['first_arrival_sum'] += self.active_request[4]
                self.sample('first_contact')
        if self.touched and partners & self.side:
            self.banked = True
        if outgoing:
            if self.ready and self.touched and not self.crossed:
                self.crossed = self.pending_shot = True
                events.add('crossing')
                if s['puck_vy'] > 0:
                    projected = s['puck_x'] + (e.length-s['puck_y'])*s['puck_vx']/s['puck_vy']
                    if getattr(e, 'practice', False):
                        c['projected_shots'] += 1
                        c['aimed_open'] += int((projected-e.center_x)*(e.opponent_park[0]-e.center_x) < 0)
                    if self.mouth[0] <= projected <= self.mouth[1]:
                        events.add('direct')
                self.sample('crossing')
            if self.open_active:
                c['opening_crossing'] += int('crossing' in events and self.open_touched)
            self.ready = False
        if self.open_active and (outgoing or goal or e.elapsed >= e.episode_seconds-1e-10):
            if not self.open_touched:
                self.sample('missed_contact')
            elif not outgoing:
                self.sample('failed_crossing')
            self.open_active = False
        if goal:
            self.opening = self.open_active = False
        c.update(events)
        return events
